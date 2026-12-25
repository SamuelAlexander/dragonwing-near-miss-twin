"""The live screen: four camera pictures on the left, the 3D floor beside them, and few words.

    screen = Screen(plan, backend=None); image = screen.stream(state, camera, tiles, notes)

tiles: per camera (picture or None, [(box in 1920 x 1080 pixels, kind, hot)]); a picture that is missing keeps the last one.
notes: {"alert": (seconds, blind) or None, "totals": [text, ...]}. Boxes have the colors of the paths on the floor:
azure for forklifts, bone for people, red for a pair that is about to meet. Everything is composed on the GPU, upside down
for OpenGL, so that the bytes read back start with the top row."""
from functools import lru_cache
from pathlib import Path
import moderngl, numpy as np
from PIL import Image, ImageDraw, ImageFont
from .pictures import SIZE as TILE
from .render3d import View3D
SIZE, FONTS = (1920, 1080), Path(__file__).resolve().parents[2] / "app/fonts"
INK, BONE, AZURE, ALERT, FILL = (13, 23, 21), (242, 244, 238), (30, 158, 255), (240, 52, 58), (178, 24, 32)
COLOR = {"person": BONE, "forklift": AZURE}
_VS = """#version 330
uniform vec4 rect; uniform vec2 size; uniform float flip; in vec2 at; out vec2 uv;
void main() { uv = vec2(at.x, mix(at.y, 1.0 - at.y, flip)); vec2 p = mix(rect.xy, rect.zw, at) / size * 2.0 - 1.0; gl_Position = vec4(p.x, p.y, 0.0, 1.0); }"""
_FS = "#version 330\nuniform sampler2D image; in vec2 uv; out vec4 color; void main() { color = texture(image, uv); }"
_LVS = "#version 330\nuniform vec2 size; in vec2 at; in vec3 tint; out vec3 c; void main() { c = tint; vec2 p = at / size * 2.0 - 1.0; gl_Position = vec4(p.x, p.y, 0.0, 1.0); }"
_LFS = "#version 330\nin vec3 c; out vec4 color; void main() { color = vec4(c, 1.0); }"


@lru_cache(None)
def font(weight, size): return ImageFont.truetype(str(FONTS / f"Montserrat-{weight}.ttf"), size)


def plate(parts, size, fill=INK, frame=None):
    """One label: parts are (text, weight), set on one line with its capitals centred."""
    gap, padx, high = round(size * .42), round(size * .5), round(size * 1.62); wide = [font(w, size).getlength(t) for t, w in parts]
    im = Image.new("RGBA", (round(sum(wide) + gap * (len(parts) - 1) + 2 * padx), high), (*fill, 255)); d = ImageDraw.Draw(im); x = padx
    if frame: d.rectangle([0, 0, im.width - 1, high - 1], outline=(*frame, 255), width=3)
    for (t, w), n in zip(parts, wide):
        cap = font(w, size).getbbox("H", anchor="ls"); d.text((x, high / 2 - cap[1] / 2), t, (*BONE, 255), font(w, size), anchor="ls"); x += n + gap
    return np.asarray(im)


def edges(box, scale, at, width):
    """The four strokes of a box as x0, y0, x1, y1 on the screen, kept inside the tile."""
    x0, y0, x1, y1 = np.clip(np.asarray(box) * scale, 0, [*TILE] * 2) + [*at] * 2; w = width
    return [(x0, y0, x1, y0 + w), (x0, y1 - w, x1, y1), (x0, y0, x0 + w, y1), (x1 - w, y0, x1, y1)] if x1 - x0 > 2 * w and y1 - y0 > 2 * w else []


class Screen:
    def __init__(self, plan, look="real", backend=None, cams=4, names=None):
        self.side, self.view = TILE[0], View3D(plan, (SIZE[0] - TILE[0], SIZE[1]), look=look, backend=backend); ctx = self.ctx = self.view.ctx
        self.quad, self.line = ctx.program(vertex_shader=_VS, fragment_shader=_FS), ctx.program(vertex_shader=_LVS, fragment_shader=_LFS)
        self.quad["size"].value = self.line["size"].value = SIZE
        self.square = ctx.vertex_array(self.quad, [(ctx.buffer(np.array([[0, 0], [1, 0], [0, 1], [1, 1]], "f4").tobytes()), "2f", "at")])
        self.strokes = ctx.buffer(reserve=1 << 18, dynamic=True); self.stroke_vao = ctx.vertex_array(self.line, [(self.strokes, "2f 3f", "at", "tint")])
        self.tiles = [ctx.texture(TILE, 4, bytes(TILE[0] * TILE[1] * 4)) for _ in range(cams)]; self.names = names or [f"Camera {i + 1}" for i in range(cams)]
        self.image = ctx.texture(SIZE, 4); self.out = ctx.framebuffer([self.image]); self.labels, self.turn = {}, 0
        self.pbo = [ctx.buffer(reserve=SIZE[0] * SIZE[1] * 4) for _ in range(2)]

    def _label(self, x, y, *key, bottom=False):
        """Draw a label with its top (or bottom) left corner at x, y; its picture is made once and kept."""
        t = self.labels.pop(key, None)
        if t is None:
            a = plate(*key); t = self.ctx.texture((a.shape[1], a.shape[0]), 4, a.tobytes())
            if len(self.labels) > 80: self.labels.pop(next(iter(self.labels))).release()
        self.labels[key] = t; y -= t.height * bottom; self._quad(t, (x, y, x + t.width, y + t.height)); return t.size

    def _quad(self, texture, rect, flip=0.0):
        texture.use(0); self.quad["rect"].value = rect; self.quad["flip"].value = flip; self.square.render(moderngl.TRIANGLE_STRIP)

    def render(self, state, camera, tiles, notes):
        self.view.render(state, camera); ctx = self.ctx; self.out.use(); ctx.enable_only(moderngl.NOTHING); ctx.clear(*(v / 255 for v in INK), 1)
        self._quad(self.view.image, (self.side, 0, *SIZE), flip=1.0); bars = []
        for i, (picture, boxes) in enumerate(tiles):
            y = i * TILE[1]
            if picture is not None: self.tiles[i].write(np.ascontiguousarray(picture))
            self._quad(self.tiles[i], (0, y, TILE[0], y + TILE[1]))
            for box, kind, hot in sorted(boxes, key=lambda b: b[2]):
                bars += [(e, ALERT if hot else COLOR[kind]) for e in edges(box, TILE[0] / 1920, (0, y), 4 if hot else 2)]
            if i: bars.append(((0, y - 1, TILE[0], y + 1), INK))
        bars.append(((self.side - 1, 0, self.side + 1, SIZE[1]), INK))
        v = np.array([[*p, *(c / 255 for c in col)] for (x0, y0, x1, y1), col in bars for p in ((x0, y0), (x1, y0), (x0, y1), (x0, y1), (x1, y0), (x1, y1))], "f4")
        self.strokes.orphan(max(self.strokes.size, v.nbytes)); self.strokes.write(v); self.stroke_vao.render(moderngl.TRIANGLES, vertices=len(v))
        for i, name in enumerate(self.names): self._label(0, i * TILE[1], ((name, "SemiBold"),), 20)
        x, y = self.side + 40, 40
        if notes.get("alert"):
            seconds, blind = notes["alert"]; when = f"{seconds:.1f} s" if seconds >= .1 else "now"
            _, h = self._label(x, y, (("Near miss ahead" if seconds >= .1 else "Near miss", "Bold"), (when, "Bold")), 54, FILL, ALERT)
            if blind: self._label(x, y + h, (("Neither can see the other", "SemiBold"),), 34)
        y = SIZE[1] - 40
        for text in notes.get("totals", ()): w, _ = self._label(x, y, tuple(text), 30, bottom=True); x += w + 12

    def stream(self, *frame):
        """Starts this frame and returns the one before it (None the first time): RGBA, top row first."""
        self.render(*frame); self.out.read_into(self.pbo[self.turn % 2], components=4, alignment=1); self.turn += 1
        return None if self.turn < 2 else np.frombuffer(self.pbo[self.turn % 2].read(), np.uint8).reshape(SIZE[1], SIZE[0], 4)

    def draw(self, *frame):
        """This frame, RGB, top row first."""
        self.render(*frame); return np.frombuffer(self.out.read(components=3, alignment=1), np.uint8).reshape(SIZE[1], SIZE[0], 3).copy()
