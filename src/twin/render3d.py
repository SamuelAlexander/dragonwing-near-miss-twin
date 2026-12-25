"""The live 3D floor: solid models on a drawn warehouse floor, seen from any camera.

    view = View3D(json.load(open("configs/warehouse_022.json")), (1920, 1080), look="night")
    image = view.draw(state, orbit([-62, -89, 0.5], 22, 57, 38, 32))     # RGB, uint8, (height, width, 3)

World: metres, z up. The state is the live app's: objects with their future path, and conflicts.
An object may also carry "reveal": True, which shows the part of it that racks hide as a solid shape in the
alert color. OpenGL 3.3 only, so it runs on a Mac and, with backend="egl", headless on Linux and Mesa.

Per frame: one shadow map, then one 4x MSAA pass.
"""
import math

import moderngl
import numpy as np

try:
    from . import models3d as M
except ImportError:
    import models3d as M

EYE = 1.80          # a seated driver's eye, just under the roof of a 2.1 m guard
MAX_CONFLICTS = 8
FAR_PERSON = 16.0   # metres from the camera; with a crowd, people beyond this use the coarse mesh


def _lin(c):
    """'#RRGGBB' to linear RGB."""
    c = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# Colors are what an unshadowed, upward face shows on screen. palette: material -> (color, gloss)
_ALERT, _WARN, _AZURE, _BONE = "#F0343A", "#FACA34", "#1E9EFF", "#F2F4EE"
LOOKS = {
    # the brand's petrol ground; only people, trucks and the conflict stand out
    "night": {
        "ground": "#172825", "floor": "#24403B", "joint": 0.16, "cab": "#1A2A27", "alert": _ALERT, "warn": _WARN, "shade": "#060D0C",
        "path": {"person": _BONE, "forklift": _AZURE}, "path_alpha": 0.78, "on_alert": _BONE,
        "sun": (108, 62, 0.58), "sun_tint": (1.06, 1.0, 0.93), "bounce": 0.66, "fill": 0.36, "shadow": 2048, "ao": 0.85,
        "vary": 0.13, "detail": 0.35, "tape": 0.0,
        "palette": {M.PAINT: (_AZURE, 0.35), M.FRAME: ("#D3DAD3", 0.2), M.TYRE: ("#1A2B28", 0.1), M.SEAT: ("#20332F", 0.1),
                    M.STEEL: ("#EDF0EA", 0.3), M.HUB: ("#E2E7DF", 0.2), M.BODY: (_BONE, 0.08), M.VEST: (_AZURE, 0.08),
                    M.BAND: (_BONE, 0.1), M.CARTON: ("#37645C", 0.0), M.CRATE: ("#305A53", 0.0), M.PALLET: ("#294C46", 0.0),
                    M.UPRIGHT: ("#4B8077", 0.12), M.BEAM: ("#588E84", 0.12), M.DECK: ("#1F3732", 0.0),
                    M.GUARD: ("#6F9A92", 0.12), M.CORE: ("#1D332E", 0.0)}},
    # an architect's scale model in soft daylight
    "model": {
        "ground": "#E6E9E2", "floor": "#F0F2EC", "joint": 0.05, "cab": "#314A45", "alert": _ALERT, "warn": _WARN, "shade": "#4A605A",
        "path": {"person": _AZURE, "forklift": _AZURE}, "path_alpha": 0.72, "on_alert": "#FFFFFF",
        "sun": (108, 60, 0.46), "sun_tint": (1.02, 1.0, 0.97), "bounce": 0.66, "fill": 0.20, "shadow": 1280, "ao": 0.9,
        "vary": 0.035, "detail": 0.25, "tape": 0.0,
        "palette": {M.PAINT: (_AZURE, 0.35), M.FRAME: ("#2F4A45", 0.2), M.TYRE: ("#172825", 0.1), M.SEAT: ("#172825", 0.1),
                    M.STEEL: ("#4A605A", 0.3), M.HUB: ("#E2E7DF", 0.2), M.BODY: ("#4A605A", 0.08), M.VEST: (_AZURE, 0.08),
                    M.BAND: ("#F7F8F4", 0.1), M.CARTON: ("#F0F2EC", 0.0), M.CRATE: ("#EBEEE6", 0.0), M.PALLET: ("#E2E6DD", 0.0),
                    M.UPRIGHT: ("#F7F8F4", 0.05), M.BEAM: ("#F7F8F4", 0.05), M.DECK: ("#DDE2D9", 0.0),
                    M.GUARD: ("#F7F8F4", 0.05), M.CORE: ("#A9B4AC", 0.0)}},
    # the warehouse's own colors, a little simplified
    "real": {
        "ground": "#A3A8A6", "floor": "#8C908E", "joint": 0.30, "cab": "#1D2022", "alert": _ALERT, "warn": _WARN, "shade": "#16191A",
        "path": {"person": _BONE, "forklift": _AZURE}, "path_alpha": 0.80, "on_alert": "#FFFFFF",
        "sun": (108, 62, 0.54), "sun_tint": (1.05, 1.0, 0.94), "bounce": 0.60, "fill": 0.27, "shadow": 2048, "ao": 1.0,
        "vary": 0.10, "detail": 1.0, "tape": 1.0,
        "palette": {M.PAINT: ("#FFC20E", 0.35), M.FRAME: ("#2B2F31", 0.2), M.TYRE: ("#1D1F20", 0.1), M.SEAT: ("#1D1F20", 0.1),
                    M.STEEL: ("#5A6063", 0.35), M.HUB: ("#D7DAD8", 0.2), M.BODY: ("#E4E5E1", 0.05), M.VEST: ("#FF7A1A", 0.08),
                    M.BAND: ("#F7F8F4", 0.1), M.CARTON: ("#CDAA7D", 0.0), M.CRATE: ("#DDBF92", 0.0), M.PALLET: ("#B08C62", 0.0),
                    M.UPRIGHT: ("#235A97", 0.15), M.BEAM: ("#D2691F", 0.15), M.DECK: ("#2C2F30", 0.0),
                    M.GUARD: ("#EDB51E", 0.15), M.CORE: ("#40362F", 0.0)}},
}

# ---------------------------------------------------------------- shaders
_COMMON = """
#version 330
uniform vec3 eye;
uniform mat4 sun_m;
uniform vec3 sun_dir, sun_col, sky_col, bounce_col, fill_dir, fill_col, ground;
uniform vec4 palette[17];
uniform vec2 fog;
uniform float texel, ao_gain;       // texel: the shadow map's, in metres
uniform sampler2DShadow shadow_map;
uniform sampler3D ao_vol;
uniform vec3 ao_min, ao_size;
uniform vec4 conflict[8];
uniform vec4 conflict_col[8];
uniform int n_conflict;

float sun_light(vec3 p, vec3 n) {
    float slope = clamp(1.0 - dot(n, sun_dir), 0.0, 1.0);
    vec4 q = sun_m * vec4(p + (n * (0.8 + 1.6 * slope) + sun_dir * 0.8) * texel, 1.0);
    vec3 c = q.xyz * 0.5 + 0.5;
    if (any(lessThan(c, vec3(0.0))) || any(greaterThan(c, vec3(1.0)))) return 1.0;
    vec2 step_ = 1.5 / vec2(textureSize(shadow_map, 0));      // 4 x 4 filtered taps, an even ramp about 7 texels wide
    float s = 0.0;
    for (int i = 0; i < 16; i++)
        s += texture(shadow_map, vec3(c.xy + (vec2(i % 4, i / 4) - 1.5) * step_, c.z));
    return s / 16.0;
}

float room_ao(vec3 p, vec3 n) {
    vec2 o = texture(ao_vol, (p + n * 0.22 - ao_min) / ao_size).rg;
    float a = 1.0 - clamp((o.r - 0.12) * 1.5, 0.0, 0.72) * ao_gain;
    float b = 1.0 - clamp((o.g - 0.10) * 1.3, 0.0, 0.55) * ao_gain;
    float low = 1.0 - 0.28 * ao_gain * exp(-max(p.z, 0.0) / 0.22) * (1.0 - clamp(n.z, 0.0, 1.0));
    return a * b * low;
}

vec3 light(vec3 p, vec3 n, float ao) {
    float d = max(dot(n, sun_dir), 0.0);
    vec3 l = mix(bounce_col, sky_col, n.z * 0.5 + 0.5) * ao;
    l += fill_col * max(dot(n, fill_dir), 0.0) * ao;
    if (d > 0.0) l += sun_col * d * sun_light(p, n) * mix(1.0, ao, 0.35);
    return l;
}

vec3 finish(vec3 c, vec3 p) {
    c = mix(c, ground, smoothstep(fog.x, fog.y, distance(p, eye)));
    c = clamp(c, 0.0, 1.0);
    c = mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
    // half a grey level of noise, so that soft gradients do not band
    return c + (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
}

// how much of this floor point lies in a conflict stretch, and its color
vec4 stretch(vec2 p) {
    vec4 best = vec4(0.0);
    for (int i = 0; i < n_conflict; i++) {
        vec2 c = 0.5 * (conflict[i].xy + conflict[i].zw), h = 0.5 * (conflict[i].zw - conflict[i].xy);
        vec2 q = abs(p - c) - h + 0.12;
        float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - 0.12;
        float w = max(fwidth(d), 1e-4);
        float a = clamp(0.5 - d / w, 0.0, 1.0) * conflict_col[i].a;
        if (a > best.a) best = vec4(conflict_col[i].rgb, a);
    }
    return best;
}
"""

_BOX_VS = """
#version 330
uniform mat4 vp;
in vec3 corner; in vec3 face;
in vec3 i_pos; in vec3 i_half; in vec3 i_x; in vec3 i_y; in vec2 i_mat;
out vec3 world, local; flat out vec3 half_size, axis, ax, ay, az; flat out vec2 mat_tint;
void main() {
    ax = i_x; ay = i_y; az = cross(i_x, i_y);
    half_size = i_half; axis = face; local = corner * i_half; mat_tint = i_mat;
    world = i_pos + ax * local.x + ay * local.y + az * local.z;
    gl_Position = vp * vec4(world, 1.0);
}
"""

_BOX_FS = _COMMON + """
uniform float vary, detail, tape;
in vec3 world, local; flat in vec3 half_size, axis, ax, ay, az; flat in vec2 mat_tint;
out vec4 color;
void main() {
    int m = int(mat_tint.x + 0.5);
    vec3 albedo = palette[m].rgb * (1.0 + mat_tint.y * vary);
    // a drawn bevel: the normal turns near the edges, and fades out where a bevel is under a pixel
    vec3 free = 1.0 - abs(axis);
    vec3 d = half_size - abs(local);
    float px = max(length(fwidth(local)), 1e-5);
    float bevel = min(m == 9 ? 0.016 : 0.011, 0.35 * min(half_size.x, min(half_size.y, half_size.z)));
    vec3 bend = clamp(1.0 - d / bevel, 0.0, 1.0) * free;
    float show = clamp(bevel / px * 0.8, 0.0, 1.0);
    vec3 nl = normalize(axis + sign(local) * bend * bend * 0.9 * show);
    vec3 n = normalize(ax * nl.x + ay * nl.y + az * nl.z);
    vec3 e = d + abs(axis) * 10.0;
    float edge = min(e.x, min(e.y, e.z));
    if (m == 9 || m == 10) {                 // goods touch each other: the seams are darker
        albedo *= 1.0 - 0.30 * exp(-edge / 0.014) * clamp(0.02 / px, 0.0, 1.0);
        if (m == 9 && tape > 0.0) {
            float t = abs(local.x) - 0.030;
            float strip = clamp(0.5 - t / px, 0.0, 1.0);
            if (abs(axis.z) < 0.5) strip *= abs(axis.y) * clamp(0.5 + (local.z - half_size.z + 0.10) / px, 0.0, 1.0);
            albedo = mix(albedo, albedo * vec3(1.13, 1.13, 1.10), strip * tape);
        }
        if (m == 10) {                       // a crate: boards inside a frame
            float f = clamp(0.5 + (edge - 0.075) / px, 0.0, 1.0);
            float line = exp(-abs(edge - 0.075) / 0.008) * clamp(0.02 / px, 0.0, 1.0);
            albedo *= 1.0 - detail * (0.09 * f + 0.28 * line);
        }
    }
    vec3 l = light(world, n, room_ao(world, n));
    vec3 h = normalize(sun_dir + normalize(eye - world));
    vec3 c = albedo * l + palette[m].a * 0.35 * pow(max(dot(n, h), 0.0), 40.0) * sun_col;
    color = vec4(finish(c, world), 1.0);
}
"""

_MESH_VS = """
#version 330
uniform mat4 vp;
uniform vec4 place;    // x, y, cos yaw, sin yaw
in vec3 in_pos; in vec3 in_normal; in vec4 in_rest;
out vec3 world, normal; out vec3 rest; flat out int mat;
vec3 turn(vec3 v) { return vec3(v.x * place.z - v.y * place.w, v.x * place.w + v.y * place.z, v.z); }
void main() {
    world = turn(in_pos) + vec3(place.xy, 0.0);
    normal = turn(in_normal);
    mat = int(in_rest.x + 0.5); rest = in_rest.yzw;
    gl_Position = vp * vec4(world, 1.0);
}
"""

_MESH_FS = _COMMON + """
uniform vec3 cab;
uniform float in_cab;
in vec3 world, normal; in vec3 rest; flat in int mat;
out vec4 color;
void main() {
    vec3 n = normalize(normal);
    vec4 m = palette[mat];
    if (mat != 0) m = mix(m, vec4(cab, 0.10), in_cab);
    if (mat == 6) {
        float on = clamp(0.5 + rest.y / max(fwidth(rest.y), 1e-5), 0.0, 1.0);
        float z = abs(rest.z - 1.075) - 0.026;
        float band = clamp(0.5 - z / max(fwidth(rest.z), 1e-5), 0.0, 1.0);
        m = mix(m, mix(palette[7], palette[8], band), on);
    }
    vec3 v = normalize(eye - world);
    float ao = rest.x * mix(1.0, room_ao(world, n), 0.6);
    vec3 l = light(world, n, ao);
    vec3 h = normalize(sun_dir + v);
    vec3 c = m.rgb * l + m.a * 0.5 * pow(max(dot(n, h), 0.0), 50.0) * sun_col * ao;
    c += m.a * 0.35 * pow(1.0 - max(dot(n, v), 0.0), 4.0) * sky_col * ao;
    color = vec4(finish(c, world), 1.0);
}
"""

_FLOOR_VS = """
#version 330
uniform mat4 vp;
in vec2 in_xy;
out vec3 world;
void main() { world = vec3(in_xy, 0.0); gl_Position = vp * vec4(world, 1.0); }
"""

_FLOOR_FS = _COMMON + """
uniform vec3 floor_col;
uniform vec4 floor_rect;
uniform float joint;
uniform sampler2D heat_map;      // near misses so far, 0 to 1, over heat_rect
uniform vec4 heat_rect;
uniform float heat_gain;
uniform vec3 heat_low, heat_high;
in vec3 world;
out vec4 color;
void main() {
    vec3 n = vec3(0.0, 0.0, 1.0);
    vec2 p = world.xy;
    vec2 g = abs(fract((p - floor_rect.xy) / vec2(4.10, 3.34)) - 0.5) * vec2(4.10, 3.34);
    vec2 fw = fwidth(p);
    vec2 w = max(vec2(0.008), fw * 0.6);
    vec2 line = clamp(0.5 - (vec2(2.05, 1.67) - g - w) / max(fw, vec2(1e-4)), 0.0, 1.0) * min(vec2(1.0), 0.008 / w);
    vec3 albedo = floor_col * (1.0 - joint * max(line.x, line.y));
    vec2 q = max(floor_rect.xy - p, p - floor_rect.zw);
    albedo = mix(albedo, ground, smoothstep(0.0, 6.0, max(q.x, q.y)));
    float ao = room_ao(world, n);
    vec3 l = light(world, n, ao);
    vec4 s = stretch(p);
    // the conflict stretch is paint on this floor: it takes the shadows, only softer, so it stays red
    float hot = heat_gain > 0.0 ? texture(heat_map, (p - heat_rect.xy) / (heat_rect.zw - heat_rect.xy)).r : 0.0;
    vec3 paint = mix(heat_low, heat_high, smoothstep(0.30, 0.95, hot)) * mix(vec3(1.0), l, 0.55);
    vec3 c = mix(albedo * l, paint, heat_gain * 0.88 * smoothstep(0.03, 0.55, hot));
    c = mix(c, s.rgb * mix(vec3(1.0), l, 0.55), s.a);
    color = vec4(finish(c, world), 1.0);
}
"""

_PATH_VS = """
#version 330
uniform mat4 vp;
in vec3 in_pos; in vec2 in_t;
out vec3 world; out vec2 t;
void main() { world = in_pos; t = in_t; gl_Position = vp * vec4(world, 1.0); }
"""

_PATH_FS = _COMMON + """
uniform vec3 path_col, path_on_alert;
uniform float path_alpha;
in vec3 world; in vec2 t;
out vec4 color;
void main() {
    vec4 s = stretch(world.xy);
    vec3 c = mix(path_col, path_on_alert, step(0.5, s.a));
    vec3 l = light(world, vec3(0.0, 0.0, 1.0), room_ao(world, vec3(0.0, 0.0, 1.0)));
    float a = path_alpha * pow(1.0 - t.x, 1.1) * smoothstep(0.0, 0.10, t.x) * (1.0 - smoothstep(fog.x, fog.y, distance(world, eye)));
    color = vec4(finish(c * mix(vec3(1.0), l, 0.55), world), a);
}
"""

_BLOB_VS = """
#version 330
uniform mat4 vp;
uniform vec4 place;
uniform vec2 pad;      // size of the square, and its centre ahead of the object
in vec2 in_xy;
out vec2 uv; out vec3 world;
void main() {
    uv = in_xy * 0.5 + 0.5;
    vec2 q = in_xy * pad.x * 0.5 + vec2(pad.y, 0.0);
    world = vec3(q.x * place.z - q.y * place.w + place.x, q.x * place.w + q.y * place.z + place.y, 0.008);
    gl_Position = vp * vec4(world, 1.0);
}
"""

_BLOB_FS = """
#version 330
uniform sampler2DArray blobs;
uniform float layer, blob_gain;
uniform vec3 shade, eye;
uniform vec2 fog;
in vec2 uv; in vec3 world;
out vec4 color;
void main() {
    float a = texture(blobs, vec3(uv, layer)).r;
    vec2 e = abs(uv * 2.0 - 1.0);
    a *= 1.0 - smoothstep(0.75, 1.0, max(e.x, e.y));
    color = vec4(shade, clamp(a * blob_gain, 0.0, 0.92) * (1.0 - smoothstep(fog.x, fog.y, distance(world, eye))));
}
"""

_FLAT_FS = """
#version 330
uniform vec3 flat_col, eye;
in vec3 world, normal; in vec3 rest; flat in int mat;
out vec4 color;
void main() {
    // one solid color with only a hint of form
    float form = 0.90 + 0.10 * clamp(dot(normalize(normal), normalize(eye - world + vec3(0.0, 0.0, 3.0))), 0.0, 1.0);
    vec3 c = flat_col * form;
    color = vec4(mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)), 1.0);
}
"""

_EMPTY_FS = "#version 330\nvoid main() {}\n"
_COPY_VS = """#version 330
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3 : -1, gl_VertexID == 2 ? 3 : -1, 0, 1); }
"""
_COPY_FS = """#version 330
uniform sampler2D racks;
void main() { gl_FragDepth = texelFetch(racks, ivec2(gl_FragCoord.xy), 0).r; }
"""


# ---------------------------------------------------------------- cameras
def orbit(target, distance, azimuth, elevation, fov=32.0):
    """A camera on a sphere round the target. Degrees; azimuth from +x towards +y; fov is vertical."""
    a, e = math.radians(azimuth), math.radians(elevation)
    d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    target = np.array(target, float)
    return {"eye": target + distance * d, "target": target, "fov": float(fov)}


def driver_seat(forklift, eye=EYE, look_down=7.0, fov=62.0):
    """The view from the seat, 0.3 m behind the truck's middle and along its heading. The driver's own figure
    is left out of this view and the truck is drawn dark, as a frame round it."""
    c, s = math.cos(forklift["yaw"]), math.sin(forklift["yaw"])
    x, y = forklift["xy"]
    p = np.array([x - 0.3 * c, y - 0.3 * s, eye])
    down = math.radians(look_down)
    target = p + 8.0 * np.array([c * math.cos(down), s * math.cos(down), -math.sin(down)])
    return {"eye": p, "target": target, "fov": float(fov), "ego": forklift["id"]}


def lerp(a, b, t):
    """The camera between a (t = 0) and b (t = 1): it starts and stops gently and swings round the target."""
    t = min(1.0, max(0.0, t))
    t = t * t * t * (t * (6 * t - 15) + 10)
    ta, tb = np.asarray(a["target"], float), np.asarray(b["target"], float)
    da, db = np.asarray(a["eye"], float) - ta, np.asarray(b["eye"], float) - tb
    ra, rb = np.linalg.norm(da), np.linalg.norm(db)
    ua, ub = da / ra, db / rb
    turn = math.acos(float(np.clip(ua @ ub, -1, 1)))
    if turn < 1e-4 or turn > math.pi - 1e-3:
        u = (1 - t) * ua + t * ub + (0 if turn < 1 else 4 * t * (1 - t)) * np.array([0, 0, 1.0])
        u /= np.linalg.norm(u)
    else:
        u = (math.sin((1 - t) * turn) * ua + math.sin(t * turn) * ub) / math.sin(turn)
    target = (1 - t) * ta + t * tb
    out = {"eye": target + u * ra ** (1 - t) * rb ** t, "target": target, "fov": (1 - t) * a["fov"] + t * b["fov"]}
    ego = b.get("ego") if t > 0.93 else a.get("ego") if t < 0.07 else None
    return out if ego is None else {**out, "ego": ego}


def _look_at(eye, target, up=(0, 0, 1.0)):
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, (0, 1.0, 0))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def view_matrix(camera, size, near=0.08, far=250.0):
    """World to clip space, a 4 x 4 matrix for column vectors."""
    f = 1 / math.tan(math.radians(camera["fov"]) / 2)
    p = np.zeros((4, 4))
    p[0, 0], p[1, 1] = f * size[1] / size[0], f
    p[2, 2], p[2, 3], p[3, 2] = (far + near) / (near - far), 2 * far * near / (near - far), -1
    return p @ _look_at(np.asarray(camera["eye"], float), camera["target"])


def project(camera, size, xyz):
    """World points (n, 3) to pixels (n, 2), rows counted from the top, and the depth in metres (n,)."""
    q = np.c_[np.atleast_2d(xyz), np.ones(len(np.atleast_2d(xyz)))] @ view_matrix(camera, size).T
    ndc = q[:, :2] / q[:, 3:]
    return np.c_[(ndc[:, 0] + 1) / 2 * size[0], (1 - ndc[:, 1]) / 2 * size[1]], q[:, 3]


# ---------------------------------------------------------------- the renderer
class View3D:
    def __init__(self, plan, size=(1920, 1080), look="night", backend=None):
        self.plan, self.size, self.look = plan, tuple(size), LOOKS[look]
        kw = {"backend": backend} if backend else {}
        self.ctx = ctx = moderngl.create_context(standalone=True, require=330, **kw)
        self.rects = np.array([b["rect"] for b in plan["blocks"]], float).reshape(-1, 4); room = self.rects if len(self.rects) else np.array([plan["floor"]], float)   # a hall without racks has only its floor
        lo, hi = room[:, :2].min(0), room[:, 2:].max(0)
        self.floor = plan.get("floor") or [*(lo - 6), *(hi + 6)]
        self.top = max((b["height"] for b in plan["blocks"]), default=3.0)
        self.lo, self.hi = np.r_[lo - 4, 0.0], np.r_[hi + 4, self.top + 0.6]

        prog = lambda vs, fs: ctx.program(vertex_shader=vs, fragment_shader=fs)
        self.p = {"box": prog(_BOX_VS, _BOX_FS), "mesh": prog(_MESH_VS, _MESH_FS), "floor": prog(_FLOOR_VS, _FLOOR_FS),
                  "path": prog(_PATH_VS, _PATH_FS), "blob": prog(_BLOB_VS, _BLOB_FS), "flat": prog(_MESH_VS, _FLAT_FS),
                  "box_depth": prog(_BOX_VS, _EMPTY_FS), "mesh_depth": prog(_MESH_VS, _EMPTY_FS), "copy": prog(_COPY_VS, _COPY_FS)}
        self._racks()
        self._meshes()
        self._floor()
        self._targets()
        self._light()
        self._set_look()
        self.triangles = 0
        self.set_heat(np.zeros((1, 1)), self.floor)

    def set_heat(self, level, rect):
        """The near-miss heat map (rows from low y, 0 to 1) and the floor it covers; state["heat"] is how strongly it shows."""
        level = (np.clip(level, 0, 1) * 255).astype("u1")
        if hasattr(self, "heat"): self.heat.release()
        self.heat = self.ctx.texture(level.shape[::-1], 1, level.tobytes(), alignment=1)
        self.heat.repeat_x = self.heat.repeat_y = False
        self._set(heat_rect=rect)

    # ---- set-up
    def _racks(self):
        ctx = self.ctx
        boxes = np.concatenate([M.rack_boxes(b, seed=i + 3) for i, b in enumerate(self.plan["blocks"] or [dict(rect=[-500, -500, -499, -499], height=1.0)])]).astype("f4")
        boxes = boxes[np.argsort(boxes[:, 12] == M.PALLET, kind="stable")]      # pallets last: they cast no shadow
        self.n_boxes, self.n_casters = len(boxes), int((boxes[:, 12] != M.PALLET).sum())
        verts = []
        for a in range(3):
            for s in (1, -1):
                n, u = np.zeros(3), np.zeros(3)
                n[a], u[(a + 1) % 3] = s, 1
                w = np.cross(n, u)
                for i, j in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)):
                    verts.append(np.r_[n + i * u + j * w, n])
        cube = ctx.buffer(np.array(verts, "f4").tobytes())
        inst = ctx.buffer(boxes.tobytes())
        def vao(p):
            have = [n for n in ("i_pos", "i_half", "i_x", "i_y", "i_mat") if n in p]
            assert len(have) == 5 or p is self.p["box_depth"]
            fmt = " ".join(f"{k}f" if n in p else f"{k * 4}x" for n, k in
                           (("i_pos", 3), ("i_half", 3), ("i_x", 3), ("i_y", 3), ("i_mat", 2))) + "/i"
            corner = "3f 3f" if "face" in p else "3f 12x"
            return ctx.vertex_array(p, [(cube, corner, *(["corner", "face"] if "face" in p else ["corner"])),
                                        (inst, fmt, *have)])
        self.box_vao, self.box_depth = vao(self.p["box"]), vao(self.p["box_depth"])
        self._volume(boxes)

    def _volume(self, boxes, cell=0.125):
        """How full the space is around each point, blurred twice: near for contact, wide for the aisles."""
        from scipy.ndimage import gaussian_filter
        lo = self.lo - [0, 0, 0.5]
        shape = np.ceil((self.hi - lo) / cell).astype(int)
        grid = np.zeros(shape, "f4")
        half = np.abs(boxes[:, 6:9]) * boxes[:, 3:4] + np.abs(boxes[:, 9:12]) * boxes[:, 4:5]
        half += np.abs(np.cross(boxes[:, 6:9], boxes[:, 9:12])) * boxes[:, 5:6]
        solid = np.isin(boxes[:, 12], (M.CARTON, M.CRATE, M.PALLET, M.CORE, M.DECK, M.BEAM, M.GUARD))
        for a, b in zip(boxes[solid, :3] - half[solid], boxes[solid, :3] + half[solid]):
            i, j = (a - lo) / cell, (b - lo) / cell
            cover = []
            for k in range(3):
                c = np.arange(max(0, int(i[k])), min(shape[k], int(np.ceil(j[k]))))
                cover.append((c, np.clip(np.minimum(c + 1, j[k]) - np.maximum(c, i[k]), 0, 1)))
            (x, wx), (y, wy), (z, wz) = cover
            if len(x) and len(y) and len(z):
                grid[x[0]:x[-1] + 1, y[0]:y[-1] + 1, z[0]:z[-1] + 1] += wx[:, None, None] * wy[:, None] * wz
        np.minimum(grid, 1, out=grid)
        near = gaussian_filter(grid, 0.20 / cell, truncate=2.5)
        wide = gaussian_filter(near, 0.75 / cell, truncate=2.0)
        data = np.stack([near, wide], -1).transpose(2, 1, 0, 3)
        tex = self.ctx.texture3d(tuple(int(s) for s in shape), 2, (np.clip(data, 0, 1) * 255).astype("u1").tobytes(), alignment=1)
        tex.repeat_x = tex.repeat_y = tex.repeat_z = False
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.ao_vol, self.ao_min, self.ao_size = tex, lo, shape * cell

    def _meshes(self):
        ctx = self.ctx
        self.meshes, blobs = {}, []
        for name, m in M.load().items():
            vbo, ibo = ctx.buffer(m["vertices"].tobytes()), ctx.buffer(m["faces"].tobytes())
            full = [(vbo, "3f 3f 4f", "in_pos", "in_normal", "in_rest")]
            layer = len(blobs)
            if name.endswith("_far"):
                layer = None
            else:
                blobs.append(m["blob"])
            self.meshes[name] = {"draw": ctx.vertex_array(self.p["mesh"], full, ibo),
                                 "flat": ctx.vertex_array(self.p["flat"], self._only(self.p["flat"], vbo), ibo),
                                 "depth": ctx.vertex_array(self.p["mesh_depth"], self._only(self.p["mesh_depth"], vbo), ibo),
                                 "n": len(m["faces"]), "layer": layer}
        for name in self.meshes:
            if name.endswith("_far"):
                self.meshes[name]["layer"] = self.meshes[name[:-4]]["layer"]
        blobs = np.array(blobs)
        self.blobs = ctx.texture_array((96, 96, len(blobs)), 1, blobs.tobytes(), alignment=1)
        self.blobs.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.blobs.repeat_x = self.blobs.repeat_y = False

    @staticmethod
    def _only(p, vbo):
        """The mesh's vertex layout with the attributes this program keeps."""
        parts = [("in_pos", "3f", "12x"), ("in_normal", "3f", "12x"), ("in_rest", "4f", "16x")]
        return [(vbo, " ".join(f if n in p else pad for n, f, pad in parts), *[n for n, _, _ in parts if n in p])]

    def _floor(self):
        x0, y0, x1, y1 = self.floor
        r = 220
        quad = np.array([[x0 - r, y0 - r], [x1 + r, y0 - r], [x0 - r, y1 + r], [x1 + r, y1 + r]], "f4")
        self.floor_vao = self.ctx.vertex_array(self.p["floor"], [(self.ctx.buffer(quad.tobytes()), "2f", "in_xy")])
        unit = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], "f4")
        self.blob_vao = self.ctx.vertex_array(self.p["blob"], [(self.ctx.buffer(unit.tobytes()), "2f", "in_xy")])
        self.path_vbo = self.ctx.buffer(reserve=4096 * 20, dynamic=True)
        self.path_vao = self.ctx.vertex_array(self.p["path"], [(self.path_vbo, "3f 2f", "in_pos", "in_t")])

    def _targets(self):
        ctx, n = self.ctx, self.look["shadow"]
        samples = min(4, ctx.max_samples)
        self.msaa = ctx.framebuffer([ctx.renderbuffer(self.size, 4, samples=samples)], ctx.depth_renderbuffer(self.size, samples=samples))
        self.image = ctx.texture(self.size, 4)
        self.out = ctx.framebuffer([self.image])
        self.shadow = ctx.depth_texture((n, n))
        self.shadow.compare_func = "<="
        self.shadow.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow.repeat_x = self.shadow.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow)

    def _light(self):
        az, el, _ = self.look["sun"]
        a, e = math.radians(az), math.radians(el)
        self.sun = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        view = _look_at(self.sun * 60, np.zeros(3))
        corners = np.array([[x, y, z, 1] for x in (self.lo[0], self.hi[0]) for y in (self.lo[1], self.hi[1])
                            for z in (0, self.hi[2])]) @ view.T
        lo, hi = corners[:, :3].min(0), corners[:, :3].max(0)
        self.texel = float((hi - lo)[:2].max() / self.look["shadow"])
        s = np.eye(4)
        s[0, 0], s[1, 1], s[2, 2] = 2 / (hi - lo) * [1, 1, -1]
        s[:3, 3] = -(hi + lo) / (hi - lo) * [1, 1, -1]
        self.sun_m = s @ view
        # Racks never move, so their shadow is drawn once and copied into every frame's shadow map.
        ctx, n = self.ctx, self.look["shadow"]
        self.rack_shadow = ctx.depth_texture((n, n))
        self.rack_shadow.compare_func, self.rack_shadow.filter = "", (moderngl.NEAREST, moderngl.NEAREST)
        self.copy = ctx.vertex_array(self.p["copy"], [])
        ctx.framebuffer(depth_attachment=self.rack_shadow).use()
        ctx.enable_only(moderngl.DEPTH_TEST)
        ctx.clear(depth=1.0)
        self._set(vp=self.sun_m)
        self.box_depth.render(moderngl.TRIANGLES, instances=self.n_casters)

    def _set(self, **values):
        for p in self.p.values():
            for name, v in values.items():
                if name in p:
                    if isinstance(v, np.ndarray) and v.ndim == 2:
                        p[name].write((v.T if v.shape == (4, 4) else v).astype("f4").tobytes())
                    else:
                        p[name].value = tuple(map(float, v)) if np.ndim(v) else v

    def _set_look(self):
        k = self.look
        share, up = k["sun"][2], self.sun[2]
        sky = 1 - share * np.array(k["sun_tint"])             # an open, upward face adds up to exactly 1
        fill_dir = np.array([-self.sun[0], -self.sun[1], 0.35])
        fill_dir /= np.linalg.norm(fill_dir)
        fill = np.full(3, k["fill"])
        sky = sky - fill * fill_dir[2]
        palette = np.zeros((17, 4))
        for m, (c, gloss) in k["palette"].items():
            palette[m] = [*_lin(c), gloss]
        self._set(sun_m=self.sun_m, sun_dir=self.sun, sun_col=share * np.array(k["sun_tint"]) / up, sky_col=sky,
                  bounce_col=sky * k["bounce"], fill_dir=fill_dir, fill_col=fill, ground=_lin(k["ground"]),
                  palette=palette, texel=self.texel, ao_gain=k["ao"], ao_min=self.ao_min, ao_size=self.ao_size,
                  shadow_map=0, ao_vol=1, blobs=2, heat_map=3, heat_low=_lin(k["warn"]), heat_high=_lin(k["alert"]), vary=k["vary"], detail=k["detail"], tape=k["tape"],
                  floor_col=_lin(k["floor"]), floor_rect=self.floor, joint=k["joint"], shade=_lin_srgb(k["shade"]),
                  flat_col=_lin(k["alert"]), path_on_alert=_lin(k["on_alert"]), path_alpha=k["path_alpha"], cab=_lin(k["cab"]),
                  blob_gain=1.0 if k["ground"] < "#8" else 0.62)

    # ---- the parts of a frame
    def stretch(self, conflict):
        """The aisle floor that turns red: from the meeting point out to the nearest rack faces and rack ends,
        or to the conflict's radius where the aisle runs on."""
        x, y = conflict["xy"]
        r = float(conflict["radius"])
        reach = 1.5 * r + 0.5
        near = self.rects[(self.rects[:, 0] < x + reach) & (self.rects[:, 2] > x - reach)
                          & (self.rects[:, 1] < y + reach) & (self.rects[:, 3] > y - reach)]
        out = []
        for axis, c in ((0, x), (1, y)):
            low = [e for e in near[:, axis + 2] if e <= c] if len(near) else []
            high = [e for e in near[:, axis] if e >= c] if len(near) else []
            a, b = max(low, default=-1e9), min(high, default=1e9)
            out.append((a + 0.10 if a > c - reach else c - r, b - 0.10 if b < c + reach else c + r))
        return [out[0][0], out[1][0], out[0][1], out[1][1]]

    @staticmethod
    def _ribbons(objects):
        """Every path as triangles on the floor: [(kind, vertices)], trucks first, people over them."""
        groups = {}
        for o in objects:
            path = o.get("path")
            if path is not None and len(path) > 1 and math.dist(path[0], path[-1]) >= 0.3:
                groups.setdefault((o["kind"] == "person", len(path)), []).append((path, o.get("sigma", [0.0] * len(path))))
        out = []
        for (person, n), some in sorted(groups.items(), key=lambda g: g[0]):
            path, sigma = np.array([p for p, _ in some], float), np.array([w for _, w in some], float)
            tangent = np.gradient(path, axis=1)
            tangent /= np.maximum(np.linalg.norm(tangent, axis=2, keepdims=True), 1e-6)
            half = ((0.15 if person else 0.40) + sigma)[..., None]
            side = np.stack((-tangent[..., 1], tangent[..., 0]), 2) * half
            v = np.empty((len(some), n, 2, 5), "f4")                    # paths, points, left and right, x y z t edge
            v[:, :, 0, :2], v[:, :, 1, :2] = path + side, path - side
            v[..., 2], v[..., 3] = 0.007 if person else 0.006, np.linspace(0, 1, n)[None, :, None]
            v[:, :, 0, 4], v[:, :, 1, 4] = 1, -1
            quad = np.stack((v[:, :-1, 0], v[:, :-1, 1], v[:, 1:, 0], v[:, 1:, 0], v[:, :-1, 1], v[:, 1:, 1]), 2)
            out.append(("person" if person else "forklift", quad.reshape(-1, 5)))
        return out

    def _pick(self, o, eye):
        """The mesh names for one object."""
        far = "_far" if self.crowd and np.linalg.norm(eye[:2] - o["xy"]) > FAR_PERSON else ""
        if o["kind"] == "forklift":
            return ["truck", "driver" + far]
        name = f"walk{int(o.get('phase', 0) % 1 * M.PHASES):02d}" if o.get("speed", 1.0) > 0.15 else "stand"
        return [name + far]

    def draw(self, state, camera):
        """One frame as an RGB uint8 array (height, width, 3)."""
        self.render(state, camera)
        w, h = self.size
        return np.frombuffer(self.out.read(components=3, alignment=1), np.uint8).reshape(h, w, 3)[::-1].copy()

    def stream(self, state, camera):
        """Like draw(), but for video: starts this frame and returns the one before it (None the first time), as
        RGBA with the bottom row first, so the processor never waits for a picture that is still being drawn."""
        w, h = self.size
        if not hasattr(self, "pbo"):
            self.pbo, self.turn = [self.ctx.buffer(reserve=w * h * 4) for _ in range(2)], 0
        self.render(state, camera)
        self.out.read_into(self.pbo[self.turn % 2], components=4, alignment=1)
        self.turn += 1
        if self.turn < 2:
            return None
        return np.frombuffer(self.pbo[self.turn % 2].read(), np.uint8).reshape(h, w, 4)

    def render(self, state, camera):
        """Draw into self.image (a texture, bottom row first) without reading it back."""
        ctx, k = self.ctx, self.look
        eye = np.asarray(camera["eye"], float)
        hidden = set(state.get("hide", ()))
        objects = [o for o in state.get("objects", ()) if o["id"] not in hidden]
        self.crowd = sum(o["kind"] == "person" for o in objects) > 10
        focus = np.linalg.norm(eye - camera["target"])
        fog = camera.get("fog", (max(1.25 * focus, 14.0), max(3.6 * focus, 62.0)))
        vp = view_matrix(camera, self.size)

        conflicts = state.get("conflicts", ())[:MAX_CONFLICTS]
        rects, cols = np.zeros((MAX_CONFLICTS, 4)), np.zeros((MAX_CONFLICTS, 4))
        for i, c in enumerate(conflicts):
            rects[i] = self.stretch(c)
            level = c.get("level", "alert")
            cols[i] = [*_lin(k["warn" if level == "warn" else "alert"]), 1.0 if c.get("blind", True) else 0.6]
            if level == "calm":
                cols[i, 3] = 0
        self._set(eye=eye, fog=fog, conflict=rects, conflict_col=cols, n_conflict=len(conflicts))

        drawn = []                                            # (object, mesh, place)
        for o in objects:
            place = (*map(float, o["xy"]), math.cos(o["yaw"]), math.sin(o["yaw"]))
            for name in self._pick(o, eye):
                if not (name.startswith("driver") and camera.get("ego") == o["id"]):
                    drawn.append((o, self.meshes[name], place))

        self.shadow_fbo.use()
        ctx.enable_only(moderngl.DEPTH_TEST)
        self._set(vp=self.sun_m)
        self.rack_shadow.use(0)
        ctx.depth_func = "1"                                  # always: this replaces last frame's map
        self.copy.render(moderngl.TRIANGLES, vertices=3)
        ctx.depth_func = "<"
        for _, mesh, place in drawn:
            self.p["mesh_depth"]["place"].value = place
            mesh["depth"].render()

        # all of them cast shadows, but only those in the picture are drawn (3 m of margin)
        in_view = []
        for d in drawn:
            q = vp @ [*d[0]["xy"], 1.0, 1.0]
            if q[3] > -3 and abs(q[0]) < max(q[3], 0) + 3 * np.linalg.norm(vp[0, :3]) \
                    and abs(q[1]) < max(q[3], 0) + 3 * np.linalg.norm(vp[1, :3]):
                in_view.append(d)
        cast = sum(m["n"] for _, m, _ in drawn)
        drawn = in_view

        self.msaa.use()
        ground = _lin_srgb(k["ground"])
        ctx.clear(*ground, 1.0, depth=1.0)
        self._set(vp=vp, heat_gain=float(state.get("heat", 0.0)))
        self.shadow.use(0)
        self.ao_vol.use(1)
        self.blobs.use(2)
        self.heat.use(3)
        self.floor_vao.render(moderngl.TRIANGLE_STRIP)

        # on the floor: paths, then the contact shadows
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.msaa.depth_mask = False
        strips = self._ribbons(objects)
        if strips:
            data = np.concatenate([v for _, v in strips])
            self.path_vbo.orphan(max(self.path_vbo.size, data.nbytes))
            self.path_vbo.write(data)
            first = 0
            for kind, v in strips:
                self.p["path"]["path_col"].value = tuple(_lin(k["path"][kind]))
                self.path_vao.render(moderngl.TRIANGLES, vertices=len(v), first=first)
                first += len(v)
        for o, mesh, place in drawn:
            if mesh is self.meshes["driver"] or mesh is self.meshes["driver_far"]:
                continue
            self.p["blob"]["place"].value = place
            self.p["blob"]["pad"].value = (M.TRUCK_PAD, M.TRUCK_CX) if o["kind"] == "forklift" else (M.PERSON_PAD, 0.0)
            self.p["blob"]["layer"].value = float(mesh["layer"])
            self.blob_vao.render(moderngl.TRIANGLE_STRIP)
        self.msaa.depth_mask = True
        ctx.disable(moderngl.BLEND)

        ctx.enable(moderngl.CULL_FACE)
        self.box_vao.render(moderngl.TRIANGLES, instances=self.n_boxes)

        # revealed people: only where a rack is in front of them. Trucks drawn later still cover them.
        reveal = [d for d in drawn if d[0].get("reveal")]
        if reveal:
            ctx.depth_func = ">"
            self.msaa.depth_mask = False
            for _, mesh, place in reveal:
                self.p["flat"]["place"].value = place
                mesh["flat"].render()
            self.msaa.depth_mask = True
            ctx.depth_func = "<"

        for o, mesh, place in drawn:
            self.p["mesh"]["place"].value = place
            self.p["mesh"]["in_cab"].value = float(camera.get("ego") == o["id"])
            mesh["draw"].render()
        ctx.disable(moderngl.CULL_FACE)
        ctx.copy_framebuffer(self.out, self.msaa)
        moving = sum(m["n"] for _, m, _ in drawn)
        self.triangles, self.shadow_triangles = self.n_boxes * 12 + moving + 2, cast

    def release(self):
        self.ctx.release()


def _lin_srgb(c):
    """'#RRGGBB' to 0..1 screen values, for what is not shaded."""
    return tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
