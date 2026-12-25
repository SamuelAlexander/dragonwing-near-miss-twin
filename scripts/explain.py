#!/usr/bin/env python3
"""The three explainer clips, drawn from a saved run: what the app worked out, nothing staged on top.

    explain.py <clip> <boxes folder with cam0..3.jsonl> <video pattern with {} for the camera, 0 to 3> <out folder>
               [--shapes 4x3,4x5,9x16] [--fps 24] [--still seconds]   clip: floor, meet, sight or all

floor  a box in one camera, every camera's own guess on the floor, and the track they agree on
meet   both paths growing into the next 3 seconds, and the closest gap they predict
sight  the line from the driver's eye to the worker, against the racks
The app's own code (app/live.py, Twin) runs over the boxes, so every number on screen is its number for that frame."""
import argparse, json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]
from live import Twin
from small_print import STAGED, small_print
from twin import floorpoint as fp
from twin.boxes import KINDS
from twin.geometry import demo_cameras, load_cameras
from twin.predict import future
from twin.render3d import View3D, lerp, orbit, project
from twin.screen import ALERT, AZURE, BONE, FILL, INK, plate
from twin.sight import CHEST, DRIVER_EYE, Plan
AQUA = (84, 220, 232); SHAPES = {"4x3": (1600, 1200), "4x5": (1080, 1350), "9x16": (1080, 1920)}; OUT_FPS = 30
VIEW = dict(azimuth=-35, elevation=52)


def smooth(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)


class Canvas:
    """A picture and the few things we draw on it: strokes with an ink edge, labels, a point on the floor."""

    def __init__(self, image, camera=None):
        self.im, self.cam = image.copy(), camera; self.h, self.w = image.shape[:2]; self.k = min(self.w, self.h * 4 / 3) / 1600 * (1.25 if self.h > self.w else 1)

    def at(self, xyz): return project(self.cam, (self.w, self.h), np.atleast_2d(np.asarray(xyz, float)))[0][:, :2]

    def line(self, pts, color, width=5.0, alpha=1.0, closed=False):
        p = np.round(np.asarray(pts, float) * 16).astype(np.int32).reshape(1, -1, 2); over = self.im.copy()
        for c, w in ((INK, width + 3), (color, width)): cv2.polylines(over, p, closed, c, max(1, round(w * self.k)), cv2.LINE_AA, 4)
        self.im = cv2.addWeighted(over, alpha, self.im, 1 - alpha, 0) if alpha < 1 else over

    def dash(self, a, b, color, width=5.0, step=22):
        a, b = np.asarray(a, float), np.asarray(b, float); n = max(1, int(np.hypot(*(b - a)) / (step * self.k)))
        for i in range(0, n, 2): self.line([a + (b - a) * i / n, a + (b - a) * min(i + 1, n) / n], color, width)

    def fill(self, pts, color, alpha):
        over = self.im.copy(); cv2.fillPoly(over, np.round(np.asarray(pts, float) * 16).astype(np.int32).reshape(1, -1, 2), color, cv2.LINE_AA, 4); self.im = cv2.addWeighted(over, alpha, self.im, 1 - alpha, 0)

    def dot(self, p, color, r=9): 
        q = tuple(int(v * 16) for v in p); cv2.circle(self.im, q, int((r + 2) * self.k * 16), INK, -1, cv2.LINE_AA, 4); cv2.circle(self.im, q, int(r * self.k * 16), color, -1, cv2.LINE_AA, 4)

    def label(self, x, y, parts, size=36, fill=INK, frame=None, anchor="lt"):
        """anchor: l, c or r, then t, m or b. Stays inside the picture."""
        a = plate(tuple(parts), max(14, round(size * self.k)), fill, frame); h, w = a.shape[:2]; m = round(24 * self.k)
        x -= {"l": 0, "c": w / 2, "r": w}[anchor[0]]; y -= {"t": 0, "m": h / 2, "b": h}[anchor[1]]
        x, y = int(np.clip(x, m, self.w - w - m)), int(np.clip(y, m, self.h - h - m)); self.im[y:y + h, x:x + w] = a[..., :3]; return x, y, w, h

    def title(self, number, text): m = 40 * self.k; self.label(m, m, [(str(number), "Bold"), (text, "SemiBold")] if number else [(text, "SemiBold")], 44)


def ellipse(xy, cov, scale=2.0, n=48):
    """Floor outline (n, 3) that holds about 86 % of the guess (two standard deviations)."""
    w, v = np.linalg.eigh(cov); a = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.c_[xy + (v * np.sqrt(w) * scale @ np.stack((np.cos(a), np.sin(a)))).T, np.full(n, .02)]


class Run:
    def __init__(self, boxes, videos, fps, cams=None, plan=None, event=0):
        self.cams = cams or demo_cameras(); n = len(self.cams); rows = {}; self.fps, self.videos = fps, [cv2.VideoCapture(str(Path(videos.format(c)).expanduser())) for c in range(n)]
        for f in sorted(Path(boxes).expanduser().glob("cam*.jsonl")):
            for r in map(json.loads, f.open()): rows.setdefault(r["frame"], [[] for _ in range(n)])[r["cam"]] = [tuple(b) for b in r["boxes"]]
        self.plan_file = Path(plan or ROOT / "configs/warehouse_022.json"); self.plan = Plan.load(self.plan_file)
        twin = Twin(self.cams, self.plan); self.steps = []
        for f in sorted(rows):
            new = twin.step(f / fps, rows[f]); tracks = [(q.id, q.kind, q.x.copy(), q.P.copy(), dict(q.boxes), future(q)) for q in twin.tracks]
            self.steps.append(dict(frame=f, t=f / fps, state=twin.state(), tracks=tracks, found=list(twin.found), new=new, live=twin.alarm.active()))
        self.alerts = [(i, e) for i, s in enumerate(self.steps) for e in s["new"]][event:]

    def step(self, t): return self.steps[int(np.clip(round(t * self.fps), 0, len(self.steps) - 1))]

    def picture(self, cam, frame):
        v = self.videos[cam]
        if v.get(cv2.CAP_PROP_POS_FRAMES) != frame: v.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, im = v.read()
        if not ok: sys.exit(f"camera {cam} has no frame {frame}")
        return cv2.resize(im, (1920, 1080), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]


def crop(image, size, centre, zoom):
    """A window of the camera picture in the clip's shape, `zoom` times closer than the widest one; returns it and the mapping of pixels."""
    w, h = size; H, W = image.shape[:2]; ww = min(W, H * w / h) / zoom; hh = ww * h / w; x = np.clip(centre[0] - ww / 2, 0, W - ww); y = np.clip(centre[1] - hh / 2, 0, H - hh); k = w / ww
    out = cv2.warpAffine(image, np.array([[k, 0, -x * k], [0, k, -y * k]]), (w, h), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA); return out, lambda p: (np.asarray(p, float) - (x, y)) * k


def quiet(state, **change): return dict(state, conflicts=[], objects=[dict(o, path=[], sigma=[], level="calm") for o in state["objects"]], **change)


def clip_floor(run, view, size, seconds=8.0):
    """One moment, held still, seen by every camera."""
    i, event = run.alerts[0]; best = max(range(max(0, i - 40), i + 1), key=lambda j: sum(q[1] == "person" and len(q[4]) for q in run.steps[j]["tracks"])); s = run.steps[best]
    who = next(q for q in s["tracks"] if q[0] == event["person"]); seen = sorted(who[4], key=lambda c: -(who[4][c][3] - who[4][c][1])); first = seen[0]; box = np.array(who[4][first], float); foot = np.array([(box[0] + box[2]) / 2, box[3]])
    picture = run.picture(first, s["frame"]); guess = [(c, fp.locate(run.cams[c], np.array(who[4][c])[None], KINDS["person"])) for c in seen]; xy, P = who[2][:2], who[3][:2, :2]
    over = orbit((*xy, .3), 13, VIEW["azimuth"], 58)
    for k in range(int(seconds * OUT_FPS)):
        t = k / OUT_FPS
        if t < 2.6:
            z = 1 + 1.1 * smooth((t - .9) / 1.2); im, m = crop(picture, size, (box[:2] + box[2:]) / 2 + (0, 60), z); c = Canvas(im); a, b = m(box[:2]), m(box[2:])
            if t > .4: c.line([a, (b[0], a[1]), b, (a[0], b[1])], BONE, 6, closed=True)
            if t > 1.3: c.dot(m(foot), AQUA, 12); f = m(foot); c.label(f[0] + 34 * c.k, f[1], [("Feet touch the floor here", "SemiBold")], 32, anchor="lm")
            c.title(1, f"Camera {first + 1} boxes a person")
        else:
            done = smooth((t - 5.2) / .8); objects = [o for o in quiet(s["state"])["objects"] if o["id"] == who[0] and done > .5]
            c = Canvas(view.draw(dict(s["state"], objects=objects, conflicts=[], hide=[]), over), over)
            for n, (cam, g) in enumerate(guess):
                on = smooth((t - 2.9 - .35 * n) / .4) * (1 - .75 * done)
                if on <= .02: continue
                e = c.at(ellipse(g.xy[0], g.cov()[0])); c.fill(e, AQUA, .22 * on); c.line(e, AQUA, 5, on, closed=True)
                if done < .1 and on > .9: far = e[np.argmax((e - e.mean(0)) @ np.array([(1, 0), (-1, 0), (0, -1), (0, 1)][n % 4]))]; c.label(*far, [(f"Camera {cam + 1}", "SemiBold")], 30, anchor=("lm", "rm", "cb", "ct")[n % 4])
            if done > 0: e = c.at(ellipse(xy, P)); c.fill(e, BONE, .35 * done); c.line(e, BONE, 6, done, closed=True)
            sd = lambda C: 2 * float(np.sqrt(np.linalg.eigvalsh(C)[-1]))
            c.title(2, "Each camera guesses where, and how sure") if done < .5 else c.title(3, f"Together: sure to {sd(P):.1f} m")
        yield c.im


def clip_meet(run, view, size, slow=.5):
    """From before the alert to the moment itself; the predicted closest gap is drawn between the two paths."""
    i, event = run.alerts[0]; at = run.steps[i]["t"]; over = orbit((*event["where"], .3), 21, VIEW["azimuth"], VIEW["elevation"]); times = [at - 1.4 + k * slow / OUT_FPS for k in range(int(4.0 / slow * OUT_FPS))]
    for t in times:
        s = run.step(t); c = Canvas(view.draw(s["state"], over), over); by = {q[0]: q for q in s["tracks"]}; pair = next((q for q in s["found"] if (q.person, q.forklift) == (event["person"], event["forklift"])), None); live = pair and (pair.person, pair.forklift) in s["live"]
        if pair and pair.risk > .15 and pair.when > .15:
            n = int(round(pair.when / .1)); a, b = (np.r_[by[k][5][0][n], .05] for k in (pair.person, pair.forklift)); p, q = c.at([a, b]); tint = ALERT if live else BONE
            c.dash(p, q, BONE, 6); c.dot(p, BONE, 10); c.dot(q, AZURE, 10); c.label((p[0] + q[0]) / 2, min(p[1], q[1]) - 30 * c.k, [(f"{max(pair.gap, 0):.1f} m", "Bold"), (f"in {pair.when:.1f} s", "SemiBold")], 40, *((FILL, ALERT) if live else ()), anchor="cb")
        c.title("", "Where both will be in the next 3 seconds" if not live else "Closest gap under 1.5 m: warn now"); yield c.im


def clip_sight(run, view, size, slow=.5):
    i, event = run.alerts[0]; at = run.steps[i]["t"]; over = orbit((event["where"][0] - 1.5, event["where"][1] + 1, .5), 21 if size[0] > size[1] else 27, VIEW["azimuth"], VIEW["elevation"] + 8)
    for t in [at - .8 + k * slow / OUT_FPS for k in range(int(3.6 / slow * OUT_FPS))]:
        s = run.step(t); by = {q[0]: q for q in s["tracks"]}; state = quiet(s["state"]); [o.update(reveal=o["kind"] == "person") for o in state["objects"]]; c = Canvas(view.draw(state, over), over)
        if event["person"] in by and event["forklift"] in by:
            a, b = np.r_[by[event["forklift"]][2][:2], DRIVER_EYE], np.r_[by[event["person"]][2][:2], CHEST]; clear = bool(run.plan.clear(a[None, :2], b[None, :2])[0]); u = np.linspace(0, 1, 120); pts = a + (b - a) * u[:, None]
            inside = np.array([((r[0] < p[0] < r[2]) & (r[1] < p[1] < r[3]) & (p[2] < h)) for p in pts for r, h in [min(zip(run.plan.rect, run.plan.height), key=lambda q: max(q[0][0] - p[0], p[0] - q[0][2], q[0][1] - p[1], p[1] - q[0][3]))]]); q = c.at(pts)
            if clear: c.line([q[0], q[-1]], BONE, 7)
            else:
                stop = int(np.flatnonzero(inside)[0]) if inside.any() else len(u) // 2; c.line([q[0], q[stop]], BONE, 7); c.dash(q[stop], q[-1], ALERT, 7); r = 13 * c.k; x = q[stop]
                c.line([x - r, x + r], ALERT, 8); c.line([x + (-r, r), x + (r, -r)], ALERT, 8)
            c.dot(q[0], AZURE, 10); c.dot(q[-1], BONE, 10); c.label(q[0][0], q[0][1] - 40 * c.k, [("Driver", "SemiBold")], 30, anchor="cb"); c.label(q[-1][0], q[-1][1] - 40 * c.k, [("Worker", "SemiBold")], 30, anchor="cb")
            c.title("", "The driver can see the worker" if clear else "The rack hides the worker from the driver")
        yield c.im


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip"); ap.add_argument("boxes"); ap.add_argument("videos"); ap.add_argument("out", type=Path); ap.add_argument("--shapes", default="4x3"); ap.add_argument("--fps", type=float, default=24); ap.add_argument("--still", type=float, nargs="*")
    ap.add_argument("--scene", help="another recording: its folder, with --cams and --plan"); ap.add_argument("--cams"); ap.add_argument("--plan"); ap.add_argument("--event", type=int, default=0, help="which warning, from 0")
    ap.add_argument("--azimuth", type=float); ap.add_argument("--note", default=STAGED, help="small print, bottom left"); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); byid = {c.id[-4:]: c for c in load_cameras(Path(a.scene).expanduser())} if a.scene else {}
    run = Run(a.boxes, a.videos, a.fps, [byid[c] for c in a.cams.split(",")] if a.scene else None, a.plan, a.event); plan = json.loads(run.plan_file.read_text())
    if a.azimuth is not None: VIEW["azimuth"] = a.azimuth
    sys.path.insert(0, str(Path.home() / "Projects/studio/brand"))
    try: import tokens as T; from PIL import Image; mark = lambda im: np.asarray(T.paste_bug(Image.fromarray(im)))[..., :3]
    except ImportError: mark = lambda im: im
    def finish(im): im = im.copy(); h, w = im.shape[:2]; tall = h > 1.5 * w; small_print(im, a.note, 60 if tall else 30, h - (468 if tall else 30)); return mark(im)
    for shape in a.shapes.split(","):
        size = SHAPES[shape]; view = View3D(plan, size, look="real")
        for name in ("floor", "meet", "sight") if a.clip == "all" else [a.clip]:
            frames = globals()["clip_" + name](run, view, size)
            if a.still:
                every = list(frames); [cv2.imwrite(str(a.out / f"{name}_{shape}_{t:g}.jpg"), finish(every[min(len(every) - 1, int(t * OUT_FPS))])[:, :, ::-1]) for t in a.still]; continue
            to = a.out / f"{name}_{shape}.mp4"; p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % size, "-r", str(OUT_FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(to)], stdin=subprocess.PIPE); n = 0
            for im in frames: p.stdin.write(np.ascontiguousarray(finish(im)).tobytes()); n += 1
            p.stdin.close(); p.wait(); print(f"{to}: {n / OUT_FPS:.1f} s")
        view.release()


if __name__ == "__main__":
    main()
