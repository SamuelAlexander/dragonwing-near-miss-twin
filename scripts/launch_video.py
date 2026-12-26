#!/usr/bin/env python3
"""The launch video in three shapes, joined from the saved runs. Needs the brand folder ($STUDIO/brand) and runs/ (not in git). Heavy: run through offload.
    launch_video.py 16x9|4x5|9x16 out.mp4 [--only corner,board]
    launch_video.py 16x9 out.png --stills [corner:3.4 ...]
Each scene is a function that gives (seconds, draw); draw(t) returns the picture under the line of text. LINES has the words, with the second they start.
Only the demo: it starts in the driver's seat and ends on the rack map, without a card, a score, a repo address or a credit line (those stand in the README and the post).
Boxes, paths, warnings and numbers are the app's own for that moment. Small print stands only in the board scene, to say whose detections those are. That the corner
is drawn in 3D with simulated detections, and that the camera views of the board scene are rendered, stands in the README and the post texts, not in the film. The board scene runs the app on the boxes the board saved. 9:16 keeps 220 px at the top, 440 at the foot, 60 left and 140 right free of words."""
import argparse, json, os, re, subprocess, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app"), str(ROOT / "scripts"), os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand")]
import tokens as T
import explain as X
from live import Twin
from replay import between
from small_print import size_for, small_print
from twin.geometry import load_cameras
from twin.render3d import View3D, driver_seat, lerp, orbit, project
from twin.screen import ALERT, BONE, COLOR, FILL, INK, plate
from twin.sight import Plan
from typo import font
FPS, CORNER = 30, "configs/warehouse_022.json"
# band: top and height of the line of text; type: its size; note: left and bottom of the small print; low: where the part free of an app's buttons ends
SHAPES = {"16x9": dict(size=(1920, 1080), band=(0, 104), type=54, note=(28, 1052), low=1080, lift=0.0),
          "4x5": dict(size=(1080, 1350), band=(0, 150), type=50, note=(24, 1326), low=1350, lift=0.0),
          "9x16": dict(size=(1080, 1920), band=(220, 150), type=50, note=(60, 1470), low=1480, lift=.24)}
LINES = {"driver": [(0, "You are driving this forklift"), (1.5, "Can you see the worker?"), (3.2, "Behind the rack. You meet in 2.5 s"), (5.2, "Four cameras saw you both")],
         "corner": [(0, "Two cameras see the forklift, two see the worker"), (2.1, "The floor turns red 2.5 s before they meet"), (4.3, "Only now can the driver see the worker"), (6.1, "They pass 0.5 m apart")],
         "board": [(0, "Now with my detector on the board"), (1.6, "Dragonwing IQ-9075: 4 videos at 30 fps, no cloud")],
         "sight": [(0, "A rack map tells it what the driver can't see"), (3.0, "Now the driver can see the worker")]}
ORDER = ["driver", "corner", "board", "sight"]

ap = argparse.ArgumentParser(); ap.add_argument("shape", choices=SHAPES); ap.add_argument("out"); ap.add_argument("--only"); ap.add_argument("--stills", nargs="*"); a = ap.parse_args()
S = SHAPES[a.shape]; W, H = S["size"]; TOP = sum(S["band"]); BW, BH = W, H - TOP; TALL = H > W; LOW = S["low"] - TOP
X.Canvas.title = lambda *_: None      # the line of text says it
views = {}


def look_left(camera, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees)); d = camera["target"] - camera["eye"]
    return dict(camera, target=camera["eye"] + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]]))


def climb(a, b, t):
    """From the seat to the view from above: up first, then sideways, so that the camera clears the racks instead of flying through one."""
    c = lerp(a, b, t); early, late = lerp(a, b, min(1.0, t * 1.45)), lerp(a, b, max(0.0, (t - .32) / .68))
    return dict(c, eye=np.array([*late["eye"][:2], early["eye"][2]]))


def view(plan, size):
    """Only the newest view is alive: an older one draws into the wrong graphics context, and its racks vanish without an error."""
    if (plan, size) not in views:
        for old in views.values(): old.release()
        views.clear(); views[plan, size] = View3D(json.loads((ROOT / plan).read_text()), size, look="real")
    return views[plan, size]


def raised(camera, size, low):
    """The camera aimed lower, so that what it looks at sits in the middle of the first `low` rows."""
    if low >= size[1]: return camera
    f = camera["target"] - camera["eye"]; f = np.array([f[0], f[1], 0]) / np.hypot(*f[:2]); near, far = 0.0, 20.0
    for _ in range(30):
        m = (near + far) / 2; c = dict(camera, eye=camera["eye"] - m * f, target=camera["target"] - m * f)
        if project(c, size, camera["target"][None])[0][0, 1] > low / 2: near = m
        else: far = m
    return c


def put(im, x, y, parts, size, fill=INK, frame=None, anchor="lt"):
    p = plate(tuple(parts), size, fill, frame)[..., :3]; h, w = p.shape[:2]
    x = int(x - {"l": 0, "c": w / 2, "r": w}[anchor[0]]); y = int(y - {"t": 0, "b": h}[anchor[1]])
    assert 0 <= x and x + w <= im.shape[1] and 0 <= y and y + h <= im.shape[0], f"outside: {parts}"
    im[y:y + h, x:x + w] = p


def note(im, text, left=0):
    """Small print, bottom left (of the part that starts at `left`)."""
    small_print(im, text, left + S["note"][0], S["note"][1] - TOP, size_for(W, H))


def card(im, x, y, seconds):
    words = ("Near miss ahead", f"{seconds:.1f} s") if seconds >= .1 else ("Near miss", "now")
    put(im, x, y, [(w, "Bold") for w in words], 50 if not TALL else 44, FILL, ALERT)


class Filmed:
    """A saved moment, run through the app once: the camera pictures beside (16:9) or above the floor. first: steps before it warm the app up and are not kept.
    hold: for our simulated detections, which are left out at random: this many seconds after its last box in a camera, a track the app still follows
    keeps that box, moved as the track moved. The warnings and the floor do not change. 0 draws only the boxes themselves."""

    def __init__(self, folder, scene, names, plan, fps, last, target, look, words, first=0, hold=0.0):
        folder = ROOT / folder; every = {c.id[-4:]: c for c in load_cameras(Path(scene))}; cams = [every[c] for c in names.split(",")]; n = len(cams)
        self.fps, self.steps, self.words, self.look, self.target = fps, [], words, look, target
        if TALL:
            per = 2 if n == 4 else 3; self.tw = BW // per; self.th = self.tw * 9 // 16; self.cut = 38 if a.shape == "9x16" and n == 4 else 0; self.th -= self.cut; self.at = [(i % per * self.tw, i // per * self.th) for i in range(n)]
            y = -(-n // per) * self.th; self.floor = (0, y, BW, BH - y)
        else: self.cut = 0; self.th = BH // n; self.tw = self.th * 16 // 9; self.at = [(0, i * self.th) for i in range(n)]; self.floor = (self.tw, 0, BW - self.tw, BH)
        rows = {}
        for c in range(n):
            for r in map(json.loads, (folder / f"cam{c}.jsonl").open()): rows.setdefault(r["frame"], [[] for _ in range(n)])[c] = [tuple(b) for b in r["boxes"]]
        twin = Twin(cams, Plan.load(ROOT / plan)); films = [cv2.VideoCapture(str(folder / f"cam{c}.mp4")) for c in range(n)]
        kept = {}

        def boxes(c, f):
            hot = {i for pair in twin.alarm.active() for i in pair}; out = twin.boxes(c)
            for q in twin.tracks if hold else ():
                ends = cams[c].project(np.array([[*q.xy, 0.0], [*q.xy, 1.7 if q.kind == "person" else 2.1]]))[0]
                if c in q.boxes: kept[c, q.id] = f, q.boxes[c], ends
                elif f - kept.get((c, q.id), (-9999,))[0] <= hold * fps:
                    _, b, was = kept[c, q.id]; k = (ends[0, 1] - ends[1, 1]) / (was[0, 1] - was[1, 1]); u, v = ends[0] - k * was[0]; out.append(((k * b[0] + u, k * b[1] + v, k * b[2] + u, k * b[3] + v), q.kind, q.id in hot))
            return out
        for f in range(last):
            twin.step(f / fps, rows.get(f, [[] for _ in cams])); drawn = [boxes(c, f) for c in range(n)]
            if f < first:
                for v in films: v.grab()
                self.steps.append(None); continue
            pics = [cv2.resize(v.read()[1], (self.tw, self.th + self.cut), interpolation=cv2.INTER_AREA)[:, :, ::-1] for v in films]
            self.steps.append((twin.state(), twin.next_alert(), drawn, pics))
        self.view = view(plan, self.floor[2:])

    def draw(self, second, turn=0.0):
        state, alert, boxes, pics = self.steps[min(len(self.steps) - 1, int(round(second * self.fps)))]
        im = np.full((BH, BW, 3), INK, np.uint8); x0, y0, w, h = self.floor; distance, azimuth, elevation = self.look; low = min(h, LOW - y0)
        im[y0:y0 + h, x0:x0 + w] = self.view.draw(state, raised(orbit(self.target, distance, azimuth + turn, elevation), (w, h), low))
        for c, ((x, y), p, bb) in enumerate(zip(self.at, pics, boxes)):
            q = p.copy()
            for b, kind, hot in sorted(bb, key=lambda b: b[2]):
                u = [int(v) for v in np.round(np.array(b) * self.tw / 1920)]; cv2.rectangle(q, (u[0], u[1]), (u[2], u[3]), ALERT if hot else COLOR[kind], 4 if hot else 2)
            q = q[self.cut // 2:self.cut // 2 + self.th]; q[:, :2] = INK; q[:2] = INK; im[y:y + self.th, x:x + self.tw] = q
            put(im, x, y, ((f"Camera {c + 1}", "SemiBold"),), 20)
        left = x0 + 28 if x0 else S["note"][0]
        if alert: card(im, left, y0 + 28, alert[0])
        if self.words: note(im, self.words, x0)
        return im


def driver():
    """app/replay.py's shot: the seat, a stop at the warning with the worker shown through the rack, then up."""
    rows = [json.loads(l) for l in (ROOT / "runs/check/staged_corner/live.jsonl").open()]; at, event = next((r["frame"], e) for r in rows for e in r["alerts"]); rate = rows[0]["fps"]
    v = view(CORNER, (BW, BH)); smooth, seats = {}, {}; go, hold, rise = 3.2, 2.0, 1.4; above = raised(orbit((*event["where"], .5), 23 if not TALL else 27, -35, 55), (BW, BH), LOW)

    def state(f): i = int(np.clip(f, 0, len(rows) - 2)); return between(rows[i]["state"], rows[i + 1]["state"], float(np.clip(f - i, 0, 1)))
    first = next(i for i, r in enumerate(rows) if any(o["id"] == event["forklift"] for o in r["state"]["objects"])); pace = min(.5, (at - first - 1) / (go * rate))      # there is a truck to sit in from the first picture
    def frame(t): return at + min(0.0, (t - go) * pace * rate) + max(0.0, t - go - hold - rise) * .5 * rate
    for k in range(9 * FPS):                                          # the smoothed heading, once from the start, as replay.py has it
        truck = next((o for o in state(frame(k / FPS))["objects"] if o["id"] == event["forklift"]), None)
        if not truck: continue
        for n, q in (("x", truck["xy"][0]), ("y", truck["xy"][1]), ("c", np.cos(truck["yaw"])), ("s", np.sin(truck["yaw"]))): smooth[n] = smooth.get(n, q) + (q - smooth.get(n, q)) * .12
        seats[k] = driver_seat(dict(truck, xy=[smooth["x"], smooth["y"]], yaw=float(np.arctan2(smooth["s"], smooth["c"]))), fov=62 if not TALL else 84)

    def draw(t):
        up = float(np.clip((t - go - hold) / rise, 0, 1)); shown = t >= go - 1e-6; s = state(frame(t)); seat = seats.get(round(t * FPS), seats[min(seats)])
        if up == 0:
            for o in s["objects"]:
                if not shown or o["id"] != event["person"]: o["path"] = []
                if shown and o["id"] == event["person"]: o["reveal"] = True
            if not shown: s["conflicts"] = []
        if TALL and shown: seat = look_left(seat, 20 * X.smooth((t - go) / .5))      # a tall picture is too narrow for the rack beside the driver
        im = v.draw(s, seat if up == 0 else above if up == 1 else climb(seat, above, up)).copy()
        if shown and up == 0: card(im, S["note"][0], 28, event["seconds"])
        return im
    return 7.4, draw


def corner():
    look = (18, -35, 55) if not TALL else (20, -35, 55)
    f = Filmed("runs/clips/staged_corner", ROOT / "runs/clips/staged_corner/scene", "0000,0001,0002,0003", CORNER, 24, 143, (-65.6, -81.3, .5), look, None, hold=.25)
    def when(t): return .375 + t * .595 if t < 2.1 else 1.625 + max(0.0, t - 3.3)        # slowed up to the warning at 1.62 s, held 1.2 s, then as filmed
    return 7.5, lambda t: f.draw(when(t), 5 * t / 7.5 - 2.5)


def board():
    """Scene 020 at 53.75 s through the app, with the boxes the board saved (runs/bd; made by scene_clip.sh board_020_54b 020 0001,0018,0000,0004 configs/building_a.json 50 14 ...).
    It starts clear; the warning at 54.6 s stays on. In the truth the worker is within 1.5 m of the truck from 56.8 s."""
    f = Filmed("runs/clips/board_020_54b", os.path.expanduser("~/Datasets/smartspaces-2026/val/Warehouse_020"), "0001,0018,0000,0004", "configs/building_a.json", 30, 240, (-94.8, -65, .5), {"16x9": (16, 110, 55), "4x5": (14, 110, 55), "9x16": (18, 110, 55)}[a.shape], "Detections from the board", first=105)
    return 3.7, lambda t: f.draw(3.75 + t)


def explained(name, run, plan, pace, **look):
    """pace: [(second here, second of the explainer), ...]"""
    here, there = zip(*pace); long = here[-1]
    size = (BW, BH); X.orbit = lambda *v: raised(orbit(*v), size, LOW); X.VIEW.update(look); at = [-1, None, None]

    def draw(t):
        """Frames come in order, so only the last one is kept: a whole explainer in memory took 1.3 GB."""
        k = round(float(np.interp(t, here, there)) * X.OUT_FPS)
        if at[2] is None or k < at[0]: at[:] = -1, None, getattr(X, "clip_" + name)(run, view(plan, size), size)
        while at[0] < k:
            f = next(at[2], None)
            if f is None: break
            at[0] += 1; at[1] = f
        f = at[1]
        im = np.full((BH, BW, 3), INK, np.uint8); im[:size[1]] = f
        return im
    return long, draw


def sight():
    o = ROOT / "runs/clips/staged_corner"; cams = {c.id[-4:]: c for c in load_cameras(o / "scene")}
    run = X.Run(o, str(o / "cam{}.mp4"), 24, [cams[f"000{i}"] for i in range(4)], ROOT / CORNER)
    return explained("sight", run, CORNER, [(0, .6), (3.0, 3.57), (5.2, 5.8)], azimuth=-35, elevation=52)      # the view opens at 3.57


def wrapped(text):
    text = re.sub(r"(\d) (?=\w)", "\\1\u00a0", text); f = font("SemiBold", S["type"]); room = W - {"16x9": 80, "4x5": 80, "9x16": 200}[a.shape]
    if f.getlength(text) <= room: return [text]
    words = text.split(" "); two = min(([" ".join(words[:i]), " ".join(words[i:])] for i in range(1, len(words))), key=lambda p: max(map(f.getlength, p)))
    assert TALL and max(map(f.getlength, two)) <= room, f"too long: {text}"; return two


def finished(name, draw, t, shade):
    body = draw(t)
    full = np.full((H, W, 3), INK, np.uint8); full[TOP:] = body; im = Image.fromarray(full); d = ImageDraw.Draw(im)
    two = wrapped([s for u, s in LINES[name] if u <= t + 1e-6][-1]); mid = S["band"][0] + S["band"][1] / 2; x = W / 2 if a.shape != "9x16" else (60 + W - 140) / 2
    for i, line in enumerate(two): d.text((x, mid + (i - (len(two) - 1) / 2) * S["type"] * 1.2), line, BONE, font("SemiBold", S["type"]), anchor="mm")
    T.paste_bug(im, colour=shade(im), lift=S["lift"]); return im


def main():
    names = a.only.split(",") if a.only else ORDER
    if a.stills is not None:
        made = {}
        for s in a.stills or names:
            n, _, t = s.partition(":"); made[n] = made.get(n) or globals()[n](); long, draw = made[n]; t = float(t or long * .6); out = Path(a.out).with_name(f"{Path(a.out).stem}_{n}_{t:g}.png")
            finished(n, draw, t, T.BugShade(lift=S["lift"])).save(out); print(out, flush=True)
        return
    at = 0.0; pipe = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                                       "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    for n in names:
        long, draw = globals()[n](); shade = T.BugShade(lift=S["lift"]); print(f"{at:6.2f} {n} {long} s", *(f"\n       {at + u:5.1f} {s}" for u, s in LINES[n]), flush=True)
        for k in range(round(long * FPS)): pipe.stdin.write(np.asarray(finished(n, draw, k / FPS, shade)).tobytes())
        at += long
    pipe.stdin.close(); pipe.wait(); print(f"{a.out}: {at:.1f} s")


if __name__ == "__main__": main()
