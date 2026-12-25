#!/usr/bin/env python3
"""A README or social clip of a filmed moment (scripts/scene_clip.sh): the camera pictures above, the app's floor below, few words.
    clip.py <runs/clips/name> <scene> <cameras> <rack map> <out prefix> --from 2 --to 9 --target x,y,z --orbit distance,azimuth,elevation [--say "0:A person and a forklift" ...] [--shapes 4x3,4x5,9x16] [--show 0,1] [--stop 6.4:1.0] [--still 5] [--fps 24] [--note "Staged scene, simulated detections"]
The app's own code runs over the board's saved boxes from the first frame, so every box, path and warning is its own. --say S:text puts a line at S seconds of the clip; --stop holds a moment (second of the clip : how long).
9:16 keeps 220 px at the top and 440 px at the foot free. The corner mark comes from the brand folder ($STUDIO/brand)."""
import argparse, json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app"), os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand")]
from PIL import Image
import tokens as T
from live import Twin
from small_print import SYNTHETIC, small_print
from twin.geometry import load_cameras
from twin.render3d import View3D, orbit
from twin.screen import ALERT, COLOR, FILL, INK, plate
from twin.sight import Plan
SHAPES = {"4x3": (1440, 1080), "4x5": (1080, 1350), "9x16": (1080, 1920)}
ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ("folder", "scene", "cams", "plan", "out")]; ap.add_argument("--from", dest="a", type=float, default=0); ap.add_argument("--to", type=float, required=True); ap.add_argument("--target", required=True)
ap.add_argument("--orbit", required=True); ap.add_argument("--say", action="append", default=[]); ap.add_argument("--shapes", default="4x3"); ap.add_argument("--show"); ap.add_argument("--stop"); ap.add_argument("--still", type=float); ap.add_argument("--fps", type=int, default=30); ap.add_argument("--note", default=SYNTHETIC); a = ap.parse_args(); FPS = a.fps
folder = Path(a.folder); every = {c.id[-4:]: c for c in load_cameras(Path(a.scene).expanduser())}; cams = [every[c] for c in a.cams.split(",")]; n = len(cams); show = [int(v) for v in a.show.split(",")] if a.show else list(range(n)); raw = json.loads(Path(a.plan).read_text()); rows = {}
for c in range(n):
    for r in map(json.loads, (folder / f"cam{c}.jsonl").open()): rows.setdefault(r["frame"], [[] for _ in range(n)])[c] = [tuple(b) for b in r["boxes"]]
wide = max(SHAPES[s][0] // (len(show) if s == "4x3" else min(len(show), 2)) for s in a.shapes.split(",")); small = lambda p: cv2.resize(p, (wide, round(wide * 9 / 16)), interpolation=cv2.INTER_AREA)      # full pictures of four cameras took 3.9 GB
twin = Twin(cams, Plan.load(a.plan)); films = [cv2.VideoCapture(str(folder / f"cam{c}.mp4")) for c in show]; steps = []; hidden = False; first, last = round(a.a * FPS), round(a.to * FPS)
for f in range(last):
    new = twin.step(f / FPS, rows.get(f, [[] for _ in range(n)])); pics = [v.read()[1] for v in films]
    if new: print(f"clip second {f / FPS - a.a:.2f}: warning, {new[0]['seconds']} s ahead")
    now = twin.next_alert()
    if now and hidden and not now[1]: print(f"clip second {f / FPS - a.a:.2f}: the rack no longer hides the person from the driver")
    hidden = bool(now and now[1])
    if f >= first: steps.append((twin.state(), twin.next_alert(), [twin.boxes(c) for c in show], [small(p) for p in pics]))
order = list(range(len(steps)))
if a.stop: at, long = map(float, a.stop.split(":")); i = round(at * FPS); order[i:i] = [i] * round(long * FPS)
says = sorted((float(s.split(":", 1)[0]), s.split(":", 1)[1]) for s in a.say)


def put(im, x, y, parts, size, fill=INK, frame=None, centre=False):
    p = plate(tuple(parts), size, fill, frame); h, w = p.shape[:2]; x = int(x - w / 2 if centre else x); assert x >= 0 and x + w <= im.shape[1], f"too wide: {parts}"; im[int(y):int(y) + h, x:x + w] = p[..., :3]; return h


for shape in a.shapes.split(","):
    W, H = SHAPES[shape]; m = len(show); per = m if shape == "4x3" else min(m, 2); lines = -(-m // per); cw = W // per; ch = min(round(cw * 9 / 16), 400); top = 220 if shape == "9x16" else 0; foot = 440 if shape == "9x16" else 0; band = 84 if says else 0
    fy = top + band + lines * ch; view = View3D(raw, (W, H - fy), look="real"); camera = orbit(tuple(map(float, a.target.split(","))), *map(float, a.orbit.split(","))); shade = T.BugShade(lift=.24 if foot else 0.0); out = f"{a.out}_{shape}"
    pipe = None if a.still is not None else subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out + ".mp4"], stdin=subprocess.PIPE)
    for k, i in enumerate(order):
        if a.still is not None and k != round(a.still * FPS): continue
        state, alert, boxes, pics = steps[i]; im = np.full((H, W, 3), INK, np.uint8); im[fy:] = view.draw(state, camera)
        for j, (p, bb) in enumerate(zip(pics, boxes)):
            x, y = j % per * cw, top + band + j // per * ch; q = cv2.resize(p, (cw, round(cw * 9 / 16)), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy(); cut = (q.shape[0] - ch) // 2
            for b, kind, hot in sorted(bb, key=lambda b: b[2]): x0, y0, x1, y1 = np.round(np.array(b) * cw / 1920).astype(int); cv2.rectangle(q, (x0, y0), (x1, y1), ALERT if hot else COLOR[kind], 5 if hot else 3)
            im[y:y + ch, x:x + cw] = q[cut:cut + ch]; im[y:y + ch, x:x + 2] = INK; put(im, x, y, ((f"Camera {show[j] + 1}", "SemiBold"),), 20)
        if alert: s = alert[0]; put(im, 28, fy + 28, (("Near miss ahead" if s >= .1 else "Near miss", "Bold"), (f"{s:.1f} s" if s >= .1 else "now", "Bold")), 46, FILL, ALERT)
        text = [t for s, t in says if s <= k / FPS + 1e-6]
        for i, t in enumerate(reversed(a.note.replace(", ", ",\n").split("\n") if foot else [a.note])): small_print(im, t, 60 if foot else 28, H - foot - 28 - 22 * i)      # two short lines in 9:16
        if text: put(im, W / 2, top + 8, ((text[-1], "SemiBold"),), 40, centre=True)
        pil = Image.fromarray(im); T.paste_bug(pil, colour=shade(pil), lift=.24 if foot else 0.0)
        if pipe: pipe.stdin.write(np.asarray(pil).tobytes())
        else: pil.save(out + ".jpg", quality=90)
    if pipe: pipe.stdin.close(); pipe.wait()
    view.release(); print(out, round(len(order) / FPS, 2), "s")
