#!/usr/bin/env python3
"""The heat map over a whole recording: the app on the board's saved boxes, the floor from above, warnings adding up.     heat_clip.py <scene folder> <folder of <scene>_<camera>.jsonl> <scene number> <cameras> <rack map> <target> <orbit> <seconds of clip> <out.mp4>"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app"), os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand")]
from PIL import Image
import tokens as T
from live import Twin, totals
from small_print import SYNTHETIC, small_print
from twin.geometry import load_cameras
from twin.render3d import View3D, orbit
from twin.screen import INK, plate
from twin.sight import Plan
scene, boxes, num, ids, plan, target, orb, long, out = sys.argv[1:]; every = {c.id[-4:]: c for c in load_cameras(Path(scene).expanduser())}; ids = ids.split(","); rows = {}
for i, c in enumerate(ids):
    R = [json.loads(l) for l in open(Path(boxes) / f"{num}_{c}.jsonl")]; f0 = min(r["frame"] for r in R)
    for r in R:
        if (r["frame"] - f0) % 2 == 0: rows.setdefault(r["frame"] - f0, [[] for _ in ids])[i] = [tuple(b) for b in r["boxes"] if b[1] >= .1]
twin = Twin([every[c] for c in ids], Plan.load(plan)); frames = sorted(rows); n = round(float(long) * 30); keep = {frames[round(k)]: k for k in np.linspace(0, len(frames) - 1, n)}
W, H = 1440, 1080; view = View3D(json.loads(Path(plan).read_text()), (W, H), look="real"); cam = orbit(tuple(map(float, target.split(","))), *map(float, orb.split(","))); shade = T.BugShade(); seen = 0; last = None
p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
def put(im, x, y, parts, size): q = plate(tuple(parts), size); im[y:y + q.shape[0], x:x + q.shape[1]] = q[..., :3]; return q.shape[1]
for f in frames:
    twin.step(f / 30, rows[f])
    if f not in keep: continue
    if twin.heat.count != seen: view.set_heat(twin.heat.level(), twin.heat.rect); seen = twin.heat.count
    s = twin.state(); s["conflicts"] = []; [o.update(path=[], sigma=[], level="calm") for o in s["objects"]]
    im = view.draw(dict(s, heat=1.0), cam).copy(); clock = f"{f // 1800}:{f // 30 % 60:02d}"; put(im, 40, 40, (("Where the warnings came from", "SemiBold"),), 40); x = 40
    for t in ((("Time", "SemiBold"), (clock, "Bold")), *totals(twin.status())): x += put(im, x, H - 100, t, 32) + 12
    small_print(im, SYNTHETIC, 40, H - 18)
    im = Image.fromarray(im); T.paste_bug(im, colour=shade(im)); last = np.asarray(im).tobytes(); p.stdin.write(last)
for _ in range(30): p.stdin.write(last)
p.stdin.close(); p.wait(); print(seen, "warnings,", twin.status())
