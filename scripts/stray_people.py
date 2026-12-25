#!/usr/bin/env python3
"""Two person boxes that are wrong, camera 0 of the real clip 026, on the board's boxes.     stray_people.py <scene folder> <boxes folder> <out.json>
Two spots were found by eye: a shelf wrapped in plastic at the top edge, where nobody is, and the forklift standing beside it with its driver aboard, where the box is around the whole truck. For each: in how many of the 900 frames (every 2nd of 60 s) a person box of 0.35 or more is centered within
50 px of it, how far away the app places it, and in how many frames the app (all four cameras, its frozen settings) shows a person within 2 m of there."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from twin import floorpoint as fp
from twin.boxes import KINDS, REACH
from twin.geometry import load_cameras
from twin.tracker import FloorTracker
scene, dets, out = map(Path, sys.argv[1:]); cams = load_cameras(scene.expanduser()); D = [np.load(dets / f"Warehouse_026_Camera_000{c}.npz") for c in range(4)]; d = D[0]
SPOTS = {"shelf wrapped in plastic": (1120, 40), "standing forklift with its driver aboard": (1056, 94)}; m = (d["cls"] == 0) & (d["conf"] >= .35); frames = d["frames"].tolist(); r = {}
steps = {f: [[] for _ in range(4)] for f in frames}
for c, q in enumerate(D):
    for f, k, s, b in zip(q["frame"].tolist(), q["cls"].tolist(), q["conf"].tolist(), q["box"].tolist()):
        if s >= .1: steps[f][c].append((("person", "forklift")[k], s, *b))
tracker = FloorTracker(cams); shown = [np.array([t.xy for t in tracker.step(f / 30, steps[f]) if t.kind == "person"]).reshape(-1, 2) for f in frames]
for name, (x, y) in SPOTS.items():
    b = d["box"]; near = m & (np.abs((b[:, 0] + b[:, 2]) / 2 - x) < 50) & (np.abs((b[:, 1] + b[:, 3]) / 2 - y) < 50); xy = np.asarray(fp.locate(cams[0], b[near], KINDS["person"]).xy); at = np.median(xy, 0)
    r[name] = dict(frames=len(frames), person_boxed_in=len(set(d["frame"][near].tolist())), median_box=np.median(b[near], 0).round().tolist(), distance_from_camera_m=round(float(np.hypot(*(at - cams[0].centre[:2]))), 1), app_range_m=REACH, app_shows_a_person_there_in=sum(bool(len(p) and np.hypot(*(p - at).T).min() < 2) for p in shown))
out.write_text(json.dumps(dict(clip="Warehouse_026, camera 0, every 2nd frame", spots=r), indent=1) + "\n"); print(json.dumps(r, indent=1))
