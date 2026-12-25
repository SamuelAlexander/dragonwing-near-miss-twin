#!/usr/bin/env python3
"""The detector's boxes (npz from train/detect.py) as cam0..3.jsonl for feed.py --saved and explain.py.
    boxes_to_jsonl.py <dets folder> <scene> <cameras, as 0000,0001,...> <out folder> [first frame] [count]"""
import json, sys
from pathlib import Path
import numpy as np
dets, scene, cams, out, *span = sys.argv[1:]; out = Path(out); out.mkdir(parents=True, exist_ok=True); first, count = [int(v) for v in span] if span else (0, 10 ** 9)
for i, c in enumerate(cams.split(",")):
    d = np.load(Path(dets) / f"{scene}_Camera_{c}.npz" if c.isdigit() and len(c) == 4 else Path(dets) / f"{scene}_{c}.npz"); rows = {int(f): [] for f in d["frames"] if first <= f < first + count}
    for f, k, s, b in zip(d["frame"].tolist(), d["cls"].tolist(), d["conf"].tolist(), d["box"].tolist()):
        if f in rows and s >= .1: rows[f].append([("person", "forklift")[k], round(s, 3), *np.round(b, 1).tolist()])
    (out / f"cam{i}.jsonl").write_text("".join(json.dumps(dict(cam=i, frame=f - first, t=0, boxes=b)) + "\n" for f, b in sorted(rows.items())))
    print(f"camera {c}: {len(rows)} frames, {sum(map(len, rows.values()))} boxes")
