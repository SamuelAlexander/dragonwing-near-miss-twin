#!/usr/bin/env python3
"""Simulated boxes for our own staged blind corner (no detector): the layout's true boxes, shaken by 1.5 % and with 15 % of them missing, as in clip_timing.py.
    staged_boxes.py <truth pattern with {} for the view> <video pattern with {}> <views in camera order, as 1423> <calibration.json> <out folder> [seed 0]
Writes cam0..3.jsonl and .mp4 and scene/calibration.json: what live_check.sh, clip.py and explain.py read."""
import json, shutil, sys
from pathlib import Path
import numpy as np
# visible pixels below which there is no box. A truck needs more: a perfect box round a fork tip puts a second truck on the floor. At a stricter 6700 the warning comes at the same 1.62 s (results/staged_corner/threshold.txt).
FEWEST = {"forklift": 2000}
truth, video, views, calib, out = sys.argv[1:6]; rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 0); out = Path(out); (out / "scene").mkdir(parents=True, exist_ok=True); shutil.copy(calib, out / "scene/calibration.json"); kept = seen = 0
for c, v in enumerate(views):
    rows = []; shutil.copy(Path(video.format(v)).expanduser(), out / f"cam{c}.mp4")
    for i, f in enumerate(json.loads(Path(truth.format(v)).expanduser().read_text())["frames"]):
        boxes = []
        for name, b in (f.get("boxes") or {}).items():
            if not b or f["vis"].get(name, 0) < FEWEST.get(name, 200): continue
            seen += 1; b = np.array(b, float) * [1920, 1080, 1920, 1080]
            if rng.random() >= .15: kept += 1; boxes.append(["forklift" if name == "forklift" else "person", .9, *np.round(b + rng.normal(0, .015, 4) * (b[3] - b[1]), 1).tolist()])
        rows.append(json.dumps(dict(cam=c, frame=i, t=0, boxes=boxes)))
    (out / f"cam{c}.jsonl").write_text("\n".join(rows) + "\n")
print(f"{out}: {kept} of {seen} boxes kept")
