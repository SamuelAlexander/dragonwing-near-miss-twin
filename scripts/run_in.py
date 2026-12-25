#!/usr/bin/env python3
"""How much video does the app need before it can warn?  run_in.py <boxes folder, cam0..3.jsonl> <fps> [seconds of the closest moment]
Starts the same clip later and later, as if nothing had been filmed before, and times the first alert. Simulated or real boxes, whatever the folder holds."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]
from live import Twin
from twin.geometry import demo_cameras
from twin.sight import Plan
folder, fps = Path(sys.argv[1]), float(sys.argv[2]); closest = float(sys.argv[3]) if len(sys.argv) > 3 else None; rows = {}
for f in sorted(folder.glob("cam*.jsonl")):
    for r in map(json.loads, f.open()): rows.setdefault(r["frame"], [[], [], [], []])[r["cam"]] = [tuple(b) for b in r["boxes"]]
cams, plan = demo_cameras(), Plan.load(ROOT / "configs/warehouse_022.json"); waits = []
for start in np.arange(0, 6.01, .25):
    twin, first = Twin(cams, plan), None
    for f in sorted(k for k in rows if k >= start * fps):
        new = twin.step((f / fps) - start, rows[f])
        if new: first = new[0]; break
    if first is None: print(f"start {start:.2f} s: no alert"); continue
    at = start + first["t"]; print(f"start {start:.2f} s: alert {first['t']:.2f} s later, at {at:.2f} s, says {first['seconds']} s to go, blind {first['blind']}" + (f", {closest - at:.2f} s before the closest moment" if closest else ""))
