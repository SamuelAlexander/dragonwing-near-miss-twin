#!/usr/bin/env python3
"""The tuning recording is scored with four sets of four cameras: how many different near misses is that?     distinct_events.py > results/dev/distinct_021.log      truth only, no detector"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import score_alerts as S
from twin.geometry import load_cameras
f = next((Path.home() / "Datasets/smartspaces-2026").glob("*/Warehouse_021")); g = dict(np.load(f / "gt.npz")); cs = load_cameras(f); ids = [c.id[-2:] for c in cs]; N = int(g["frame"].max()) + 1; every, different = [], []
for s in ("01,05,12,16", "00,02,09,18", "03,04,10,11", "13,15,17,19"):
    cols = [ids.index(i) for i in s.split(",")]; ev = S.events(g, cols, N, [cs[c] for c in cols])[2]; print(f"cameras {s}: {len(ev)} near misses"); every += [(e["person"], e["forklift"], round(float(e["close"]), 1)) for e in ev]
for p, q, t in sorted(every):
    if not any((p, q) == d[:2] and abs(t - d[2]) < 2 for d in different): different.append((p, q, t))
print(f"{len(every)} counted, {len(different)} different near misses, {N / 30 / 60:.0f} minutes of recording")
