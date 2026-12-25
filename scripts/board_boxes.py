#!/usr/bin/env python3
"""The board's boxes (scripts/board_dets.sh) in the shape of train/detect.py's files, so every scoring script takes them.     board_boxes.py <folder of jsonl> <out folder> [--every 2]
<scene>_<camera>.jsonl, as 021_0003, becomes Warehouse_021_Camera_0003.npz; any other name stays. Videos with B-frames start at a time above zero on the board (frame 2),
the same for every camera, so frames are counted from the first one. A video with a frame missing is refused."""
import argparse, json, re
from pathlib import Path
import numpy as np
K = {"person": 0, "forklift": 1}
ap = argparse.ArgumentParser(); ap.add_argument("src", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--every", type=int, default=2); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
for p in sorted(a.src.glob("*.jsonl")):
    rows = [json.loads(l) for l in open(p)]; first = min(r["frame"] for r in rows); at = sorted(r["frame"] - first for r in rows)
    assert at == list(range(len(at))), f"{p.name}: frames missing or twice"
    R = np.array([(r["frame"] - first, K[b[0]], *b[1:]) for r in rows if (r["frame"] - first) % a.every == 0 for b in r["boxes"]], float).reshape(-1, 7)
    name = re.sub(r"^(\d{3})_(\d{4})$", r"Warehouse_\1_Camera_\2", p.stem)
    np.savez_compressed(a.out / f"{name}.npz", frames=np.arange(0, len(at), a.every), frame=R[:, 0].astype(int), cls=R[:, 1].astype(int), conf=R[:, 2].astype(np.float32), box=R[:, 3:].astype(np.float32))
    print(f"{name}: {len(at)} frames, first one numbered {first}, {len(R)} boxes kept")
seal = a.src / "model.sha256"      # which model made the boxes, for scripts/final_test.py
if seal.exists(): (a.out / "model.sha256").write_text(seal.read_text())
