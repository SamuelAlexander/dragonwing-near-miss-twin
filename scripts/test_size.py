#!/usr/bin/env python3
"""How hard is the final test? From the truth alone: distances, truck speeds, person-truck pairs.     test_size.py <data folder> <out.json>"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import score_alerts as S
from twin.geometry import load_cameras


def measure(item):
    scene, ids = item; folder = next(Path(sys.argv[1]).expanduser().glob(f"*/{scene}")); g = dict(np.load(folder / "gt.npz")); every = load_cameras(folder); short = [c.id[-2:] for c in every]
    cols = [short.index(i) for i in ids.split(",")] if ids else list(range(len(every))); cams = [every[c] for c in cols]; N = int(g["frame"].max()) + 1; T, kind, ev = S.events(g, cols, N, cams)
    m = np.array([str(c) == "Person" for c in g["classes"]])[g["cls"]]; far = np.stack([np.hypot(*(g["loc"][m][:, :2] - c.centre[:2]).T) for c in cams], 1); b = g["box"][m][:, cols].astype(float); boxed = np.nan_to_num(b[..., 3] - b[..., 1]) > 0
    v = np.concatenate([np.hypot(*T[o][2].T) for o in T if kind[o] == "Forklift"]); near = np.where(boxed, far, np.inf).min(1); near = near[np.isfinite(near)]
    return scene, dict(cameras=len(cams), minutes=round(N / 30 / 60, 2), near_misses=len(ev), closest_gap_m={round(float(e["enter"]), 1): round(float(e["gap"]), 2) for e in ev}, pairs=len({(e["person"], e["forklift"]) for e in ev}), most_by_one_pair=max([sum((e["person"], e["forklift"]) == q for e in ev) for q in {(e["person"], e["forklift"]) for e in ev}], default=0),
                       person_to_nearest_camera_that_sees_them_max_m=round(float(near.max()), 1), person_boxes_beyond_20_m_percent=round(100 * float((far[boxed] > 20).mean()), 1), truck_speed_99th_percentile_mps=round(float(np.nanpercentile(v, 99)), 2))


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: r = dict(ex.map(measure, [("Warehouse_017", "00,01,02"), ("Warehouse_018", "00,01,02"), ("Warehouse_019", "00,01,02"), ("Warehouse_020", None)]))
    Path(sys.argv[2]).write_text(json.dumps(r, indent=1) + "\n"); print(json.dumps(r, indent=1))
