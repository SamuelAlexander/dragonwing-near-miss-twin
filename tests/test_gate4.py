"""Gate 4's scorer against boxes we make up."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from gate4 import between, iou, score  # noqa: E402

MARKS = json.loads((ROOT / "configs/gate4_marks.json").read_text())


def boxes(folder, shift=0.0, extra=None):
    """A detector that finds the marked truck and walkers, moved sideways by a share of their width."""
    for c in "0123":
        rows, body = [], MARKS["truck_body"][c]
        k = sorted(map(int, body))
        for f in range(k[0], k[-1] + 1, 2):
            b = between(body, f); rows.append((f, 1, *(b + [shift * (b[2] - b[0]), 0] * 2)))
        rows += [(int(f), 0, *p) for f, ps in MARKS["people"][c].items() for p in ps]
        rows += [(f, 1, *extra) for f in range(0, 200, 2)] if extra and c == "1" else []
        r = np.array(rows, float)
        np.savez(folder / f"Warehouse_026_Camera_000{c}.npz", frames=np.arange(900) * 2, frame=r[:, 0].astype(int), cls=r[:, 1].astype(int), conf=np.full(len(r), .9), box=r[:, 2:])
    return score(folder, MARKS)


def test_perfect_boxes_pass_and_shifted_ones_fail(tmp_path):
    r = boxes(tmp_path); assert r["passed"] and r["truck_share"] == 1 and r["walkers_share"] == 1
    r = boxes(tmp_path, shift=.6); assert not r["passed"] and r["truck_share"] < .5


def test_a_shelf_called_a_truck_fails_the_gate(tmp_path):
    r = boxes(tmp_path, extra=(0, 0, 300, 900))
    assert not r["checks"]["false_trucks"] and r["cameras"]["1"]["false_truck_frames"] == 100 and r["checks"]["truck_all_cameras"]


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10])[0] == 1 and iou([0, 0, 10, 10], [20, 20, 30, 30])[0] == 0
