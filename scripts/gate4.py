#!/usr/bin/env python3
"""Gate 4 as a number: the detector's boxes on the real warehouse clip against boxes we marked by hand (configs/gate4_marks.json).
    gate4.py [--dets runs/dets] [--out results/gate4_first.json] [--sheet runs/g4/check.jpg]
A truck box in a frame where the moving truck is only partly in view counts neither way."""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent


def iou(a, b):
    a, b = np.atleast_2d(a), np.asarray(b, float)
    w = np.clip(np.minimum(a[:, 2:], b[2:]) - np.maximum(a[:, :2], b[:2]), 0, None); i = w.prod(1)
    return i / ((a[:, 2:] - a[:, :2]).prod(1) + (b[2:] - b[:2]).prod() - i)


def between(marks, f):
    k = sorted(map(int, marks)); return np.array([np.interp(f, k, [marks[str(x)][j] for x in k]) for j in range(4)])


def score(dets, m):
    out, cams = {}, {}
    for c in "0123":
        d = dict(np.load(dets / f"{m['scene']}_Camera_000{c}.npz")); keep = d["conf"] >= m["confidence"]
        frame, cls, box = d["frame"][keep], d["cls"][keep], d["box"][keep]; body, full = m["truck_body"][c], m["truck_with_forks"][c]
        k = sorted(map(int, body)); inside = [f for f in d["frames"].tolist() if k[0] <= f <= k[-1]]; hit = 0
        for f in inside:
            b = box[(frame == f) & (cls == 1)]; hit += bool(len(b) and max(iou(b, between(body, f)).max(), iou(b, between(full, f)).max()) >= m["iou"])
        zones, (a, z), false = m["real_truck_zones"].get(c, []), m["moving_truck_partly_in_view"][c], set()
        for f, b in zip(frame[cls == 1].tolist(), box[cls == 1]):
            x, y = (b[:2] + b[2:]) / 2
            if any(q[0] <= x <= q[2] and q[1] <= y <= q[3] for q in zones): continue
            if k[0] <= f <= k[-1]:
                if iou(b, between(full, f)).max() >= .1: continue
            elif a <= f <= z: continue
            false.add(f)
        seen = [bool(len(b := box[(frame == int(f)) & (cls == 0)]) and iou(b, p).max() >= m["iou"]) for f, ps in m["people"][c].items() for p in ps]
        cams[c] = dict(truck_frames=len(inside), truck_hit=hit, truck_share=round(hit / len(inside), 3), false_truck_frames=len(false), frames=len(d["frames"]),
                       false_share=round(len(false) / len(d["frames"]), 3), walkers=len(seen), walkers_hit=sum(seen))
    p, total = m["pass_if"], lambda n: sum(v[n] for v in cams.values())
    out = dict(truck_share=round(total("truck_hit") / total("truck_frames"), 3), walkers_share=round(total("walkers_hit") / total("walkers"), 3), cameras=cams)
    out["checks"] = dict(truck_all_cameras=out["truck_share"] >= p["truck_all_cameras"], truck_each_camera=min(v["truck_share"] for v in cams.values()) >= p["truck_each_camera"],
                         walkers=out["walkers_share"] >= p["walkers"], false_trucks=max(v["false_share"] for v in cams.values()) <= p["false_truck_frames_each_camera"])
    out["passed"] = all(out["checks"].values()); return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dets", type=Path, default=ROOT / "runs/dets"); ap.add_argument("--marks", type=Path, default=ROOT / "configs/gate4_marks.json"); ap.add_argument("--out", type=Path)
    a = ap.parse_args(); r = score(a.dets, json.loads(a.marks.read_text()))
    for c, v in r["cameras"].items(): print(f"camera {c}: truck {v['truck_hit']}/{v['truck_frames']} = {v['truck_share']:.0%}, walkers {v['walkers_hit']}/{v['walkers']}, false truck in {v['false_truck_frames']}/{v['frames']} frames = {v['false_share']:.1%}")
    print(f"truck {r['truck_share']:.0%}, walkers {r['walkers_share']:.0%}, checks {r['checks']}: gate 4 {'PASSED' if r['passed'] else 'FAILED'}")
    if a.out: a.out.write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main()
