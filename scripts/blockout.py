#!/usr/bin/env python3
"""Run a staged clip's own truth through the live app's logic, before anyone renders or pays for it.
    blockout.py <folder with nm_s1_cam0..3/take12/truth.json> [--save folder]     --save writes cam0..3.jsonl for feed.py --saved
Prints the closest moment, the alert on perfect tracks, and the alert from the clip's boxes (seen parts, 2 % jitter) through the tracker."""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]
from live import Twin
from twin.geometry import demo_cameras, gap_to_box
from twin.predict import PERSON_R, TRUCK_L, TRUCK_W, Alarm, conflicts
from twin.sight import Plan
from twin.tracker import Track


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder", type=Path); ap.add_argument("--take", default="take12"); ap.add_argument("--save", type=Path); ap.add_argument("--fps", type=float, default=24); a = ap.parse_args()
    J = [json.loads((a.folder.expanduser() / f"nm_s1_cam{c}/{a.take}/truth.json").read_text()) for c in range(4)]; F = [j["frames"] for j in J]; n = len(F[0]); t = np.arange(n) / a.fps
    truck, man = (np.array([f[k][:2] for f in F[0]], float) for k in ("truck", "worker")); plan = Plan.load(ROOT / "configs/warehouse_022.json")
    assert all(np.allclose([f[k][:2] for f in q], P) for q in F for k, P in (("truck", truck), ("worker", man))), "the four files disagree"
    vt, vw = np.gradient(truck, 1 / a.fps, axis=0), np.gradient(man, 1 / a.fps, axis=0); head = np.arctan2(vt[:, 1], vt[:, 0])
    for name, l in (("our truck, 1.90 m", TRUCK_L), ("modelled truck, 2.49 m", 2.49), ("with forks, 3.49 m", 3.49)):
        off = np.c_[np.cos(head), np.sin(head)] * ((l - 2.49) / 2 if l > 3 else 0); g = gap_to_box(man, truck + off, head, l, TRUCK_W) - PERSON_R; i = int(g.argmin()); near = np.flatnonzero(g < 1.5); hit = np.flatnonzero(g < g.min() + .005)
        print(f"{name}: closest {g[i]:.2f} m, {t[hit[0]]:.2f} to {t[hit[-1]]:.2f} s; under 1.5 m from {t[near[0]]:.2f} s")
    see = np.flatnonzero(plan.clear(truck, man)); print(f"driver first sees the worker at {t[see[0]]:.2f} s")
    alarm = Alarm(on=.7, off=.42)
    for i in range(n):
        tr = [Track(k, kind, np.r_[P[i], v[i]], np.diag([.01, .01, .02, .02]), 0, 0, 9, yaw=float(np.arctan2(v[i, 1], v[i, 0]))) for k, kind, P, v in ((1, "forklift", truck, vt), (2, "person", man, vw))]
        for c in alarm.step(t[i], conflicts(tr, plan)): print(f"perfect tracks: alert at {t[i]:.2f} s, closest expected in {c.when:.1f} s at {c.gap:.2f} m, blind {c.blind}")
    twin, rng, rows, seen = Twin(demo_cameras(), plan), np.random.default_rng(0), [[] for _ in F], {}
    for i in range(n):
        step = []
        for c, q in enumerate(F):
            out = []
            for name, b in (q[i].get("boxes") or {}).items():
                if not b: continue
                b = np.array(b, float) * [1920, 1080] * 1 if len(b) == 2 else np.array(b, float) * [1920, 1080, 1920, 1080]
                if b[3] - b[1] < 20: continue
                seen.setdefault((c, name), []).append(t[i]); out.append(["forklift" if name == "forklift" else "person", .9, *np.round(b + rng.normal(0, .015, 4) * (b[3] - b[1]), 1).tolist()])
            step.append([tuple(r) for r in out]); rows[c].append(dict(cam=c, frame=i, t=0, boxes=out))
        for e in twin.step(t[i], step): print("through the tracker: ALERT", json.dumps(e))
        if i % 24 == 0:
            err = {q.kind: round(float(np.hypot(*(q.xy - (truck if q.kind == "forklift" else man)[i]))), 2) for q in twin.tracks}; print(f"  {t[i]:.0f} s: off by {err}, {len(twin.tracks)} tracks")
    for (c, name), v in sorted(seen.items()): print(f"  camera {c} has the {name} from {v[0]:.1f} to {v[-1]:.1f} s ({len(v)} of {n} frames)")
    print(f"{len(twin.events)} alert(s)")
    if a.save:
        a.save.mkdir(parents=True, exist_ok=True)
        for c, r in enumerate(rows): (a.save / f"cam{c}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))


if __name__ == "__main__":
    main()
