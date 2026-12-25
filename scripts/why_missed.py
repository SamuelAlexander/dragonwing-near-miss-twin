"""Why was each near miss not called in time?   why_missed.py "<settings as in dev_check --try>" [scenes 0,2,4,6 | a scene folder, runs/dets and a sets file]
For every true event, one second before the 1.5 m line is crossed: is there a track on each of the two, how wrong is
it, and what was the highest risk up to then. Reads the boxes kept by dev_check.py."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import dev_check as D
from twin import predict, tracker
from twin.sight import Plan


def one(job):
    n, scene, ids, real, change = job; D.apply(change)
    use, frames, dets, T, kind, ev = D.load(scene, ids, real); plan = Plan.load(D.ROOT / "configs/building_a.json")
    ready = D.prepare_all(use, [dets[int(f)] for f in frames], .35); tr = tracker.FloorTracker(use, plan=plan)
    watch = {}
    for e in ev:
        for s in range(max(0, int((e["enter"] - 3) * 15)), int((e["enter"] + .1) * 15)): watch.setdefault(s, []).append(e)
    for e in ev: e.update(top=0.0, info=None)
    for s, (f, r) in enumerate(zip(frames, ready)):
        ts = tr.step(f / 30, dets[int(f)], r)
        if s not in watch: continue
        by = {(c.person, c.forklift): c.risk for c in predict.conflicts(ts, plan)}
        for e in watch[s]:
            got = {}
            for k in ("person", "forklift"):
                o = e[k]; near = [(float(np.hypot(*(t.x[:2] - T[o][0][f]))), t) for t in ts if t.kind == k]
                got[k] = min(near, key=lambda q: q[0], default=(99, None))
            if all(v[0] < 2 for v in got.values()): e["top"] = max(e["top"], by.get((got["person"][1].id, got["forklift"][1].id), 0))
            if s == int((e["enter"] - 1) * 15):
                e["info"] = {k: (round(d, 1), None if t is None or d > 4 else (round(float(np.hypot(*(t.x[2:] - T[e[k]][2][f]))), 1), round(t.age, 1), round(t.coast, 1),
                             round(float(np.sqrt((t.P[0, 0] + t.P[1, 1]) / 2)), 2), round(float(np.sqrt((t.P[2, 2] + t.P[3, 3]) / 2)), 2))) for k, (d, t) in got.items()}
    D.apply(()); return n, ev


def main():
    change = [c for c in (sys.argv[1] if len(sys.argv) > 1 else "").split(";") if c.strip()]; C = Counter(); rows = []
    if len(sys.argv) > 4: todo = [(k, Path(sys.argv[2]).expanduser(), ids, sys.argv[3], change) for k, ids in enumerate(Path(sys.argv[4]).read_text().split())]
    else: todo = [(int(s), Path(f"Warehouse_{int(s):03d}"), (D.ROOT / f"results/dev/cams_{int(s):03d}.txt").read_text().strip(), None, change) for s in (sys.argv[2] if len(sys.argv) > 2 else "0,2,4,6").split(",")]
    with ProcessPoolExecutor(4) as ex:
        for n, ev in ex.map(one, todo):
            for e in ev:
                p, f = e["info"]["person"], e["info"]["forklift"]; low = e["top"] < .7
                tag = "called" if not low else "no track within 2 m: " + "+".join(k for k, q in (("person", p), ("forklift", f)) if q[0] > 2) if max(p[0], f[0]) > 2 else \
                    "young or coasting" if min(p[1][1] / .5, f[1][1] / .7) < 1 or max(p[1][2], f[1][2]) > .5 else "track off by 0.7 to 2 m" if max(p[0], f[0]) > .7 else "velocity off by over 0.5 m/s" if max(p[1][0], f[1][0]) > .5 else "unsure or short warning"
                C[tag] += 1
                if low: rows.append((n, round(e["enter"], 1), tag, "top risk", round(e["top"], 2), "| off, (v off, age, coast, sd pos, sd vel)", p, f))
    for r in rows: print(*r)
    print(dict(C.most_common()))


if __name__ == "__main__":
    main()
