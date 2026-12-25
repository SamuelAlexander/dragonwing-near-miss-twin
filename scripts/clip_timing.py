#!/usr/bin/env python3
"""When does the app warn in a staged clip, started cold at its first frame?   clip_timing.py <truth pattern with {} for the view> <calibration.json, one camera a view or in the order of the set> <sets, as 0123,1234> [draws]
Boxes come from truth.json (no detector): those with fewer than 200 visible pixels dropped, 1.5 % jitter, and a share of them missed at random."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]
from live import Twin
from twin.geometry import gap_to_box, load_cameras
from twin.predict import PERSON_R, TRUCK_L, TRUCK_W
from twin.sight import Plan
VIS = 200; pattern, calib, sets = sys.argv[1:4]; draws = int(sys.argv[4]) if len(sys.argv) > 4 else 20
cams = load_cameras(Path(calib).expanduser()); plan = Plan.load(ROOT / "configs/warehouse_022.json"); J = {k: json.loads(Path(pattern.format(k)).expanduser().read_text()) for k in sorted(set(sets) - {","})}; F = {k: j["frames"] for k, j in J.items()}
fps = J[next(iter(J))]["fps"]; one = F[next(iter(F))]; truck, man = (np.array([f[k][:2] for f in one], float) for k in ("truck", "worker")); v = np.gradient(truck, axis=0)
gap = gap_to_box(man, truck, np.arctan2(v[:, 1], v[:, 0]), TRUCK_L, TRUCK_W) - PERSON_R; end = int(np.argmax(gap < gap.min() + .005)); see = np.flatnonzero(plan.clear(truck, man)); near = np.flatnonzero(gap < 1.5)
print(f"{len(one)} frames at {fps}; under 1.5 m from {near[0] / fps:.2f} s, closest {gap.min():.2f} m from {end / fps:.2f} s; the driver first sees the worker at {see[0] / fps:.2f} s")
shown = lambda f, name: bool((f.get("boxes") or {}).get(name)) and f["vis"].get(name, 0) >= VIS
for k, q in F.items():
    first = {n: next((i for i, f in enumerate(q) if shown(f, n)), None) for n in ("forklift", "worker", "driver")}; both = next((i for i, f in enumerate(q) if shown(f, "forklift") and shown(f, "worker")), None); t = lambda i: "never" if i is None else f"{i / fps:.2f} s"
    print(f"view {k}: truck from {t(first['forklift'])}, worker {t(first['worker'])}, driver {t(first['driver'])}, truck and worker together {t(both)}")
for s in sets.split(","):
    for miss in (0, .15, .3):
        at, says, blind, late, twice, who = [], [], 0, 0, 0, 0
        for seed in range(draws):
            rng = np.random.default_rng(seed); tw = Twin([cams[s.index(k) if len(cams) == len(s) else int(k)] for k in s], plan)
            for i in range(end + 1):
                step = []
                for k in s:
                    f = F[k][i]; out = []
                    for name in f.get("boxes") or {}:
                        if not shown(f, name): continue
                        b = np.array(f["boxes"][name], float) * [1920, 1080, 1920, 1080]
                        if rng.random() >= miss: out.append(("forklift" if name == "forklift" else "person", .9, *(b + rng.normal(0, .015, 4) * (b[3] - b[1]))))
                    step.append(out)
                before = len(tw.events); new = tw.step(i / fps, step)
                if new and not before:
                    e = new[0]; p = next(q for q in tw.tracks if q.id == e["person"]); at.append(e["t"]); says.append(e["seconds"]); blind += e["blind"]; who += np.hypot(*(p.xy - man[i])) < 2
            twice += len(tw.events) > 1
        print(f"views {s}, {miss:.0%} of boxes missed: alert in {len(at)}/{draws}, median {np.median(at):.2f} s ({min(at):.2f} to {max(at):.2f}), {end / fps - np.median(at):.2f} s before the closest; about the worker {who}, driver blind to them {blind}, a second alert {twice}" if at else f"views {s}, {miss:.0%}: no alert")
