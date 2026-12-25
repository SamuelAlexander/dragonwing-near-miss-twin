"""Rank crossings by how late the driver could first see the person.
    rank_blind.py <plan.json> <scene folder>..."""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).parent))
from twin.sight import Plan
from mine_near_misses import track, FPS
plan = Plan.load(sys.argv[1]); out = []
for s in sys.argv[2:]:
    scene = Path(s).expanduser(); g = dict(np.load(scene / "gt.npz")); N = int(g["frame"].max()) + 1
    for i, r in enumerate(csv.DictReader(open(f"results/truth/{scene.name}.csv"))):
        if not (float(r["pet"]) < 3 and float(r["v_person"] or 0) > .3): continue
        f = int(r["frame"]); T = track(g, int(r["forklift"]), N); P = track(g, int(r["person"]), N)
        a = np.arange(max(0, f - 180), f + 1); see = plan.clear(T[0][a], P[0][a])
        blocked = np.flatnonzero(~see); first = (f - a[blocked[-1]]) / FPS if len(blocked) else 9
        w = np.arange(max(0, f - 150), min(N, f + 60))
        cams = T[3][w].mean(0) + P[3][w].mean(0); best = np.argsort(-cams)[:5]
        either = lambda q: q[3][w][:, best[:4]].any(1).mean()
        out.append((first, scene.name[-3:], i, f, r["gap"], r["pet"], r["v_truck"], r["v_person"], r["angle"], f"{either(T):.0%} {either(P):.0%}",
                    " ".join(f"{str(g['cams'][b])[-2:]}:{T[3][w][:, b].mean():.1f}/{P[3][w][:, b].mean():.1f}" for b in best)))
out.sort(key=lambda r: r[0])
print("seen_s_before scene idx frame gap pet v_truck v_person angle covered(truck person) cams truck/person")
for r in [r for r in out if r[0] < 4]: print(f"{r[0]:.1f}", *r[1:])
