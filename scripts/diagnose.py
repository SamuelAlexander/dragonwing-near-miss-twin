"""Where do false alarms come from? Same alarm, fed by perfect tracks, and ghost tracks by range.
    diagnose.py <scene folder> <cams>"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import score_alerts as S
from twin.tracker import Track, FloorTracker
from twin.predict import conflicts
from twin.sight import Plan
scene = Path(sys.argv[1]).expanduser(); g = dict(np.load(scene / "gt.npz")); cams = S.load_cameras(scene); ids = [c.id[-2:] for c in cams]
cols = [ids.index(c) for c in sys.argv[2].split(",")]; N = int(g["frame"].max()) + 1; fr = np.arange(0, N, 2)
T, kind, ev = S.events(g, cols, N, [cams[c] for c in cols]); plan = Plan.load(ROOT / "configs/building_a.json")
seen = {}
for o in T:
    m = g["oid"] == o; v = np.zeros(N, bool); b = g["box"][m][:, cols]; v[g["frame"][m]] = (np.nan_to_num(b[..., 3] - b[..., 1]) > 25).any(1); seen[o] = v
log, who = [], {}
for s, f in enumerate(fr):
    tr = []
    for o, (xy, yaw, vel, _, dim) in T.items():
        if not seen[o][f] or not np.isfinite(vel[f, 0]): continue
        a, b = yaw[max(0, f - 6)], yaw[min(N - 1, f + 0)]
        turn = ((b - a + np.pi) % (2 * np.pi) - np.pi) / .2 if np.isfinite(a) else 0
        v = vel[f]; tr.append(Track(o, kind[o].lower(), np.r_[xy[f], v], np.diag([.01, .01, .02, .02]), 0, 0, 9, yaw=float(np.arctan2(v[1], v[0])), turn=float(np.clip(turn, -1.5, 1.5)) if np.isfinite(turn) else 0))
        who[s, o] = o
    log.append((f / 30, [(t.id, t.kind, t.x, t.yaw, t.cams, 1) for t in tr], conflicts(tr, plan)))
print(scene.name, "perfect tracks")
for on in (.5, .7, .9, .97):
    r = S.score(log, who, ev, on, T); print(f"  on {on}: caught {r['caught']}/{r['events']} false {r['false']} lead {np.median(r['lead'] or [0]):.1f} s, strict {np.median(r['strict'] or [0]):.1f}")
half = fr[:len(fr) // 3]; det = S.simulated(g, cols, half, np.random.default_rng(0)); L, _ = S.run([cams[c] for c in cols], det, half, None); W, _ = S.label(L, T, kind)
rows = [(min(np.hypot(*(x[:2] - cams[c].centre[:2])) for c in (cc or range(4))), W[s, t] is None, k) for s, (_, tr, _) in enumerate(L) for t, k, x, _, cc, _ in tr for cc in [[cols[i] for i in cc]]]
r = np.array([q[0] for q in rows]); gh = np.array([q[1] for q in rows])
print("  ghost share by distance to its nearest camera:", {f"{a}-{b} m": f"{gh[(r >= a) & (r < b)].mean():.0%} of {((r >= a) & (r < b)).mean():.0%}" for a, b in ((0, 15), (15, 25), (25, 35), (35, 50), (50, 200)) if ((r >= a) & (r < b)).any()})
