"""What was really going on at each false alarm?   why_false.py <scene folder> <cams> [threshold]"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import score_alerts as S
from twin.geometry import gap_to_box
from twin.predict import Alarm, PERSON_R
from twin.sight import Plan
scene = Path(sys.argv[1]).expanduser(); on = float(sys.argv[3]) if len(sys.argv) > 3 else .7
g = dict(np.load(scene / "gt.npz")); cams = S.load_cameras(scene); ids = [c.id[-2:] for c in cams]; cols = [ids.index(c) for c in sys.argv[2].split(",")]
N = int(g["frame"].max()) + 1; fr = np.arange(0, N, 2); use = [cams[c] for c in cols]
T, kind, ev = S.events(g, cols, N, use); log, _ = S.run(use, S.simulated(g, cols, fr, np.random.default_rng(0)), fr, Plan.load(ROOT / "configs/building_a.json")); who, _ = S.label(log, T, kind)
born = {}; alarm = Alarm(on=on, off=on * .6); C = Counter(); ex = []
for s, (t, tr, found) in enumerate(log):
    X = {q[0]: q for q in tr}
    for q in tr: born.setdefault(q[0], t)
    for c in alarm.step(t, found):
        p, f = who.get((s, c.person)), who.get((s, c.forklift)); fi = int(round(t * 30))
        if any((e["person"], e["forklift"]) == (p, f) and -1 <= e["enter"] - t <= 6 for e in ev): C["true alarm"] += 1; continue
        if p is None or f is None: C["ghost track"] += 1; continue
        w = slice(fi, min(N, fi + 180)); gap = gap_to_box(T[p][0][w], T[f][0][w], T[f][1][w], T[f][4][1], T[f][4][0]) - PERSON_R; v = np.hypot(*T[f][2][w].T)
        near = np.nanmin(gap) if np.isfinite(gap).any() else 99
        now = np.hypot(*T[f][2][fi]) if np.isfinite(T[f][2][fi, 0]) else np.nan
        err = np.hypot(*(X[c.person][2][:2] - T[p][0][fi])) + np.hypot(*(X[c.forklift][2][:2] - T[f][0][fi]))
        verr = np.hypot(*(X[c.forklift][2][2:] - T[f][2][fi])), np.hypot(*(X[c.person][2][2:] - T[p][2][fi]))
        young = min(t - born[c.person], t - born[c.forklift])
        tag = "truck really standing still" if now < .2 else "came within 1.5 m, but slow truck or before view" if near < 1.5 else "close pass, 1.5 to 2.5 m" if near < 2.5 else "young track (under 1 s)" if young < 1 else "wrong speed" if max(verr) > .6 else "turned away"
        C[tag] += 1; ex.append((round(t, 1), tag, round(float(near), 1), round(float(err), 1), np.round(verr, 1).tolist()))
print(scene.name, "at", on, dict(C.most_common()))
