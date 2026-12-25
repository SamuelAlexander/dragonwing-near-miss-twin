#!/usr/bin/env python3
"""Does a recording already hold the hero shot? Truth only, no detector.      find_hero.py <data folder> <scene> <rack map>
For each time a moving truck comes within 1.5 m of a person: over the 2 s that end at the usual moment of warning (4 to 2 s before the closest), which cameras hold only the truck, which only the person, which both?
Wanted: two and two, no line of sight for the driver, until 2 s before. Held = box of 60 px or more (1080p), 30 % or more of the body in it, within 30 m."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from mine_near_misses import track
from score_alerts import drivers
from twin.geometry import gap_to_box, load_cameras
from twin.predict import NEAR, PERSON_R
from twin.sight import Plan
FPS, PX, FAR = 30, 60, 30
scene = next(Path(sys.argv[1]).expanduser().glob(f"*/Warehouse_{int(sys.argv[2]):03d}")); plan = Plan.load(sys.argv[3]); g = dict(np.load(scene / "gt.npz")); cams = load_cameras(scene); N = int(g["frame"].max()) + 1
kind = {int(o): str(g["classes"][g["cls"][g["oid"] == o][0]]) for o in np.unique(g["oid"])}; T = {o: track(g, o, N) for o, k in kind.items() if k in ("Person", "Forklift")}
for p in drivers(T, kind): del T[p]


def held(o, frames):
    """(frames, cameras): True where that camera holds the object; and the box heights."""
    out, tall = np.zeros((len(frames), len(cams)), bool), np.zeros((len(frames), len(cams))); m = np.flatnonzero((g["oid"] == o) & np.isin(g["frame"], frames))
    for i in m:
        r = int(np.searchsorted(frames, g["frame"][i])); l, w, h = g["dim"][i]; p, a = g["loc"][i], g["rot"][i][2]; c, s = np.cos(a), np.sin(a)
        corner = np.array([[p[0] + c * dx - s * dy, p[1] + s * dx + c * dy, z] for dx in (-l / 2, l / 2) for dy in (-w / 2, w / 2) for z in (0, h)])
        for k, cam in enumerate(cams):
            b = g["box"][i, k].astype(float)
            if np.isnan(b[0]) or np.hypot(*(p[:2] - cam.centre[:2])) > FAR: continue
            uv, z = cam.project(corner); full = (np.ptp(uv[:, 0]) * np.ptp(uv[:, 1])) if (z > .3).all() else np.inf; b = np.clip(b, 0, [1920, 1080] * 2); tall[r, k] = b[3] - b[1]
            out[r, k] = tall[r, k] >= PX and (b[2] - b[0]) * (b[3] - b[1]) >= .3 * full
    return out, tall


n = blind_n = good = 0; ids = [c.id[-2:] for c in cams]
for f in (o for o in T if kind[o] == "Forklift"):
    for p in (o for o in T if kind[o] == "Person"):
        gap = gap_to_box(T[p][0], T[f][0], T[f][1], T[f][4][1], T[f][4][0]) - PERSON_R; hit = np.flatnonzero((gap < NEAR) & (np.hypot(*T[f][2].T) >= .5))
        for run in np.split(hit, np.flatnonzero(np.diff(hit) > 3 * FPS) + 1) if len(hit) else []:
            tc = run[np.argmin(gap[run])]
            if tc < 4 * FPS: continue
            n += 1; w = np.arange(tc - 4 * FPS, tc - 2 * FPS + 1, 3); see = plan.clear(T[f][0][w], T[p][0][w]); blind = 1 - see.mean(); blind_n += blind > .95
            (ht, at), (hp, ap) = held(f, w), held(p, w); truck, person, both = ht.mean(0), hp.mean(0), (ht & hp).any(0)
            A = [k for k in range(len(cams)) if truck[k] >= .8 and not both[k]]; B = [k for k in range(len(cams)) if person[k] >= .8 and not both[k]]; ok = len(A) >= 2 and len(B) >= 2 and blind > .95; good += ok
            if ok or (blind > .95 and A and B): print(f"{'FOUND ' if ok else 'partly'} {scene.name[-3:]} {tc / FPS:6.1f} s, gap {gap[tc]:5.2f} m, truck {np.hypot(*T[f][2][tc]):.1f} m/s: only the truck {[f'{ids[k]}:{at[:, k].mean():.0f}px' for k in A]}, only the person {[f'{ids[k]}:{ap[:, k].mean():.0f}px' for k in B]}, both {[ids[k] for k in np.flatnonzero(both)]}")
print(f"{scene.name}: {n} near misses, driver blind until 2 s before in {blind_n}, with two and two cameras {good}")
