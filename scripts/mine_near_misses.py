#!/usr/bin/env python3
"""Find forklift and person conflicts in the ground truth of SmartSpaces scenes.

    mine_near_misses.py <scene folder>... [--csv results/truth/encounters.csv]

An encounter is one person and one forklift coming within 3 m of each other
(footprint edge to person edge) while the forklift moves. For each we record:
  gap     smallest distance between the forklift's footprint and the person (0.25 m radius)
  pet     post-encroachment time: how long after one left a spot the other reached it
          (within 0.5 m of the footprint), looking 5 s each way
  angle   between the two headings at the closest moment
  cams    cameras that see the forklift, and the person, at the closest moment
Jumps in the truth (an object respawning elsewhere) split a track.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twin.geometry import gap_to_box  # noqa: E402

FPS = 30
PERSON_R = 0.25
JUMP = 0.5          # metres in one frame: faster than 15 m/s is a respawn


def track(g, oid, frames):
    """Position, forward heading and visibility on a dense frame axis, NaN where absent."""
    m = g["oid"] == oid
    f = g["frame"][m]
    xy = np.full((frames, 2), np.nan)
    yaw = np.full(frames, np.nan)
    seen = np.zeros((frames, g["box"].shape[1]), bool)
    xy[f] = g["loc"][m][:, :2]
    yaw[f] = g["rot"][m][:, 2] + np.pi / 2       # the truth's local +y is forward
    seen[f] = ~np.isnan(g["box"][m][:, :, 0])
    step = np.hypot(*np.diff(xy, axis=0).T)
    segment = np.r_[0, np.cumsum(~(step < JUMP))]
    vel = np.full((frames, 2), np.nan)
    k = FPS // 3
    vel[k:-k] = (xy[2 * k:] - xy[:-2 * k]) * FPS / (2 * k)
    broken = np.ones(frames, bool)
    broken[k:-k] = segment[2 * k:] != segment[:-2 * k]
    vel[broken] = np.nan
    return xy, yaw, vel, seen, g["dim"][m][0]


def encounters(scene):
    g = dict(np.load(scene / "gt.npz"))
    frames = int(g["frame"].max()) + 1
    kind = {o: str(g["classes"][g["cls"][g["oid"] == o][0]]) for o in np.unique(g["oid"])}
    trucks = [o for o in kind if kind[o] == "Forklift"]
    people = {o: track(g, o, frames) for o in kind if kind[o] == "Person"}
    tracks = {t: track(g, t, frames) for t in trucks}
    rows = []
    for t in trucks:
        txy, tyaw, tv, tseen, tdim = tracks[t]
        speed = np.hypot(*tv.T)
        for p, (pxy, _, pv, pseen, _) in people.items():
            gap = gap_to_box(pxy, txy, tyaw, tdim[1], tdim[0]) - PERSON_R
            near = (gap < 3.0) & (speed > 0.3)
            idx = np.flatnonzero(near)
            if not len(idx):
                continue
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 2 * FPS) + 1):
                f = run[np.argmin(gap[run])]
                lo, hi = max(0, f - 5 * FPS), min(frames, f + 5 * FPS)
                a = np.arange(lo, hi, 3)
                cross = gap_to_box(pxy[a][:, None], txy[a][None], tyaw[a][None], tdim[1], tdim[0]) < 0.5
                dt = np.abs(a[:, None] - a[None])
                pet = dt[cross].min() / FPS if cross.any() else np.nan
                ps = np.hypot(*pv[f]) if np.isfinite(pv[f, 0]) else np.nan
                angle = np.nan
                if ps > 0.3:
                    c = tv[f] @ pv[f] / (speed[f] * ps)
                    angle = np.degrees(np.arccos(np.clip(c, -1, 1)))
                rows.append(dict(
                    scene=scene.name, forklift=int(t), person=int(p), frame=int(f), t=round(float(f / FPS), 1),
                    gap=round(float(gap[f]), 2), pet=round(float(pet), 2),
                    v_truck=round(float(speed[f]), 2), v_person=round(float(ps), 2),
                    angle=round(float(angle)) if np.isfinite(angle) else "",
                    truck_cams=int(tseen[f].sum()), person_cams=int(pseen[f].sum()),
                    x=round(float(txy[f, 0]), 1), y=round(float(txy[f, 1]), 1)))
    moving = {t: tracks[t][2] for t in trucks}
    vis = {t: tracks[t][3].any(1) for t in trucks}
    print(f"{scene.name}: {frames / FPS:.0f} s, {len(trucks)} forklifts, {len(people)} people; "
          f"forklift seconds moving and seen by a camera "
          f"{sum(((np.hypot(*moving[t].T) > 0.3) & vis[t]).sum() for t in trucks) / FPS:.0f}, "
          f"top speed {max([np.nanpercentile(np.hypot(*v.T), 99) for v in moving.values()] or [0]):.1f} m/s; "
          f"encounters {len(rows)}, gap under 1 m {sum(r['gap'] < 1 for r in rows)}, "
          f"crossing with PET under 3 s {sum(r['pet'] < 3 and r['v_person'] > 0.3 for r in rows)}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+", type=Path)
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()
    rows = [r for s in a.scenes for r in encounters(s.expanduser())]
    rows.sort(key=lambda r: r["gap"])
    if a.csv and rows:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with a.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    for r in rows[:15]:
        print(r)
