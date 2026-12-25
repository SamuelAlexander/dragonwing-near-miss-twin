#!/usr/bin/env python3
"""The staged blind-corner near miss at the Warehouse_022 crossroads, as numbers.

    stage_near_miss.py [--csv out.csv]     prints the beats; the csv has both paths at 30 a second

Our own code says when each camera and the driver can see the walker, and when the alarm would ring on
perfect tracks. This is a script for footage that does not exist yet, not a result.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from twin.geometry import gap_to_box, load_cameras
from twin.predict import PERSON_R, TRUCK_L, TRUCK_W, Alarm, conflicts
from twin.sight import Plan
from twin.tracker import Track
FPS, SECONDS = 30, 12.0
T = np.arange(0, SECONDS, 1 / FPS)


def path(points):
    """Piecewise straight path through (time, x, y)."""
    p = np.array(points, float); return np.c_[np.interp(T, p[:, 0], p[:, 1]), np.interp(T, p[:, 0], p[:, 2])]


# Truck: east along the aisle between racks W2 and W3 at 2.0 m/s, straight over the crossroads, never stops.
TRUCK = path([(0, -78.0, -83.2), (12, -54.0, -83.2)])
# Walker: south down the cross aisle, close to the end of rack W2, 1.4 m/s; stops dead at 6.35 s, steps back at 8.
WALKER = path([(0, -64.2, -73.0), (6.35, -64.2, -81.89), (8.0, -64.2, -81.89), (9.0, -64.2, -81.2), (12, -64.2, -81.2)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", type=Path); a = ap.parse_args()
    plan = Plan.load(ROOT / "configs/warehouse_022.json")
    scene = next(Path.home().glob("Datasets/smartspaces-2026/*/Warehouse_022")); cams = load_cameras(scene)
    gap = gap_to_box(WALKER, TRUCK, 0.0, TRUCK_L, TRUCK_W) - PERSON_R; near = int(gap.argmin())
    print(f"closest {gap[near]:.2f} m at {T[near]:.2f} s; under 1.5 m from {T[np.flatnonzero(gap < 1.5)[0]]:.2f} to {T[np.flatnonzero(gap < 1.5)[-1]]:.2f} s")
    see = plan.clear(TRUCK + [-0.2, 0], WALKER); print(f"driver first sees the walker at {T[np.flatnonzero(see)[0]]:.2f} s")
    for c in cams:
        for name, P, h in (("truck", TRUCK, 2.2), ("walker", WALKER, 1.72)):
            uv, z = c.project(np.c_[P, np.full(len(P), h / 2)])
            inside = (z > 0) & (uv > 0).all(1) & (uv < c.size).all(1) & plan.clear(np.repeat(c.centre[None, :2], len(P), 0), P, c.centre[2], h / 2)
            ok = np.flatnonzero(inside); foot, _ = c.project(np.c_[P, np.zeros(len(P))]); top, _ = c.project(np.c_[P, np.full(len(P), h)])
            print(f"  {c.id} {name}: " + (f"{T[ok[0]]:.1f} to {T[ok[-1]]:.1f} s, {inside.mean():.0%}; height {np.median((foot - top)[ok, 1]):.0f} px" if len(ok) else "never"))
    vt, vw = np.gradient(TRUCK, 1 / FPS, axis=0), np.gradient(WALKER, 1 / FPS, axis=0); alarm = Alarm(on=0.7)
    for i in range(0, len(T), 2):
        tr = [Track(k, kind, np.r_[P[i], v[i]], np.diag([.01, .01, .02, .02]), 0, 0, 9, yaw=float(np.arctan2(v[i, 1], v[i, 0])))
              for k, kind, P, v in ((1, "forklift", TRUCK, vt), (2, "person", WALKER, vw))]
        for c in alarm.step(T[i], conflicts(tr, plan)):
            print(f"alarm on perfect tracks at {T[i]:.2f} s, {T[near] - T[i]:.1f} s before the closest moment; blind {c.blind}")
    if a.csv:
        with a.csv.open("w") as f:
            w = csv.writer(f); w.writerow("time truck_x truck_y truck_heading walker_x walker_y gap driver_sees".split())
            w.writerows([f"{t:.3f}", *TRUCK[i].round(3), 0, *WALKER[i].round(3), round(float(gap[i]), 3), int(see[i])] for i, t in enumerate(T))


if __name__ == "__main__":
    main()
