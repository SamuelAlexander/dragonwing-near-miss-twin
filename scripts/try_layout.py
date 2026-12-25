#!/usr/bin/env python3
"""Would these cameras do for a staged clip? Runs its people and truck through the app before anyone renders.
    try_layout.py <truth.json of any view> <layout.json> [--starts 2.0,2.3,2.5] [--miss 0,0.15] [--sets 0123,...]
layout.json: {"0": {"at": [x, y, z], "to": [x, y, z], "f": pixels at 1920}, ...}; "calib": a calibration.json instead takes its first four cameras.
Boxes are simulated: a grid of points on the truck, its driver and the worker, those behind a rack left out, 1.5 % jitter. No picture, no detector."""
import argparse, json, sys
from itertools import combinations
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]
from live import Twin
from twin.geometry import Camera, gap_to_box, load_cameras
from twin.predict import PERSON_R, TRUCK_L, TRUCK_W
from twin.sight import Plan
FPS = 24


def camera(name, at, to, f):
    at, to = np.array(at, float), np.array(to, float); z = to - at; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x); R = np.stack([x, np.cross(z, x), z])
    return Camera(dict(id=name, attributes=[dict(name="frameWidth", value="1920"), dict(name="frameHeight", value="1080")], intrinsicMatrix=[[f, 0, 960], [0, f, 540], [0, 0, 1]], extrinsicMatrix=np.c_[R, -R @ at].tolist()))


def solid(l, w, z0, z1): return np.stack(np.meshgrid(np.linspace(-l / 2, l / 2, 5), np.linspace(-w / 2, w / 2, 3), np.linspace(z0, z1, 8)), -1).reshape(-1, 3)


def shown(cam, plan, at, yaw, points):
    """The box round the points this camera sees, and the share of them it sees; None when under half or too small."""
    c, s = np.cos(yaw), np.sin(yaw); p = np.c_[at[0] + c * points[:, 0] - s * points[:, 1], at[1] + s * points[:, 0] + c * points[:, 1], points[:, 2]]; uv, z = cam.project(p)
    ok = (z > .3) & (uv >= 0).all(1) & (uv <= [1920, 1080]).all(1)
    for h in np.unique(p[:, 2]):
        k = p[:, 2] == h; ok[k] &= plan.clear(np.repeat(cam.centre[None, :2], k.sum(), 0), p[k, :2], cam.centre[2], h)
    if ok.mean() < .3: return None
    b = np.r_[uv[ok].min(0), uv[ok].max(0)]; return b if b[3] - b[1] > 20 else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("truth", type=Path); ap.add_argument("layout", type=Path); ap.add_argument("--starts", default="2.0,2.3,2.5"); ap.add_argument("--miss", default="0,0.15"); ap.add_argument("--sets"); ap.add_argument("--draws", type=int, default=20); a = ap.parse_args()
    F = json.loads(a.truth.expanduser().read_text())["frames"]; plan = Plan.load(ROOT / "configs/warehouse_022.json"); truck, man = (np.array([f[k][:2] for f in F], float) for k in ("truck", "worker")); v = np.gradient(truck, axis=0); yaw = np.arctan2(v[:, 1], v[:, 0])
    J = json.loads(a.layout.read_text()); cams = {str(i): c for i, c in enumerate(load_cameras(Path(J["calib"]).expanduser())[:4])} if "calib" in J else {k: camera(k, **q) for k, q in J.items()}
    things = (("forklift", truck, solid(2.49, 1.16, 0, 2.05)), ("person", truck, solid(.5, .5, .65, 1.95)), ("person", man, solid(.35, .45, 0, 1.78))); box = {k: [[(kind, shown(c, plan, at[i], yaw[i], pts)) for kind, at, pts in things] for i in range(len(F))] for k, c in cams.items()}
    gap = gap_to_box(man, truck, yaw, TRUCK_L, TRUCK_W) - PERSON_R; print(f"closest {gap.min():.2f} m at {gap.argmin() / FPS:.2f} s")
    for k, c in cams.items():
        t = lambda n: [i / FPS for i in range(len(F)) if box[k][i][n][1] is not None]; h = lambda n: [round(float(q[3] - q[1])) for i in range(48, 200) if (q := box[k][i][n][1]) is not None]; say = lambda n: f"{t(n)[0]:.1f} to {t(n)[-1]:.1f} s, {min(h(n), default=0)} to {max(h(n), default=0)} px high" if t(n) else "never"
        print(f"camera {k}: truck {say(0)}; worker {say(2)}")
    for s in a.sets.split(",") if a.sets else ["".join(q) for q in combinations(cams, 4)]:
        for miss in map(float, a.miss.split(",")):
            line = []
            for start in map(float, a.starts.split(",")):
                at, blind, extra, f0 = [], 0, 0, round(start * FPS)
                for seed in range(a.draws):
                    rng = np.random.default_rng(seed); tw = Twin([cams[k] for k in s], plan)
                    for i in range(f0, min(len(F), int(gap.argmin()) + 12)):
                        tw.step((i - f0) / FPS, [[(kind, .9, *(b + rng.normal(0, .015, 4) * (b[3] - b[1]))) for kind, b in box[k][i] if b is not None and rng.random() >= miss] for k in s])
                    if tw.events: at.append(tw.events[0]["t"]); blind += tw.events[0]["blind"]
                    extra += len(tw.events) > 1
                line.append(f"start {start}: {len(at)}/{a.draws} after {np.median(at):.2f} s ({min(at):.2f} to {max(at):.2f}), blind {blind}, extra {extra}" if at else f"start {start}: none")
            print(f"cameras {s}, {miss:.0%} missed | " + " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
