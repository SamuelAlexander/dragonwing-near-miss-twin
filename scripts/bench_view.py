#!/usr/bin/env python3
"""How fast is the 3D view, and does it look the same here as on the Mac?
    bench_view.py [--backend egl] [--look real] [--out folder] [--frames 60]
Renders the staged near miss and a full building (60 people, 9 forklifts, moving). Times end after glFinish."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from twin.render3d import View3D, driver_seat, orbit


def crowd(plan, people, trucks, t):
    rng = np.random.default_rng(1); r = np.array([b["rect"] for b in plan["blocks"]]); lo, hi = r[:, :2].min(0) - 3, r[:, 2:].max(0) + 3; out = []
    for i in range(people + trucks):
        xy, yaw, kind = rng.uniform(lo, hi), rng.uniform(0, 2 * math.pi), "person" if i < people else "forklift"
        v = 1.3 if kind == "person" else 2.0; d = np.array([math.cos(yaw), math.sin(yaw)])
        out.append(dict(kind=kind, id=i, xy=(xy + d * v * t).tolist(), yaw=yaw, speed=v, phase=(t * 0.9 + i * .13) % 1, level="calm",
                        path=[(xy + d * v * (t + s / 10)).tolist() for s in range(31)], sigma=[s * .02 for s in range(31)]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--backend"); ap.add_argument("--look", default="real"); ap.add_argument("--out", type=Path)
    ap.add_argument("--frames", type=int, default=60); ap.add_argument("--size", default="1920x1080"); a = ap.parse_args()
    size = tuple(map(int, a.size.split("x")))
    stage = json.loads((ROOT / "configs/warehouse_022.json").read_text()); full = json.loads((ROOT / "configs/building_a.json").read_text())
    truck = dict(kind="forklift", id=1, xy=[-68.5, -83.2], yaw=0.0, speed=2.0, level="alert", path=[[-68.5 + .2 * i, -83.2] for i in range(31)], sigma=[.02 * i for i in range(31)])
    walker = dict(kind="person", id=2, xy=[-64.2, -78.4], yaw=-math.pi / 2, speed=1.4, phase=.1, level="alert", path=[[-64.2, -78.4 - .14 * i] for i in range(26)], sigma=[.02 * i for i in range(26)])
    near = dict(objects=[truck, walker], conflicts=[dict(xy=[-64.2, -82.6], radius=3.0, level="alert", blind=True)], hide=[])
    views = [("stage_overview", stage, lambda t: near, orbit((-64, -82.5, .6), 23, -48, 46, 32)), ("stage_driver", stage, lambda t: near, driver_seat(truck)),
             ("full_overview", full, lambda t: dict(objects=crowd(full, 60, 9, t), conflicts=near["conflicts"], hide=[]), orbit((-62, -77, .6), 60, 60, 42, 32))]
    view, plan = None, None
    for name, scene, state, cam in views:
        if scene is not plan:
            if view: view.release()
            view, plan = View3D(scene, size, look=a.look, backend=a.backend), scene
            print(view.ctx.info["GL_RENDERER"], "|", view.ctx.info["GL_VERSION"])
        image = view.draw(state(0), cam)
        if a.out: a.out.mkdir(parents=True, exist_ok=True); Image.fromarray(image).save(a.out / f"{name}.jpg", quality=92)
        for i in range(10): view.render(state(i / 25), cam)
        view.ctx.finish(); states = [state(i / 25) for i in range(a.frames)]
        for mode in ("render", "render and read back", "stream"):
            ms = []
            for s in states:
                t = time.perf_counter()
                if mode == "render": view.render(s, cam); view.ctx.finish()
                elif mode == "stream": view.stream(s, cam)
                else: view.draw(s, cam)
                ms.append((time.perf_counter() - t) * 1000)
            print(f"{name:15} {mode:21} median {np.median(ms):6.1f} ms, p90 {np.percentile(ms, 90):6.1f}; {view.triangles / 1e3:.0f}k + {view.shadow_triangles / 1e3:.0f}k shadow triangles", flush=True)


if __name__ == "__main__":
    main()
