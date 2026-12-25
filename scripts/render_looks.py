"""Look-test stills of the 3D view, on the real rack plan of Warehouse_022.

    .venv/bin/python scripts/render_looks.py                 # everything
    .venv/bin/python scripts/render_looks.py night model     # some looks, no sheet

The racks are real (configs/warehouse_022.json, read off the scene's map.png). The people, the truck and
their paths are INVENTED for these stills: a truck and a walker about to meet at a blind rack corner.
Nothing here is output of the detector, the tracker or the prediction.

Writes results/look/{look}_{overview,driver,reveal}.png, sheet.png and 022_racks_check.jpg.
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from small_print import small_print                # noqa: E402
from twin.geometry import load_cameras            # noqa: E402
from twin.render3d import LOOKS, View3D, driver_seat, orbit   # noqa: E402

SCENE = Path.home() / "Datasets/smartspaces-2026/val/Warehouse_022"
FONT = Path.home() / "Projects/studio/brand/fonts/Montserrat-SemiBold.ttf"
OUT = ROOT / "results/look"
TRUCK, WALKER = 1, 2


def track(xy, yaw, speed, turn=0.0, seconds=3.0, spread=0.10):
    """Points 0.1 s apart along a gentle arc, and an uncertainty that grows with time."""
    n = int(seconds * 10) + 1
    t = np.arange(n) * 0.1
    a = yaw + turn * t
    step = speed * 0.1 * np.c_[np.cos(a), np.sin(a)]
    path = np.array(xy) + np.r_[[[0, 0]], np.cumsum(step, 0)[:-1]]
    return path.tolist(), (spread * t).tolist()


def thing(kind, i, xy, heading, speed, phase=0.0, turn=0.0, level="calm", spread=0.10):
    yaw = math.radians(heading)
    path, sigma = track(xy, yaw, speed, turn, spread=spread)
    return {"kind": kind, "id": i, "xy": list(xy), "yaw": yaw, "speed": speed, "phase": phase, "path": path,
            "sigma": sigma, "level": level}


def stage():
    """2 s before the truck and the walker meet at the corner of rack W4."""
    return {"objects": [
        thing("forklift", TRUCK, (-63.90, -96.60), 90, 2.35, level="alert", spread=0.07),
        thing("person", WALKER, (-66.65, -90.65), 0, 1.30, phase=0.02, level="alert"),
        thing("person", 3, (-62.30, -98.90), 200, 1.15, phase=0.55),
        thing("person", 4, (-66.30, -84.70), 180, 1.10, phase=0.30),
    ], "conflicts": [{"xy": [-63.9, -90.3], "radius": 3.0, "level": "alert", "blind": True}], "hide": []}


def driver_state(state, reveal):
    """What the driver sees: no paths and no red floor. Revealed: the walker behind the rack, and the warning."""
    objects = [dict(o) for o in state["objects"]]
    for o in objects:
        if not reveal:
            o["path"] = []
        elif o["id"] == WALKER:
            o["reveal"] = True
    return {"objects": objects, "conflicts": state["conflicts"] if reveal else [], "hide": []}


def shots(state):
    truck = next(o for o in state["objects"] if o["id"] == TRUCK)
    return {"overview": (state, orbit((-63.0, -91.6, 0.6), 23, 63, 46, 32)),
            "driver": (driver_state(state, False), driver_seat(truck)),
            "reveal": (driver_state(state, True), driver_seat(truck))}


def racks_check(plan):
    """The plan's rack corners drawn into a real frame of the scene."""
    camera = next(c for c in load_cameras(SCENE) if c.id == "Camera_0003")
    video = cv2.VideoCapture(str(SCENE / "videos/Camera_0003.mp4"))
    video.set(cv2.CAP_PROP_POS_FRAMES, 150)
    image = video.read()[1]
    for b in plan["blocks"]:
        x0, y0, x1, y1 = b["rect"]
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for i, a in enumerate(corners):
            c = corners[(i + 1) % 4]
            base = np.array([[a[0] + (c[0] - a[0]) * t, a[1] + (c[1] - a[1]) * t, 0] for t in np.linspace(0, 1, 60)])
            post = np.array([[*a, z] for z in np.linspace(0, b["height"], 30)])
            for line in (base, post):
                uv, depth = camera.project(line)
                for p, q, d, e in zip(uv, uv[1:], depth, depth[1:]):
                    if d > 1 and e > 1:
                        cv2.line(image, tuple(np.round(p).astype(int).tolist()), tuple(np.round(q).astype(int).tolist()),
                                 (232, 220, 84), 3, cv2.LINE_AA)
    small_print(image, "Synthetic scene", 24, image.shape[0] - 24)
    cv2.imwrite(str(OUT / "022_racks_check.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 88])


def sheet(looks):
    """Three rows (looks) by three columns (overview, driver, reveal)."""
    from PIL import Image, ImageDraw, ImageFont
    w, h, gap = 960, 540, 12
    out = Image.new("RGB", (3 * w + 4 * gap, 3 * h + 4 * gap), "#0D1715")
    draw, font = ImageDraw.Draw(out), ImageFont.truetype(str(FONT), 26)
    for r, look in enumerate(looks):
        for c, shot in enumerate(("overview", "driver", "reveal")):
            x, y = gap + c * (w + gap), gap + r * (h + gap)
            out.paste(Image.open(OUT / f"{look}_{shot}.png").resize((w, h), Image.LANCZOS), (x, y))
            if c == 0:
                draw.rectangle([x, y + h - 48, x + 28 + draw.textlength(look, font), y + h], fill="#0D1715")
                draw.text((x + 14, y + h - 41), look, font=font, fill="#F2F4EE")
    out.save(OUT / "sheet.png")


def main():
    looks = [a for a in sys.argv[1:] if a in LOOKS] or list(LOOKS)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = json.loads((ROOT / "configs/warehouse_022.json").read_text())
    for look in looks:
        view = View3D(plan, look=look)
        for name, (state, camera) in shots(stage()).items():
            image = view.draw(state, camera)
            cv2.imwrite(str(OUT / f"{look}_{name}.png"), image[..., ::-1])
            times = []
            for _ in range(20):
                t = time.perf_counter()
                view.render(state, camera)
                view.ctx.finish()
                times.append(time.perf_counter() - t)
            print(f"{look:6} {name:9} {view.triangles:7d} triangles (+{view.shadow_triangles} in the shadow map)  {1000 * np.median(times):5.1f} ms a frame", flush=True)
        view.release()
    if len(looks) == len(LOOKS):
        racks_check(plan)
        sheet(looks)


if __name__ == "__main__":
    main()
