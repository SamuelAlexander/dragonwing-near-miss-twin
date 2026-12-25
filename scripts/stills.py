#!/usr/bin/env python3
"""Three README pictures: images/training.jpg (what it learned from), images/steps.jpg (where an 8-bit box edge can sit), images/behind.jpg (a forklift from behind).
    STUDIO=~/Projects/studio .venv/bin/python scripts/stills.py <training photos folder> <AI-generated view.mp4> <the board's boxes for it.npz> <its frame>
Single frames of the dataset come from Hugging Face over the network, a few MB each, and stay in runs/stills."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand")]
from PIL import Image
import tokens as T
from small_print import small_print
from twin.geometry import load_cameras
from twin.screen import AZURE, BONE, INK, plate
URL = "https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/d38193be60906679124732a4be9a6516821e2bed/MTMC_Tracking_2026/{}/{}/videos/{}.mp4"
photos, generated, boxes, moment = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]); keep = ROOT / "runs/stills"; keep.mkdir(parents=True, exist_ok=True); DATA = Path.home() / "Datasets/smartspaces-2026"


def frame(name):
    """Warehouse_004_Camera_0001_02347 as a 1080p RGB picture."""
    out = keep / f"{name}.png"; split = "val" if name[10:13] in ("020", "021", "022") else "train"
    if not out.exists(): subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{int(name[26:]) / 30:.3f}", "-i", URL.format(split, name[:13], name[14:25]), "-frames:v", "1", str(out)], check=True, timeout=100)
    return cv2.imread(str(out))[:, :, ::-1].copy()


def put(im, parts, size, x, y, anchor="lt"):
    a = plate(tuple(parts), size)[..., :3]; h, w = a.shape[:2]; x -= w if "r" in anchor else 0; y -= h if "b" in anchor else h // 2 if "m" in anchor else 0; im[y:y + h, x:x + w] = a


def save(im, name): pil = Image.fromarray(im); T.paste_bug(pil); pil.save(ROOT / "images" / name, quality=88); print(name, pil.size)


def box(im, b, color, width): x0, y0, x1, y1 = np.round(b).astype(int).tolist(); cv2.rectangle(im, (x0, y0), (x1, y1), INK, width + 3); cv2.rectangle(im, (x0, y0), (x1, y1), color, width)


def training():
    left = ["Warehouse_004_Camera_0001_02347", "Warehouse_001_Camera_0005_03522", "Warehouse_003_Camera_0004_00725"]; right = ["photo_pics_loco_37328.jpg", "photo_pics_loco_36332.jpg", "photo_pics_loco_32514.jpg"]
    w, h, gap, top = 797, 448, 6, 84; im = np.full((top + 3 * h + 2 * gap, 1600, 3), INK, np.uint8)
    sets = [json.loads((ROOT / "train/labels_hold/train.json").read_text()), json.loads((photos / "annotations/train.json").read_text())]
    with ThreadPoolExecutor(3) as p: views = list(p.map(frame, left))
    for col, (names, j) in enumerate(zip((left, right), sets)):
        for row, n in enumerate(names):
            info = next(i for i in j["images"] if i["file_name"] == n + ("" if col else ".jpg")); q = cv2.imread(str(photos / "images" / n))[:, :, ::-1] if col else views[row]; k = max(w / info["width"], h / info["height"])
            q = cv2.resize(q, (round(info["width"] * k), round(info["height"] * k)), interpolation=cv2.INTER_AREA); dx, dy = (q.shape[1] - w) // 2, (q.shape[0] - h) // 2; q = q[dy:dy + h, dx:dx + w].copy()
            for a in (a for a in j["annotations"] if a["image_id"] == info["id"]):
                x, y, bw, bh = np.array(a["bbox"]) * k; box(q, (x - dx, y - dy, x + bw - dx, y + bh - dy), (BONE, AZURE)[a["category_id"] - 1], 3)
            if n.endswith("32514.jpg"): q[216:250, 280:342] = cv2.GaussianBlur(q[216:250, 280:342], (0, 0), 7)      # a maker's name
            y, x = top + row * (h + gap), col * (w + gap); im[y:y + h, x:x + w] = q
        put(im, [(("Rendered warehouses", "Real photos")[col], "SemiBold")], 38, col * (w + gap), 10)
    small_print(im, "Left: synthetic pictures", 16, im.shape[0] - 16); save(im, "training.jpg")


def steps():
    name = "Warehouse_020_Camera_0016_04884"; cam = next(c for c in load_cameras(DATA / "val/Warehouse_020") if c.id.endswith("0016")); q = frame(name); K = 8; x0, y0, w, h = 1165, 350, 200, 150
    im = cv2.resize(q[y0:y0 + h, x0:x0 + w], None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC); step = 1920 / 255; far = {}
    for n in range(int(y0 / step) + 1, int((y0 + h) / step) + 1):
        v = n * step; y = round((v - y0) * K); p = np.asarray(cam.to_floor(np.array([[1289., v]])))[0]; d = float(np.hypot(*(p[:2] - cam.centre[:2])))
        if not 443 < v < 487: continue
        cv2.line(im, (0, y), (im.shape[1], y), INK, 6); cv2.line(im, (0, y), (im.shape[1], y), (84, 220, 232), 3); put(im, [(f"{d:.1f} m", "Bold")], 34, im.shape[1] - 30, y, "rm"); far[n] = round(d, 2)
    put(im, [("Where an 8-bit box can end", "SemiBold")], 52, 30, 30); small_print(im, "Synthetic scene", 24, im.shape[0] - 24); print("camera height", round(float(cam.centre[2]), 2), far)
    (ROOT / "results/steps_8bit.json").write_text(json.dumps(dict(frame=name, camera_height_m=round(float(cam.centre[2]), 2), step_px=round(step, 2), line_to_distance_m=far), indent=1) + "\n"); save(im, "steps.jpg")


def behind():
    v = cv2.VideoCapture(generated); v.set(cv2.CAP_PROP_POS_FRAMES, moment); q = v.read()[1][:, :, ::-1]; d = np.load(boxes); m = (d["frame"] == moment) & (d["conf"] >= .35); s = q.shape[1] / 1920; x0, y0, w, h, K = 470, 120, 380, 285, 4
    im = cv2.resize(q[y0:y0 + h, x0:x0 + w], None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC); print("boxes", d["cls"][m], d["conf"][m].round(2), d["box"][m].round())
    for k, b in zip(d["cls"][m], d["box"][m] * s): box(im, (b - np.array([x0, y0, x0, y0])) * K, (BONE, AZURE)[k], 7)
    put(im, [("Two people, and no forklift", "SemiBold")], 46, 30, 30); small_print(im, "AI-generated", 24, im.shape[0] - 24); save(im, "behind.jpg")


for job in (training, steps, behind):
    if os.environ.get("ONLY", job.__name__) == job.__name__: job()
