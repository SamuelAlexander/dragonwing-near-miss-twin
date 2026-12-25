#!/usr/bin/env python3
"""Which people and forklifts does the detector miss: far ones, small ones, hidden ones?
    recall_by.py <weights> <folder of validation pictures> <scenes, as 021,022> [confidence, default 0.35]
Truth boxes of 18 px or more at 1080p, as in the AP; a hit is the right class at IoU 0.5. Needs YOLOX=<folder>; runs on the Mac GPU."""
import os, sys
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [os.environ["YOLOX"], str(ROOT / "train"), str(ROOT / "src")]
from exp import TwinExp
from twin.geometry import load_cameras
from yolox.utils import postprocess
weights, folder, scenes = sys.argv[1:4]; conf = float(sys.argv[4]) if len(sys.argv) > 4 else .35; dev = "mps" if torch.backends.mps.is_available() else "cpu"
model = TwinExp(".").get_model(); model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["model"]); model.to(dev).eval(); model.head.decode_in_inference = True
R, boxes = [], 0
for n in scenes.split(","):
    scene = next(Path.home().glob(f"Datasets/smartspaces-2026/*/Warehouse_{n}")); g = dict(np.load(scene / "gt.npz")); cams = {c.id: c for c in load_cameras(scene)}; names = [str(c) for c in g["cams"]]; files = sorted(Path(folder).glob(f"Warehouse_{n}_*.jpg"))
    order = np.argsort(g["frame"], kind="stable"); start = np.searchsorted(g["frame"][order], np.arange(g["frame"].max() + 2))
    for k in range(0, len(files), 8):
        part = files[k:k + 8]; x = np.full((len(part), 3, 544, 960), 114, np.float32)
        for i, f in enumerate(part): x[i, :, :540] = cv2.resize(cv2.imread(str(f)), (960, 540), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
        with torch.no_grad(): out = postprocess(model(torch.from_numpy(x).to(dev)).float().cpu(), 2, .05, .65)
        for f, o in zip(part, out):
            _, _, _, cam, fr = f.stem.split("_"); ci = names.index(f"Camera_{cam}"); cam = cams[f"Camera_{cam}"]; m = order[start[int(fr)]:start[int(fr) + 1]]; o = np.zeros((0, 7)) if o is None else o.numpy()
            for j in m:
                kind = {"Person": 0, "Forklift": 1}.get(str(g["classes"][g["cls"][j]])); b = g["box"][j, ci].astype(float)
                if kind is None or np.isnan(b[0]): continue
                b = np.clip(b, 0, [1920, 1080] * 2)
                if b[3] - b[1] < 18 or b[2] - b[0] < 3: continue
                l, w, h = g["dim"][j]; a = g["rot"][j][2]; c, s = np.cos(a), np.sin(a); p = g["loc"][j]
                corner = np.array([[p[0] + c * dx - s * dy, p[1] + s * dx + c * dy, z] for dx in (-l / 2, l / 2) for dy in (-w / 2, w / 2) for z in (0, h)]); uv, z = cam.project(corner)
                full = np.r_[uv.min(0), uv.max(0)] if (z > .3).all() else np.full(4, np.nan); area = lambda q: (q[2] - q[0]) * (q[3] - q[1]); best = 0
                for q in o[(o[:, 6] == kind) & (o[:, 4] * o[:, 5] >= conf)]:
                    d = q[:4] * 2; i = np.minimum(d[2:], b[2:]) - np.maximum(d[:2], b[:2]); inter = max(i[0], 0) * max(i[1], 0); best = max(best, inter / (area(d) + area(b) - inter))
                R.append((kind, np.hypot(*(p[:2] - cam.centre[:2])), b[3] - b[1], min(1, area(b) / area(full)) if np.isfinite(full[0]) else np.nan, best >= .5, int(n)))
R = np.array(R, float)
for k, name in enumerate(("person", "forklift")):
    q = R[R[:, 0] == k]; print(f"{name}: {q[:, 4].mean():.0%} of {len(q)} found at confidence {conf}")
    show = lambda title, col, edges, q: print(f"  {title:28s}", "  ".join(f"{a}-{b}: {q[m, 4].mean():.0%} ({m.sum()})" for a, b in zip(edges, edges[1:]) if (m := (q[:, col] >= a) & (q[:, col] < b)).any()))
    show("metres from the camera", 1, (0, 10, 20, 30, 40, 60, 200), q); show("box height, px at 1080p", 2, (18, 30, 45, 70, 110, 1100), q); show("share of the box visible", 3, (0, .1, .25, .5, .75, 1.01), q)
    near = q[(q[:, 1] < 30) & (q[:, 3] >= .5)]; print(f"  within 30 m and half visible: {near[:, 4].mean():.0%} of {len(near)}")
