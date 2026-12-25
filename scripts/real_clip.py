#!/usr/bin/env python3
"""The real warehouse clip 026 with the board's boxes, four cameras in a 4:3 grid, all heads blurred (marked by hand, configs/heads_026.json).     real_clip.py <scene folder> <boxes folder> <out.mp4> <first second> <seconds> <line of text>"""
import os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand")]
from PIL import Image
from hide_heads import hide
import tokens as T
from small_print import REAL, small_print
from twin.screen import COLOR, INK, plate
scene, dets, out, t0, long, text = sys.argv[1:]; W, H, BAR = 1440, 1080, 96; w, h = W // 2, (H - BAR) // 2; first = round(float(t0) * 30) // 2 * 2; shade = T.BugShade()
D = [np.load(Path(dets) / f"Warehouse_026_Camera_000{c}.npz") for c in range(4)]; V = [cv2.VideoCapture(str(Path(scene).expanduser() / f"videos/Camera_000{c}.mp4")) for c in range(4)]; [v.set(cv2.CAP_PROP_POS_FRAMES, first) for v in V]
pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "15", "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
for f in range(first, first + round(float(long) * 30), 2):
    im = np.full((H, W, 3), INK, np.uint8)
    for c, (v, d) in enumerate(zip(V, D)):
        p = v.read()[1]; v.grab(); hide(p, c, f); k = 1.0 * h / p.shape[0]; q = cv2.resize(p, (round(p.shape[1] * k), h), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy(); s = q.shape[1] / 1920; m = (d["frame"] == f) & (d["conf"] >= .35)
        for kind, b in zip(d["cls"][m], d["box"][m]): x0, y0, x1, y1 = np.round(b * s).astype(int); cv2.rectangle(q, (x0, y0), (x1, y1), COLOR[("person", "forklift")[kind]], 3)
        cut = (q.shape[1] - w) // 2; x, y = c % 2 * w, BAR + c // 2 * h; im[y:y + h, x:x + w] = q[:, cut:cut + w]; im[y:y + 2, x:x + w] = INK; im[y:y + h, x:x + 2] = INK; a = plate(((f"Camera {c + 1}", "SemiBold"),), 22); im[y:y + a.shape[0], x:x + a.shape[1]] = a[..., :3]
    a = plate(((text, "SemiBold"),), 40); x = (W - a.shape[1]) // 2; im[14:14 + a.shape[0], x:x + a.shape[1]] = a[..., :3]; small_print(im, REAL, 28, H - 28); pil = Image.fromarray(im); T.paste_bug(pil, colour=shade(pil)); pipe.stdin.write(np.asarray(pil).tobytes())
pipe.stdin.close(); pipe.wait()
