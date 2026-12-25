#!/usr/bin/env python3
"""The same seconds of scene 022 with the stock COCO model and with ours, from two recordings of the live screen: camera 3 above, the floor in front of the rack below.
    before_after.py <before screen.mp4> <its first second> <after screen.mp4> <its first second> <seconds> <out.mp4>"""
import os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand")]
from PIL import Image
import tokens as T
from small_print import SYNTHETIC, small_print
from twin.screen import INK, plate
b, b0, a, a0, long, out = sys.argv[1:]; W, H, BAR, w = 1440, 1080, 96, 716; ch = round(w * 9 / 16); fh = H - BAR - ch - 6; fw = 860; V = [cv2.VideoCapture(b), cv2.VideoCapture(a)]; shade = T.BugShade()
for v, s in zip(V, (b0, a0)): v.set(cv2.CAP_PROP_POS_FRAMES, round(float(s) * 30))
pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
for _ in range(round(float(long) * 30)):
    im = np.full((H, W, 3), INK, np.uint8)
    for k, (v, name) in enumerate(zip(V, ("Before: stock COCO model", "After: trained on forklifts"))):
        ok, p = v.read(); assert ok, "the recording is too short"; p = p[:, :, ::-1]; x = k * (W - w); h = round(fw * fh / w)
        im[BAR:BAR + ch, x:x + w] = cv2.resize(p[540:810, :480], (w, ch), interpolation=cv2.INTER_CUBIC); im[BAR + ch + 6:, x:x + w] = cv2.resize(p[1080 - h:, 1060:1060 + fw], (w, fh), interpolation=cv2.INTER_AREA)
        q = plate(((name, "SemiBold"),), 36); at = x + (w - q.shape[1]) // 2; im[18:18 + q.shape[0], at:at + q.shape[1]] = q[..., :3]
    small_print(im, SYNTHETIC, 16, H - 10); pil = Image.fromarray(im); T.paste_bug(pil, colour=shade(pil)); pipe.stdin.write(np.asarray(pil).tobytes())
pipe.stdin.close(); pipe.wait()
