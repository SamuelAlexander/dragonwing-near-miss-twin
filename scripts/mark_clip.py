#!/usr/bin/env python3
"""A piece of a clip, cut to 4:3 around its middle (WIDE=1 keeps the full width), with the corner mark.     STUDIO=~/Projects/studio scripts/mark_clip.py <in.mp4> <first second> <seconds> <out.mp4> ["words for the bottom left"]"""
import os, subprocess, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand"))
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from small_print import small_print
import tokens as T
src, a, n, out = sys.argv[1:5]; note = sys.argv[5] if len(sys.argv) > 5 else None; v = cv2.VideoCapture(src); v.set(cv2.CAP_PROP_POS_FRAMES, round(float(a) * 30)); H = int(v.get(4)); W = int(v.get(3)) if os.environ.get("WIDE") else H * 4 // 3; x = (int(v.get(3)) - W) // 2; shade = T.BugShade()
p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
for _ in range(round(float(n) * 30)):
    im = v.read()[1][:, x:x + W, ::-1].copy()
    if note: small_print(im, note, 28, H - 28, 20)      # 20, not 16: these GIFs are 640 and 720 px wide
    im = Image.fromarray(im); T.paste_bug(im, colour=shade(im)); p.stdin.write(np.asarray(im).tobytes())
p.stdin.close(); p.wait()
