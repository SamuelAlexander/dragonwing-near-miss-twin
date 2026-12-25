#!/usr/bin/env python3
"""A piece of the board's own screen recording as a clip, with the corner mark and the small print under the screen's own totals.     screen_clip.py <screen.mp4> <first second> <seconds> <out.mp4>"""
import os, subprocess, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand"))
from PIL import Image
import tokens as T
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../src"))
from small_print import SYNTHETIC, small_print
LIFT = .06          # clear of the floor view's shelf edges
src, a, n, out = sys.argv[1:]; v = cv2.VideoCapture(src); v.set(cv2.CAP_PROP_POS_FRAMES, round(float(a) * 30)); W, H = int(v.get(3)), int(v.get(4)); shade = T.BugShade(lift=LIFT)
p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
for _ in range(round(float(n) * 30)): a = v.read()[1][:, :, ::-1].copy(); small_print(a, SYNTHETIC, 520, H - 12); im = Image.fromarray(a); T.paste_bug(im, colour=shade(im), lift=LIFT); p.stdin.write(np.asarray(im).tobytes())
p.stdin.close(); p.wait()
