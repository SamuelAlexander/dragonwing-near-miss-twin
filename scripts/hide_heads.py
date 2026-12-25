#!/usr/bin/env python3
"""Blur the heads of people in pictures of the real warehouse. Works in place, before any box is drawn.
    from hide_heads import hide, hide_heads
hide        on the moments we show, from marks made by hand (configs/heads_026.json): also the driver and everybody the detector missed. Stops on a moment without marks.
hide_heads  from the detector's person boxes, for looking at other moments on your own screen: people without a box stay sharp, so don't publish those."""
import json
from pathlib import Path
import cv2, numpy as np
MARKS = json.loads((Path(__file__).resolve().parents[1] / "configs/heads_026.json").read_text())


def marked(frame): return any(a <= frame <= b for a, b in MARKS["complete"])


def hide(img, camera, frame):
    assert marked(frame), f"frame {frame}: no heads marked"
    H, W = img.shape[:2]; k = W / 1920
    for track in MARKS["cameras"][str(camera)]:
        f = [m[0] for m in track]
        if not f[0] <= frame <= f[-1]: continue
        x, y, r = (float(np.interp(frame, f, [m[i] for m in track])) * k for i in (1, 2, 3)); R = r * 1.25
        x0, x1, y0, y1 = max(int(x - R), 0), min(int(x + R) + 1, W), max(int(y - R), 0), min(int(y + R) + 1, H)
        if x1 - x0 < 2 or y1 - y0 < 2: continue
        a = img[y0:y1, x0:x1]; u, v = np.meshgrid(np.arange(x0, x1) - x, np.arange(y0, y1) - y); m = np.clip((R - np.hypot(u, v)) / (R - r), 0, 1)[..., None]
        img[y0:y1, x0:x1] = np.round(a * (1 - m) + cv2.GaussianBlur(a, (0, 0), r * .6, borderType=cv2.BORDER_REPLICATE) * m).astype(np.uint8)
    return img


def hide_heads(img, boxes, tall=90):
    """A person box taller than 90 px at 1080p gets the top of it blurred: a fifth of a standing person, more of one the picture's edge cuts off."""
    H, W = img.shape[:2]
    for x0, y0, x1, y1 in boxes:
        w, h = x1 - x0, y1 - y0
        if h < tall * H / 1080: continue
        y1 = y0 + min(max(.55 * w / h, .2), .8) * h; px, py = .1 * w, .03 * h
        X0, X1, Y0, Y1 = max(int(x0 - px), 0), min(int(x1 + px), W), max(int(y0 - py), 0), min(int(y1), H)
        if X1 - X0 < 2 or Y1 - Y0 < 2: continue
        k = max((Y1 - Y0) // 5, 6) * 2 + 1; img[Y0:Y1, X0:X1] = cv2.GaussianBlur(cv2.GaussianBlur(img[Y0:Y1, X0:X1], (k, k), 0), (k, k), 0)
    return img
