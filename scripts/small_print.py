"""What kind of picture this is, as small print: "Staged scene, simulated detections". Kept so small that it never pulls the eye from the action.
A single line per picture, in a bottom corner, white at 60 % with a tight dark edge (readable on a light gray floor), no box, 1.5 % of the picture's shorter side. The plain statement stands in the caption below the clip."""
from functools import lru_cache
import cv2, numpy as np
from PIL import Image, ImageDraw
from twin.screen import font
STAGED, SYNTHETIC, REAL = "Staged scene, simulated detections", "Synthetic scene, detections from the board", "Real footage, detections from the board"


def size_for(width, height): return round(.015 * min(width, height))


@lru_cache(None)
def _masks(text, size):
    """The letters and their shadow, 0 to 1, with `size` pixels of room on every side."""
    f = font("SemiBold", size); im = Image.new("L", (round(f.getlength(text)) + 2 * size, 3 * size)); ImageDraw.Draw(im).text((size, 2 * size), text, 255, f, anchor="ls")
    a = np.asarray(im, np.float32) / 255; return a, np.clip(cv2.GaussianBlur(a, (0, 0), size / 9) * 2.2, 0, 1)


def small_print(im, text, x, y, size=None):
    """Writes into `im` (RGB array) with the first letter at x and the baseline at y."""
    size = size or size_for(im.shape[1], im.shape[0]); a, s = _masks(text, size); h, w = a.shape; x, y = round(x) - size, round(y) - 2 * size
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, im.shape[1]), min(y + h, im.shape[0]); assert x + size >= 0 and x + w - size <= im.shape[1] and y + 2 * size <= im.shape[0], f"outside: {text}"
    a, s = (m[y0 - y:y1 - y, x0 - x:x1 - x, None] for m in (a, s)); p = im[y0:y1, x0:x1].astype(np.float32) * (1 - .72 * s * (1 - a)); im[y0:y1, x0:x1] = np.round(p + (255 - p) * .6 * a).astype(np.uint8)
