"""Stronger picture changes for training, so the detector leans on shape and not on the look of one renderer.
Each picture gets the usual flip and hue shift, then some of: another exposure and contrast, a color cast, less or no color,
blur, camera noise and JPEG blocks. Boxes are not touched."""
import random
import cv2
import numpy as np
from yolox.data import TrainTransform


def change(img, rng=random):
    """A uint8 BGR picture in, the same picture seen by another camera out."""
    if rng.random() < .7:                                                         # exposure, contrast and cast in one lookup table
        x = np.arange(256, dtype=np.float32) / 255; gamma, gain, lift = rng.uniform(.6, 1.7), rng.uniform(.75, 1.25), rng.uniform(-.08, .08)
        lut = np.stack([x ** gamma * gain * (rng.uniform(.85, 1.15) if rng.random() < .5 else 1) + lift for _ in range(3)], 1)
        img = cv2.LUT(img, np.clip(lut * 255, 0, 255).astype(np.uint8).reshape(256, 1, 3))
    r = rng.random()
    if r < .35:                                                                   # grey, or part of the way there
        g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR); k = 1. if r < .12 else rng.uniform(.3, .8)
        img = cv2.addWeighted(g, k, img, 1 - k, 0)
    if rng.random() < .25: img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.5, 1.6))
    if rng.random() < .25:
        n = np.empty(img.shape, np.int16); cv2.randn(n, 0, rng.uniform(3, 12)); img = cv2.add(img, n, dtype=cv2.CV_8U)
    if rng.random() < .3: img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 70)])[1], 1)
    return img


class Look(TrainTransform):
    def __call__(self, image, targets, input_dim):
        return super().__call__(np.ascontiguousarray(change(image)), targets, input_dim)
