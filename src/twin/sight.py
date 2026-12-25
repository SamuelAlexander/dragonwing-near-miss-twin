"""Line of sight on the floor plan: can the driver see the person past the racks?"""
import json
from pathlib import Path

import numpy as np

DRIVER_EYE = 1.80    # metres above the floor, seated under a 2.1 m guard; the 3D view uses the same
CHEST = 1.2          # we ask whether the driver could see the person's chest


class Plan:
    """Solid blocks (racks, pallet rows): axis-aligned footprints with a height."""

    def __init__(self, blocks, floor=None):
        self.names = [b["name"] for b in blocks]
        self.rect = np.array([b["rect"] for b in blocks], float).reshape(-1, 4)
        self.height = np.array([b["height"] for b in blocks], float)
        self.floor = floor or [*(self.rect[:, :2].min(0) - 6), *(self.rect[:, 2:].max(0) + 6)]     # x0, y0, x1, y1

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text()); return cls(d["blocks"], d.get("floor"))

    def clear(self, eye, target, eye_z=DRIVER_EYE, target_z=CHEST):
        """True where the straight line from eye (n, 2) to target (n, 2) meets no block."""
        a, b = np.atleast_2d(eye).astype(float), np.atleast_2d(target).astype(float)
        d = np.where(np.abs(b - a) < 1e-9, 1e-9, b - a)[:, None]
        lo = (self.rect[None, :, :2] - a[:, None]) / d
        hi = (self.rect[None, :, 2:] - a[:, None]) / d
        enter = np.maximum(np.minimum(lo, hi).max(-1), 0)
        leave = np.minimum(np.maximum(lo, hi).min(-1), 1)
        lowest = np.minimum(eye_z + (target_z - eye_z) * enter, eye_z + (target_z - eye_z) * leave)
        return ~((enter < leave) & (lowest < self.height[None])).any(1)
