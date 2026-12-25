"""Where near misses were called: one soft spot of about a truck's length per alert, on a grid over the floor."""
import numpy as np
CELL, SPREAD, FULL = 0.25, 1.1, 3.0       # metres, metres, alerts on one spot that give the strongest color


class HeatMap:
    def __init__(self, rect):
        self.rect = tuple(map(float, rect)); x0, y0, x1, y1 = self.rect; self.count = 0
        self.x, self.y = np.arange(x0 + CELL / 2, x1, CELL), np.arange(y0 + CELL / 2, y1, CELL); self.grid = np.zeros((len(self.y), len(self.x)), np.float32)

    def add(self, xy, weight=1.0):
        gx, gy = (np.exp(-((a - c) / SPREAD) ** 2 / 2) for a, c in ((self.x, xy[0]), (self.y, xy[1])))
        self.grid += weight * np.outer(gy, gx).astype(np.float32); self.count += 1

    def level(self):
        """0 to 1 for the 3D floor; an absolute scale, so one alert never looks like a hot spot."""
        return np.clip(self.grid / FULL, 0, 1)
