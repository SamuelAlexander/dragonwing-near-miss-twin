"""Camera calibration and floor geometry. World: metres, z up, floor at z = 0."""
import json
import os
from pathlib import Path

import numpy as np


class Camera:
    """One calibrated camera: world to pixels, and pixels to the floor."""

    def __init__(self, sensor: dict):
        self.id = sensor["id"]
        attributes = {a["name"]: a["value"] for a in sensor["attributes"]}
        self.size = (int(attributes["frameWidth"]), int(attributes["frameHeight"]))
        self.K = np.array(sensor["intrinsicMatrix"], float)
        self.Rt = np.array(sensor["extrinsicMatrix"], float)
        self.P = self.K @ self.Rt
        self.centre = -self.Rt[:, :3].T @ self.Rt[:, 3]
        self.to_floor_h = np.linalg.inv(self.P[:, [0, 1, 3]])
        self.ray_m = self.Rt[:, :3].T @ np.linalg.inv(self.K)      # pixel to direction in the world
        self._planes = {0.0: self.to_floor_h}      # one homography per height, worked out once

    def project(self, xyz):
        """World points (n, 3) to pixels (n, 2) and depth (n,)."""
        xyz = np.atleast_2d(xyz)
        q = xyz @ self.P[:, :3].T + self.P[:, 3]
        return q[:, :2] / q[:, 2:3], q[:, 2]

    def to_floor(self, uv, height=0.0):
        """Pixels (n, 2) to world (x, y) on the plane z = height."""
        uv = np.atleast_2d(uv)
        H = self._planes.get(height)
        if H is None:
            P = self.P
            H = self._planes[height] = np.linalg.inv(np.c_[P[:, 0], P[:, 1], P[:, 2] * height + P[:, 3]])
        q = uv @ H[:, :2].T + H[:, 2]
        return q[:, :2] / q[:, 2:3]


def load_cameras(path) -> list:
    path = Path(path)
    if path.is_dir():
        path = path / "calibration.json"
    calib = json.loads(path.read_text())
    return [Camera(s) for s in calib["sensors"] if s["type"] == "camera"]


def demo_cameras() -> list:
    """The four cameras of the staged clips: Warehouse_022's, or those of the calibration file in TWIN_CALIB when a clip moved them."""
    return load_cameras(os.environ.get("TWIN_CALIB") or next(Path.home().glob("Datasets/smartspaces-2026/*/Warehouse_022")))[:4]


def gap_to_box(points, centre, yaw, length, width):
    """Distance from points (n, 2) to a turned rectangle; 0 inside. Arguments broadcast."""
    d = points - centre
    c, s = np.cos(yaw), np.sin(yaw)
    along = np.abs(d[..., 0] * c + d[..., 1] * s) - length / 2
    across = np.abs(-d[..., 0] * s + d[..., 1] * c) - width / 2
    return np.hypot(np.maximum(along, 0), np.maximum(across, 0))
