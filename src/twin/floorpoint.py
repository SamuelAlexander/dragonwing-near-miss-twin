"""From a 2D box in one camera to a point on the floor, with a standard deviation.

The bottom of a box should be where the feet or wheels touch the floor. Behind a rack beam or a
pallet it is not: hide 0.2 m of a person from a camera 3 m up and they seem 2 m farther away. So
we ask, for every amount that could be hidden, how tall the object would then have to be, and
weigh the answers by the heights we expect. What stays unknown ends up in the standard deviation.
The bottom centre is also the near edge of the object, so we add half its depth.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class Kind:
    heights: tuple         # metres, floor to the top of the box, helmet included; one per common size
    spread: float          # standard deviation around each
    hidden: float          # how often the bottom is out of sight
    depth: float           # half the depth seen from any side, metres
    length: float = 0.0    # with a width, depth follows the heading when it is known
    width: float = 0.0


PERSON = Kind(heights=(1.87,), spread=0.12, hidden=0.25, depth=0.15)
FORKLIFT = Kind(heights=(1.99, 2.77), spread=0.08, hidden=0.15, depth=0.75, length=1.87, width=1.13)
EDGE = 6                   # pixels: a box this close to the frame edge is cut
PIXELS = 0.02              # box jitter as a fraction of the box height
HIDDEN = np.r_[0, np.arange(0.05, 1.3, 0.1)]   # metres of the object that may be out of sight at the bottom
ODD = 0.02                 # chance of any height at all (crouching, a load on the forks)
HEIGHTS, SPREAD, HIDE = (1.80,), 0.15, 0.15       # for people, in place of the fields above, so that a sweep can change them
GOOD = 8.0                 # metres of standard deviation up to which a box may start a track


class Points(NamedTuple):
    xy: np.ndarray         # (n, 2) metres on the floor
    sigma: np.ndarray      # (n,) standard deviation along the line of sight
    across: np.ndarray     # (n,) and sideways to it
    ray: np.ndarray        # (n, 2) unit vector away from the camera
    trusted: np.ndarray    # (n,) False when the box is cut or says too little about depth

    xy2: np.ndarray        # (n, 2, 2) the point if nothing is hidden, and if something is
    sigma2: np.ndarray     # (n, 2) their standard deviations along the line of sight
    log2: np.ndarray       # (n, 2) minus twice the log of how likely each is

    def cov(self):
        """(n, 2, 2) covariance on the floor of the single best guess."""
        return self._cov(self.sigma[:, None])[:, 0]

    def cov2(self):
        """(n, 2, 2, 2) covariance of each of the two readings."""
        return self._cov(self.sigma2)

    def _cov(self, sigma):
        r = self.ray
        s = np.stack([-r[:, 1], r[:, 0]], 1)
        along, side = r[:, :, None] * r[:, None], s[:, :, None] * s[:, None]
        return (sigma[..., None, None] ** 2 * along[:, None]
                + self.across[:, None, None, None] ** 2 * side[:, None])


def _pair(a, b):
    out = np.empty((len(a), 2))
    out[:, 0], out[:, 1] = a, b
    return out


def bottom_centre(cam, box):
    box = np.atleast_2d(box)
    return cam.to_floor(np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]])


def _rise(cam, u, v):
    """Metres a pixel's ray climbs for each metre it travels over the floor."""
    d = np.column_stack((u, v, np.ones(len(u)))) @ cam.ray_m.T
    return d[:, 2] / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)


def locate(cam, box, kind, yaw=None):
    """Boxes (n, 4) in pixels to Points on the floor."""
    if kind is PERSON: heights, spread, hidden = HEIGHTS, SPREAD, HIDE
    else: heights, spread, hidden = kind.heights, kind.spread, kind.hidden
    box = np.atleast_2d(box).astype(float)
    mid = (box[:, 0] + box[:, 2]) / 2
    seen = box[:, 3] - box[:, 1]
    H = cam.centre[2]
    ray = cam.to_floor(_pair(mid, box[:, 3])) - cam.centre[:2]
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    depth = np.full(len(box), kind.depth)
    if yaw is not None and kind.length:
        a = np.asarray(yaw) - np.arctan2(ray[:, 1], ray[:, 0])
        known = np.isfinite(a)
        depth[known] = 0.5 * (kind.length * np.abs(np.cos(a)) + kind.width * np.abs(np.sin(a)))[known]
    cut_low, cut_top = box[:, 3] > cam.size[1] - EDGE, box[:, 1] < EDGE
    cut_side = (box[:, 0] < EDGE) | (box[:, 2] > cam.size[0] - EDGE)
    jitter = np.maximum(PIXELS * seen, 1.5)
    low = np.minimum(_rise(cam, mid, box[:, 3]), -1e-3)
    top = _rise(cam, mid, box[:, 1])
    # For each amount hidden (columns): how far away is it, and how tall must it then be?
    far = (H - HIDDEN) / -low[:, None]
    tall = H + top[:, None] * (far + depth[:, None])
    wobble = np.abs(top - _rise(cam, mid, box[:, 1] + jitter))[:, None] * far
    wide = spread ** 2 + 2 * wobble ** 2
    fit = sum(np.exp(-0.5 * (tall - h) ** 2 / wide) for h in heights) / len(heights) + ODD
    fit = np.where(cut_top[:, None], (tall < max(heights) + spread) + ODD, fit)    # it is at least this tall
    prior = np.full((len(box), len(HIDDEN)), hidden / (len(HIDDEN) - 1))
    prior[:, 0] = 1 - hidden
    prior[cut_low] = 1 / len(HIDDEN)
    w = fit * prior
    w /= w.sum(1, keepdims=True)
    dist = (w * far).sum(1)
    unsure = (w * (far - dist[:, None]) ** 2).sum(1)
    xy = cam.centre[:2] + (dist + depth)[:, None] * ray
    # One box jitter moved into metres on the floor, along the line of sight.
    step = np.abs(H / -low - H / np.maximum(-_rise(cam, mid, box[:, 3] - jitter), 1e-3))
    plain = np.minimum(step, 5) ** 2 + (0.15 if kind is PERSON else 0.25) ** 2
    sigma = np.sqrt(plain + unsure)
    # The two readings apart: a track that knows where its object was can tell which one it is.
    some = w[:, 1:].sum(1)
    d1 = (w[:, 1:] * far[:, 1:]).sum(1) / some
    var1 = (w[:, 1:] * (far[:, 1:] - d1[:, None]) ** 2).sum(1) / some
    two = np.stack((far[:, 0], d1), 1)
    xy2 = cam.centre[:2] + (two + depth[:, None])[..., None] * ray[:, None]
    sigma2 = np.clip(np.sqrt(np.stack((plain, plain + var1), 1)), 0.1, 10)
    log2 = -2 * np.log(np.maximum(np.stack((w[:, 0], some), 1), 1e-9))
    # Sideways the box is far more certain than in depth.
    across = np.hypot(jitter * dist / cam.K[0, 0], 0.10)
    across = np.where(cut_side, across + 0.25, across)
    trusted = ~cut_low & ~cut_side & (sigma < GOOD)
    return Points(xy, np.clip(sigma, 0.1, 10), np.clip(across, 0.1, 5), ray, trusted, xy2, sigma2, log2)
