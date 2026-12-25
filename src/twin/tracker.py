"""One track per person or forklift on the floor, fed by every camera.

Each camera's boxes become floor points with a covariance. A track takes at most one box
per camera and step (Hungarian matching on the Mahalanobis distance), so three cameras
that see the same walker sharpen one track instead of starting three.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import floorpoint as fp
from .boxes import KINDS, REACH, prepare, without_drivers

ACCEL = {"person": 1.2, "forklift": 0.8}      # m/s2, how hard each may change its velocity
GATE = 9.2                                    # chi-square, 2 degrees of freedom, 99 %
MERGE = {"person": 0.7, "forklift": 1.3}      # two tracks closer than this for a while are one
CONFIRM = 4                                   # hits before a track counts
COAST = 1.5                                   # seconds a confirmed track lives without a box
SLOW_AFTER, SLOW_TAU = 0.3, 1.0               # without a box this long, a track's speed fades out over tau seconds
UNSEEN = 0.5                                  # seconds without a box in open view of a camera before a track goes
STICKY = 10.0                                 # a hidden-feet error lasts, so each such box counts this many times less
START_LOW = True                              # start where the bottom of the box points, not at the average guess
HEADING = False                               # use a truck's heading to know how deep it is
CLEAR = {"person": 1.5, "forklift": 3.0}      # no new track this close (metres) to a known truck: it would be its driver, or the truck itself, half out from behind a rack
ABOARD = 0.15                                 # a person's box inside a truck's, ending this share of the truck's height above its wheels, is the driver
SEAT = ((0.05, 1.5), (1.45, 2.35))            # metres above the floor where a driver's box may end and begin, at the truck's own distance
SIDE = 0.6                                    # metres to each side of the truck's middle where a driver may show
SAME = 1.2                                    # metres between a track without a box and a driver's floor point, to be the same body
FALL = 4.0                                    # how much faster that clock falls than it runs
YOUNG = 1.5                                   # seconds: only so soon after its start can a track without boxes turn out to be the driver; a walker has a longer past
RIDE = 0.5                                    # a person track whose boxes all sat in a moving truck's seat this long (seconds) is its driver; 0 turns it off
TOP_SPEED = {"person": 2.5, "forklift": 6.0}


@dataclass
class Track:
    id: int
    kind: str
    x: np.ndarray                             # x, y, vx, vy
    P: np.ndarray
    born: float
    seen: float
    hits: int = 1
    cams: frozenset = frozenset()
    yaw: float = float("nan")                 # last heading while moving
    turn: float = 0.0                         # rad/s
    boxes: dict = field(default_factory=dict) # camera index -> box, at the last step
    still: float = 0.0                        # seconds without moving
    age: float = 9.0                          # seconds since the first box
    coast: float = 0.0                        # seconds since the last box
    missed: float = 0.0                       # seconds without a box although a camera should see it
    ride: float = 0.0                         # seconds in which every box was in a truck's seat

    @property
    def xy(self):
        return self.x[:2]

    @property
    def speed(self):
        return float(np.hypot(self.x[2], self.x[3]))

    @property
    def confirmed(self):
        return bool(self.hits >= CONFIRM)


class FloorTracker:
    def __init__(self, cams, min_conf=0.35, start_conf=0.5, plan=None):
        self.plan = plan
        self.cams, self.min_conf, self.start_conf = cams, min_conf, start_conf
        self.tracks, self.time, self._next, self._close = [], None, 1, {}

    def _predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        one = np.kron([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]], np.eye(2))
        # Steps are correlated: a person turning keeps turning for about half a second.
        noise = {k: one * a ** 2 * max(1.0, 0.5 / dt) for k, a in ACCEL.items()}
        for t in self.tracks:
            if t.coast > SLOW_AFTER:
                t.x[2:] *= np.exp(-dt / SLOW_TAU)
            t.x, t.P = F @ t.x, F @ t.P @ F.T + noise[t.kind]

    def step(self, time, detections, ready=None):
        """detections: one list per camera of (kind, confidence, x0, y0, x1, y1) in pixels.
        ready: what prepare() made of them, when it was worked out before."""
        dt = 0.0 if self.time is None else time - self.time
        self.time = time = float(time)
        if dt > 0:
            self._predict(dt)
        for t in self.tracks:
            t.boxes = {}
        spare, seats = [], self._seats() if RIDE else {}
        for ci, kind, conf, boxes, pts, cov, cov2 in ready or prepare(self.cams, detections, self.min_conf):
            free = self._match(ci, kind, boxes, pts, cov2, time)
            spare += [(kind, ci, pts.xy2[j, 0] if START_LOW else pts.xy[j], cov[j], boxes[j]) for j in free
                      if conf[j] >= self.start_conf and pts.trusted[j] and not (kind == "person" and (aboard(boxes[j], detections[ci]) or seated(boxes[j], seats.get(ci, ()))))]
        riders = self._riders(detections) if RIDE and any(t.kind == "person" and not t.boxes and time - t.born < YOUNG for t in self.tracks) else ()
        for t in self.tracks if RIDE else ():
            if t.kind != "person": continue
            if t.boxes:                                          # the clock runs in a moving truck's seat, waits in a standing one's, and falls fast outside
                sits = [seated(b, seats.get(ci, ()), m) for m in (True, False) for ci, b in t.boxes.items()]; n = len(t.boxes)
                t.ride = t.ride + dt if all(sits[:n]) else t.ride if all(sits[n:]) else max(0.0, t.ride - FALL * dt)
            elif len(riders) and time - t.born < YOUNG and np.hypot(*(riders - t.xy).T).min() < SAME: t.ride += dt
        self._start(spare, time)
        self._tidy(time, dt, [[r[2:6] for r in rows] for rows in detections])
        return [t for t in self.tracks if t.confirmed]

    def _riders(self, detections):
        """Where the boxes taken for drivers (inside a boxed truck, so never matched) would put a person on the floor."""
        out = []
        for cam, rows in zip(self.cams, detections):
            kept = without_drivers(rows); gone = [r[2:6] for r in rows if r[0] == "person" and r[1] >= self.min_conf and r not in kept] if len(kept) < len(rows) else ()
            if len(gone): out.append(fp.locate(cam, np.array(gone, float), KINDS["person"]).xy2.reshape(-1, 2))
        return np.concatenate(out) if out else np.zeros((0, 2))

    def _seats(self):
        """Where the driver of each known truck would show in each camera, boxed there or not: camera -> rows of
        (truck moves, left, right, highest and lowest top, highest and lowest bottom) in pixels."""
        trucks = [(t.xy, t.speed > 0.5) for t in self.tracks if t.kind == "forklift" and t.confirmed]
        out = {ci: [] for ci in range(len(self.cams))} if trucks else {}
        for xy, moving in trucks:
            for ci, cam in enumerate(self.cams):
                (low0, low1), (top0, top1) = SEAT
                uv, z = cam.project(np.array([[*xy, h] for h in (top1, top0, low1, low0)]))
                if (z <= 0.5).any(): continue
                half = SIDE * cam.K[0, 0] / z.mean()
                u = uv[:, 0].mean(); out[ci].append((moving, u - half, u + half, *uv[:, 1]))
        return out

    def _match(self, ci, kind, boxes, pts, cov2, time):
        tracks = [t for t in self.tracks if t.kind == kind]
        if not tracks:
            return range(len(boxes))
        X, P = np.array([t.x[:2] for t in tracks]), np.array([t.P[:2, :2] for t in tracks])
        d = pts.xy2[None] - X[:, None, None]                            # tracks, boxes, readings, 2
        S = P[:, None, None] + cov2[None]
        a, b, c = S[..., 0, 0], S[..., 0, 1], S[..., 1, 1]              # 2 x 2, so solved by hand
        det = a * c - b * b
        m = (c * d[..., 0] ** 2 - 2 * b * d[..., 0] * d[..., 1] + a * d[..., 1] ** 2) / det
        cost = m + np.log(det) + pts.log2[None] + np.array([0 if t.confirmed else 3 for t in tracks])[:, None, None]
        cost[(m > GATE) | (np.hypot(d[..., 0], d[..., 1]) > 4.0)] = 1e6
        reading, cost = cost.argmin(2), cost.min(2)
        used = set()
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] >= 1e6:
                continue
            t, k = tracks[i], reading[i, j]
            xy, R = pts.xy2[j, k], cov2[j, k]
            if HEADING and kind == "forklift" and np.isfinite(t.yaw):
                one = fp.locate(self.cams[ci], boxes[j:j + 1], KINDS[kind], t.yaw)   # a truck is longer than wide
                xy, R = one.xy2[0, k], one.cov2()[0, k]
            if k:
                R = R * STICKY
            K = t.P[:, :2] @ inv2(t.P[:2, :2] + R)
            t.x = t.x + K @ (xy - t.x[:2])
            t.P = t.P - K @ t.P[:2]
            t.P = (t.P + t.P.T) / 2
            speed = np.hypot(*t.x[2:])
            if speed > TOP_SPEED[kind]:
                t.x[2:] *= TOP_SPEED[kind] / speed
            t.hits += int(t.seen < time)                     # one hit a step, however many cameras
            t.seen, t.cams = time, t.cams | {ci}
            t.boxes[ci] = boxes[j]
            used.add(j)
        return [j for j in range(len(boxes)) if j not in used]

    def _start(self, spare, time):
        """New tracks from unmatched boxes; the same object in two cameras starts one."""
        taken, trucks = [], [t for t in self.tracks if t.kind == "forklift" and t.confirmed]
        for kind, ci, xy, cov, box in sorted(spare, key=lambda s: np.trace(s[3])):
            if any(np.hypot(*(t.xy - xy)) < CLEAR[kind] and (kind == "person" or ci not in t.boxes) for t in trucks):
                continue
            twin = next((t for t in taken if t.kind == kind and ci not in t.boxes
                         and np.hypot(*(t.xy - xy)) < 1.5 * MERGE[kind]), None)
            if twin:
                twin.boxes[ci] = box
                twin.cams |= {ci}
                continue
            P = np.eye(4) * (1.0 if kind == "person" else 1.5) ** 2
            P[:2, :2] = cov
            t = Track(self._next, kind, np.r_[xy, 0, 0], P, time, time, cams=frozenset({ci}), boxes={ci: box})
            self._next += 1
            self.tracks.append(t)
            taken.append(t)

    def _in_view(self, t, boxes):
        """Should some camera see this track now: in frame, in reach, no rack or nearer box before it?"""
        k = KINDS[t.kind]
        for ci, cam in enumerate(self.cams):
            away = np.hypot(*(t.xy - cam.centre[:2]))
            if away > REACH - 3:
                continue
            uv, z = cam.project(np.array([[*t.xy, 0.1], [*t.xy, max(k.heights)]]))
            half = 0.25 * abs(uv[0, 1] - uv[1, 1])
            if (z <= 0).any() or uv[:, 0].min() < half or uv[:, 0].max() > cam.size[0] - half \
                    or uv[1, 1] < 0 or uv[0, 1] > cam.size[1]:
                continue
            if self.plan is not None and not self.plan.clear(cam.centre[None, :2], t.xy[None], cam.centre[2], 0.3)[0]:
                continue
            u, v = uv[:, 0].mean(), uv[:, 1].mean()
            if any(b[0] - half < u < b[2] + half and b[1] < v < b[3] + half for b in boxes[ci]):
                continue
            return True
        return False

    def _tidy(self, time, dt, boxes):
        for t in self.tracks:
            t.age, t.coast = time - t.born, time - t.seen
            if UNSEEN < COAST:
                t.missed = t.missed + dt if t.coast > 0 and self._in_view(t, boxes) else 0.0 if t.coast == 0 else t.missed
            v = t.x[2:]
            moving = t.speed > (0.35 if t.kind == "person" else 0.25)
            t.still = 0.0 if moving else t.still + dt
            if moving:
                yaw = float(np.arctan2(v[1], v[0]))
                if np.isfinite(t.yaw) and dt > 0:
                    rate = ((yaw - t.yaw + np.pi) % (2 * np.pi) - np.pi) / dt
                    a = min(1.0, dt / 0.4)
                    t.turn += a * (float(np.clip(rate, -1.5, 1.5)) - t.turn)
                t.yaw = yaw
            else:
                t.turn *= max(0.0, 1 - dt / 0.4)
        # Two tracks on the same spot for half a second are one object.
        order = sorted(self.tracks, key=lambda t: (not t.confirmed, t.born))
        gone, now = set(), {}
        for kind, reach in MERGE.items():
            same = [t for t in order if t.kind == kind]
            if len(same) < 2:
                continue
            X = np.array([t.x[:2] for t in same])
            d = np.hypot(*(X[:, None] - X[None]).transpose(2, 0, 1))
            for i, j in zip(*np.nonzero(np.triu(d < reach, 1))):
                a, b = same[i], same[j]
                if a.id in gone or b.id in gone or set(a.boxes) & set(b.boxes):
                    continue
                now[a.id, b.id] = self._close.get((a.id, b.id), 0.0) + dt
                if now[a.id, b.id] > 0.5:
                    gone.add(b.id)
        self._close = now
        self.tracks = [t for t in self.tracks if t.id not in gone and t.missed < UNSEEN and not (RIDE and t.ride >= RIDE)
                       and time - t.seen <= (COAST if t.confirmed else 0.35)]


def aboard(box, rows):
    """Is this person on a truck in the same picture? Someone behind the truck looks the same, so such a box may
    still feed a track that began elsewhere; it only starts none."""
    for kind, _, x0, y0, x1, y1 in (r[:6] for r in rows):
        if kind == "forklift" and box[3] < y1 - ABOARD * (y1 - y0):
            w, h = min(box[2], x1) - max(box[0], x0), min(box[3], y1) - max(box[1], y0)
            if w > 0 and h > 0 and w * h > 0.85 * (box[2] - box[0]) * (box[3] - box[1]):
                return True
    return False


def seated(box, seats, moving=False):
    """Does this person's box sit where the driver of a known truck (moving: of one that moves) would be? Somebody close
    behind the truck can look the same for a moment, but does not stay in the seat of a truck that drives."""
    u = (box[0] + box[2]) / 2
    return any(l < u < r and a <= box[1] <= b and c <= box[3] <= d for m, l, r, a, b, c, d in seats if m or not moving)


def inv2(M):
    (a, b), (c, d) = M.tolist()
    return np.array([[d, -b], [-c, a]]) / (a * d - b * c)
