"""One frame of boxes from every camera, cleaned and placed on the floor, before any tracking."""
import numpy as np

from . import floorpoint as fp

KINDS = {"person": fp.PERSON, "forklift": fp.FORKLIFT}
REACH = 30.0                  # metres from a camera; farther boxes say too little about depth


def prepare(cams, detections, min_conf):
    """List of (camera index, kind, confidences, boxes, Points, covariances, covariances
    of both readings), in-reach boxes only."""
    out = []
    for ci, rows in enumerate(detections):
        rows = [r for r in without_drivers(rows) if r[1] >= min_conf]
        for kind in KINDS:
            mine = [r for r in rows if r[0] == kind]
            if not mine:
                continue
            boxes = np.array([r[2:6] for r in mine], float)
            pts = fp.locate(cams[ci], boxes, KINDS[kind])
            ok = np.hypot(*(pts.xy - cams[ci].centre[:2]).T) < REACH
            if ok.any():
                pts = type(pts)(*(v[ok] for v in pts))
                out.append((ci, kind, np.array([r[1] for r in mine])[ok], boxes[ok], pts, pts.cov(), pts.cov2()))
    return out


def prepare_all(cams, steps, min_conf):
    """prepare() for many frames at once: the same answers, far fewer calls."""
    out, bags = [[] for _ in steps], {}
    for s, detections in enumerate(steps):
        for ci, rows in enumerate(detections):
            for r in without_drivers(rows):
                if r[1] >= min_conf and r[0] in KINDS:
                    bags.setdefault((ci, r[0]), []).append((s, *r[1:6]))
    for (ci, kind), rows in sorted(bags.items(), key=lambda b: (b[0][0], list(KINDS).index(b[0][1]))):
        rows = np.array(rows, float)
        pts = fp.locate(cams[ci], rows[:, 2:], KINDS[kind])
        ok = np.flatnonzero(np.hypot(*(pts.xy - cams[ci].centre[:2]).T) < REACH)
        cov, cov2, step = pts.cov(), pts.cov2(), rows[ok, 0].astype(int)
        for part in np.split(ok, np.flatnonzero(np.diff(step)) + 1) if len(ok) else []:
            out[int(rows[part[0], 0])].append((ci, kind, rows[part, 1], rows[part, 2:], type(pts)(*(v[part] for v in pts)), cov[part], cov2[part]))
    return out


def without_drivers(rows):
    """Drop a person who sits inside a forklift's box: that is its driver."""
    trucks = [r for r in rows if r[0] == "forklift"]
    if not trucks:
        return rows
    keep = []
    for r in rows:
        if r[0] == "person":
            x0, y0, x1, y1 = r[2:6]
            area = max((x1 - x0) * (y1 - y0), 1e-6)
            inside = any(
                max(0, min(x1, t[4]) - max(x0, t[2])) * max(0, min(y1, t[5]) - max(y0, t[3])) > 0.8 * area
                and y1 < t[5] - 0.12 * (t[5] - t[3]) for t in trucks)
            if inside:
                continue
        keep.append(r)
    return keep
