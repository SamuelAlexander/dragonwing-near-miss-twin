"""Solid models for the 3D view, built in code: a forklift, a walking mannequin and rack bays.

    python src/twin/models3d.py        # rebuild src/twin/models3d.npz (about 20 s)

Axes: x forward, y left, z up, metres, origin on the floor. The truck and the person are meshes, cached in
the .npz. Racks are lists of boxes (rack_boxes), drawn as instances of one cube.
"""
from pathlib import Path

import numpy as np

CACHE = Path(__file__).with_name("models3d.npz")
PHASES = 24                     # walk phases; the second half cycle is the first one mirrored
HEIGHT = 1.72

# Material numbers, the index into a look's palette
(PAINT, FRAME, TYRE, SEAT, STEEL, HUB, BODY, VEST, BAND, CARTON, CRATE, PALLET, UPRIGHT, BEAM, DECK,
 GUARD, CORE) = range(17)


# ---------------------------------------------------------------- mesh parts
def _ring(w, h, r, k=3):
    """A rounded rectangle, counter-clockwise, half sizes w and h, 4 (k + 1) points."""
    r = min(r, w * 0.999, h * 0.999)
    a = np.linspace(0, np.pi / 2, k + 1)
    out = []
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        t = a + i * np.pi / 2
        out.append(np.c_[sx * (w - r) + r * np.cos(t), sy * (h - r) + r * np.sin(t)])
    return np.concatenate(out)


def _skin(rings, closed=False):
    """Faces between rings of equal length (n_rings, m, 3), with fans on both ends."""
    n, m = rings.shape[:2]
    v = rings.reshape(-1, 3)
    f = []
    for i in range(n if closed else n - 1):
        a = i * m + np.arange(m)
        b = ((i + 1) % n) * m + np.arange(m)
        a1, b1 = np.roll(a, -1), np.roll(b, -1)
        f += [np.c_[a, a1, b1], np.c_[a, b1, b]]
    if not closed:
        v = np.r_[v, rings[0].mean(0)[None], rings[-1].mean(0)[None]]
        a = np.arange(m)
        f += [np.c_[np.roll(a, -1), a, np.full(m, n * m)],
              np.c_[a + (n - 1) * m, np.roll(a, -1) + (n - 1) * m, np.full(m, n * m + 1)]]
    return v, np.concatenate(f)


def _outward(v, f):
    """Flip the faces if the closed mesh is inside out."""
    p = v[f]
    volume = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()
    return (v, f) if volume > 0 else (v, f[:, ::-1])


def loft(stations, bevel=0.02, corner=0.03):
    """A body along x. stations: (x, half width, z bottom, z top); both ends get a rounded edge."""
    s = np.array(stations, float)
    ends = [(0.0, 1.0), (0.29, 0.29), (1.0, 0.0)]
    rows = []
    for back, inset in ends:
        rows.append(np.r_[s[0, 0] + back * bevel, s[0, 1] - inset * bevel, s[0, 2] + inset * bevel,
                          s[0, 3] - inset * bevel])
    rows += list(s[1:-1])
    for back, inset in ends[::-1]:
        rows.append(np.r_[s[-1, 0] - back * bevel, s[-1, 1] - inset * bevel, s[-1, 2] + inset * bevel,
                          s[-1, 3] - inset * bevel])
    rings = []
    for x, hw, z0, z1 in rows:
        yz = _ring(hw, (z1 - z0) / 2, corner)
        rings.append(np.c_[np.full(len(yz), x), yz[:, 0], yz[:, 1] + (z0 + z1) / 2])
    return _outward(*_skin(np.array(rings)))


def box(x0, x1, y0, y1, z0, z1, bevel=0.012):
    w = (y1 - y0) / 2
    return moved(loft([(x0, w, z0, z1), (x1, w, z0, z1)], bevel, bevel * 1.2), 0, (y0 + y1) / 2, 0)


def moved(mesh, x, y, z):
    return mesh[0] + [x, y, z], mesh[1]


def sweep(path, width, thick, side=(0, 1, 0), corner=0.01, closed=False, k=2):
    """A bar of the given width (along side) and thickness along a path."""
    path = np.array(path, float)
    side = np.array(side, float)
    n = len(path)
    width, thick = np.broadcast_to(width, n), np.broadcast_to(thick, n)
    if closed:
        tangent = np.roll(path, -1, 0) - np.roll(path, 1, 0)
    else:
        tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.cross(tangent, side)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    across = np.cross(normal, tangent)
    rings = []
    for i in range(n):
        uv = _ring(width[i] / 2, thick[i] / 2, corner, k)
        rings.append(path[i] + uv[:, :1] * across[i] + uv[:, 1:] * normal[i])
    return _outward(*_skin(np.array(rings), closed))


def rounded_path(points, radius, k=5):
    """A polyline with its inner corners rounded."""
    p = np.array(points, float)
    out = [p[0]]
    for a, b, c in zip(p, p[1:], p[2:]):
        u, w = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        for t in np.linspace(0, 1, k):
            out.append((1 - t) ** 2 * (b + u * radius) + 2 * t * (1 - t) * b + t * t * (b + w * radius))
    return np.array(out + [p[-1]])


def wheel(x, y, radius, width, hub):
    """Tyre and hub, axle along y; the hub face sits on the outer side."""
    def lathe(profile, k):
        a = np.linspace(0, 2 * np.pi, k, endpoint=False)
        rings = np.array([np.c_[r * np.cos(a), np.full(k, t), r * np.sin(a)] for t, r in profile])
        return _outward(*_skin(rings))
    w = width / 2
    c = 0.025
    tyre = lathe([(-w, hub), (-w, radius - c), (-w + c * 0.4, radius - c * 0.3), (-w + c, radius),
                  (w - c, radius), (w - c * 0.4, radius - c * 0.3), (w, radius - c), (w, hub),
                  (w - 0.03, hub - 0.012)], 36)
    out = np.sign(y)
    disc = lathe([(-w + 0.01, hub - 0.005), (w - 0.035, hub - 0.005), (w - 0.03, hub - 0.02),
                  (w - 0.045, hub * 0.55), (w - 0.012, hub * 0.42), (w - 0.012, 0.01)], 24)
    parts = []
    for (v, f), m in ((tyre, TYRE), (disc, HUB)):
        v = v * [1, out, 1]
        parts.append((v + [x, y, radius], f if out > 0 else f[:, ::-1], m))
    return parts


def smooth_normals(v, f, crease=38):
    """Corner normals averaged over neighbouring faces up to the crease angle; returns a new mesh."""
    p = v[f]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(fn, axis=1)
    keep = area > 1e-10
    f, p, fn, area = f[keep], p[keep], fn[keep], area[keep]
    unit = fn / area[:, None]
    _, weld = np.unique(np.round(v / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.ravel()[f]
    faces_at = [[] for _ in range(weld.max() + 1)]
    for i, tri in enumerate(weld):
        for w in tri:
            faces_at[w].append(i)
    limit = np.cos(np.radians(crease))
    n = np.zeros((len(f), 3, 3))
    for i, tri in enumerate(weld):
        for j, w in enumerate(tri):
            near = np.array(faces_at[w])
            near = near[unit[near] @ unit[i] > limit]
            n[i, j] = fn[near].sum(0)
    n = n.reshape(-1, 3)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    key = np.round(np.c_[p.reshape(-1, 3) * 1e4, n * 100]).astype(np.int64)
    _, first, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return p.reshape(-1, 3)[first], n[first], index.reshape(-1, 3)


# ---------------------------------------------------------------- the forklift
def forklift():
    """A counterbalance truck: body 1.9 m (x from -0.95 to 0.95), 1.15 m wide, guard at 2.1 m, plus forks."""
    parts = []

    def add(mesh, mat):
        parts.append((*mesh, mat))

    def both(make, mat):
        for s in (1, -1):
            add(make(s), mat)

    # counterweight: round at the back, an arch over the steered wheels
    xs = np.r_[np.linspace(-0.95, -0.80, 7), np.linspace(-0.77, -0.44, 12)]
    rows = []
    for x in xs:
        d = max(0.0, (-0.80 - x) / 0.15)
        hw = 0.545 - 0.17 * (1 - np.sqrt(max(0, 1 - d * d)))
        arch = 0.24 + np.sqrt(max(0, 0.30 ** 2 - (x + 0.58) ** 2))
        top = 1.0 - 0.10 * d ** 2
        rows.append((x, hw, max(0.20 + 0.06 * d, arch if abs(x + 0.58) < 0.30 else 0), top))
    add(loft(rows, 0.025, 0.05), PAINT)
    add(loft([(-0.43, 0.50, 0.30, 0.875), (0.06, 0.50, 0.30, 0.875)], 0.02, 0.04), PAINT)      # hood
    add(loft([(-0.90, 0.33, 0.16, 0.60), (0.70, 0.33, 0.16, 0.36)], 0.02, 0.02), FRAME)        # chassis
    add(loft([(0.04, 0.50, 0.20, 0.40), (0.30, 0.50, 0.20, 0.40)], 0.012, 0.015), FRAME)       # step
    add(loft([(0.05, 0.345, 0.30, 0.53), (0.70, 0.345, 0.30, 0.53)], 0.012, 0.015), FRAME)     # floor plate
    add(loft([(0.47, 0.50, 0.66, 0.90), (0.53, 0.50, 0.62, 1.00), (0.63, 0.50, 0.62, 1.00)], 0.02, 0.03), PAINT)
    add(loft([(0.50, 0.345, 0.40, 0.80), (0.63, 0.345, 0.40, 0.80)], 0.01, 0.01), FRAME)       # cowl foot

    arc = np.radians(np.linspace(8, 168, 17))
    both(lambda s: sweep(np.c_[0.52 + 0.355 * np.cos(arc), np.full(17, s * 0.462), 0.305 + 0.355 * np.sin(arc)],
                         0.225, 0.028, corner=0.008), PAINT)                                   # front wings
    for s in (1, -1):
        parts.extend(wheel(0.52, s * 0.465, 0.305, 0.21, 0.165))
        parts.extend(wheel(-0.58, s * 0.43, 0.24, 0.17, 0.125))

    # seat
    add(box(-0.36, 0.06, -0.24, 0.24, 0.87, 0.94), FRAME)
    add(loft([(-0.36, 0.22, 0.93, 1.04), (-0.10, 0.245, 0.93, 1.035), (0.10, 0.225, 0.93, 1.06)], 0.035, 0.045), SEAT)
    v, f = loft([(0.0, 0.20, -0.06, 0.055), (0.22, 0.24, -0.05, 0.05), (0.50, 0.19, -0.04, 0.045)], 0.035, 0.045)
    a = np.radians(101)
    turn = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    add((v @ turn.T + [-0.33, 0, 1.02], f), SEAT)
    both(lambda s: moved(loft([(-0.30, 0.03, 1.17, 1.215), (-0.04, 0.03, 1.17, 1.215)], 0.015, 0.02),
                         0, s * 0.27, 0), SEAT)                                                # arm rests

    # steering column and wheel
    centre = np.array([0.27, 0.0, 1.20])
    axis = np.array([-0.55, 0, 0.835])
    add(sweep([[0.52, 0, 0.86], centre - axis * 0.02], 0.07, 0.07, corner=0.03), FRAME)
    u, w = np.array([0, 1.0, 0]), np.cross(axis, [0, 1.0, 0])
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)[:, None]
    ring = centre + 0.165 * (np.cos(t) * u + np.sin(t) * w)
    rings = []
    for p in ring:
        out = (p - centre) / 0.165
        b = np.linspace(0, 2 * np.pi, 8, endpoint=False)[:, None]
        rings.append(p + 0.014 * (np.cos(b) * out + np.sin(b) * axis))
    add(_outward(*_skin(np.array(rings), True)), SEAT)
    for q in (0.5, 2.64, 4.71):
        add(sweep([centre, centre + 0.16 * (np.cos(q) * u + np.sin(q) * w)], 0.03, 0.012, side=axis, corner=0.005), FRAME)
    add(sweep([centre - axis * 0.02, centre + axis * 0.012], 0.08, 0.08, corner=0.035), SEAT)

    # overhead guard: two bent side frames, cross rails and bars along the truck
    both(lambda s: sweep(rounded_path([[0.56, s * 0.500, 0.98], [0.47, s * 0.495, 2.065], [-0.56, s * 0.495, 2.065],
                                       [-0.66, s * 0.500, 0.97]], 0.09, 8), 0.042, 0.058, corner=0.012), FRAME)
    for x in (0.42, -0.53):
        add(box(x - 0.03, x + 0.03, -0.49, 0.49, 2.035, 2.095), FRAME)
    for y in np.linspace(-0.39, 0.39, 7):
        add(box(-0.51, 0.40, y - 0.009, y + 0.009, 2.05, 2.09, 0.004), FRAME)

    # mast, lift cylinders, carriage and load guard
    both(lambda s: box(0.745, 0.865, min(s * 0.345, s * 0.295), max(s * 0.345, s * 0.295), 0.09, 2.07, 0.008), FRAME)
    both(lambda s: box(0.765, 0.875, min(s * 0.29, s * 0.255), max(s * 0.29, s * 0.255), 0.12, 2.02, 0.008), STEEL)
    for z, x0 in ((2.0, 0.745), (1.02, 0.735), (0.32, 0.735)):
        add(box(x0, x0 + 0.05, -0.33, 0.33, z, z + 0.06, 0.008), FRAME)
    both(lambda s: sweep([[0.722, s * 0.312, 0.2], [0.722, s * 0.312, 1.94]], 0.042, 0.042, corner=0.02), STEEL)
    both(lambda s: sweep([[0.60, s * 0.31, 0.50], [0.75, s * 0.31, 0.92]], 0.06, 0.06, corner=0.028), STEEL)
    for z in (0.20, 0.62):
        add(box(0.88, 0.925, -0.50, 0.50, z, z + 0.10, 0.008), FRAME)
    both(lambda s: box(0.875, 0.93, min(s * 0.30, s * 0.24), max(s * 0.30, s * 0.24), 0.20, 0.72, 0.008), FRAME)
    add(sweep(rounded_path([[0.905, -0.485, 0.70], [0.905, -0.485, 1.20], [0.905, 0.485, 1.20], [0.905, 0.485, 0.70]],
                           0.06), 0.035, 0.035, side=(1, 0, 0), corner=0.01), FRAME)
    for y in np.linspace(-0.32, 0.32, 5):
        add(box(0.895, 0.915, y - 0.01, y + 0.01, 0.70, 1.19, 0.004), FRAME)

    # forks
    path = np.r_[rounded_path([[0.952, 0, 0.74], [0.952, 0, 0.125], [1.25, 0, 0.12]], 0.07),
                 [[1.65, 0, 0.115], [1.93, 0, 0.112], [2.0, 0, 0.110]]]
    thick = np.r_[np.full(len(path) - 3, 0.042), 0.034, 0.018, 0.010]
    wide = np.r_[np.full(len(path) - 2, 0.115), 0.105, 0.06]
    both(lambda s: moved(sweep(path, wide, thick, corner=0.006), 0, s * 0.25, 0), STEEL)

    vs, fs, ms, base = [], [], [], 0
    for v, f, m in parts:
        vs.append(v), fs.append(f + base), ms.append(np.full(len(f), m))
        base += len(v)
    out = []
    for m in np.unique(np.concatenate(ms)):
        sel = np.concatenate(ms) == m
        v, n, f = smooth_normals(np.concatenate(vs), np.concatenate(fs)[sel])
        out.append((v, n, f, np.full(len(v), m)))
    base = np.cumsum([0] + [len(o[0]) for o in out])
    return {"v": np.concatenate([o[0] for o in out]), "n": np.concatenate([o[1] for o in out]),
            "f": np.concatenate([o[2] + b for o, b in zip(out, base)]), "mat": np.concatenate([o[3] for o in out])}


# ---------------------------------------------------------------- the mannequin, a signed distance field
def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def _limb(p, a, b, r0, r1):
    """A tapered capsule from a (radius r0) to b (radius r1)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1) - (r0 + (r1 - r0) * t)


def _ellipsoid(p, c, r):
    q = (p - np.asarray(c)) / np.asarray(r)
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / np.asarray(r), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


# Torso sections: z, half width, half depth, centre forward. Hips, waist, ribs, shoulders, neck.
_TORSO = np.array([
    [0.78, 0.120, 0.075, -0.006], [0.84, 0.158, 0.106, -0.010], [0.91, 0.171, 0.118, -0.012],
    [1.00, 0.158, 0.108, -0.002], [1.08, 0.147, 0.102, 0.005], [1.17, 0.153, 0.108, 0.003],
    [1.26, 0.164, 0.114, -0.004], [1.34, 0.168, 0.106, -0.012], [1.40, 0.140, 0.085, -0.018],
    [1.44, 0.090, 0.066, -0.018], [1.49, 0.055, 0.055, -0.010]])


def _torso_spline():
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(_TORSO[:, 0], _TORSO[:, 1:], extrapolate=False)


def person_field(p, pose):
    """Distance to the body, distance inside the vest (positive inside), and height on the torso."""
    lean, twist, hips = np.radians(pose["lean"]), np.radians(pose["twist"]), np.radians(pose["pelvis"])
    lift = pose["lift"]                                       # the pelvis moves with the walk
    q = p - [0, 0, lift]
    # undo the forward lean about the hips, then the twist, which grows from the pelvis to the shoulders
    z = q[..., 2] - 0.90
    c, s = np.cos(lean), np.sin(lean)
    t = np.stack([q[..., 0] * c - z * s, q[..., 1], q[..., 0] * s + z * c + 0.90], -1)
    a = hips + (twist - hips) * np.clip((t[..., 2] - 0.95) / 0.35, 0, 1)
    c, s = np.cos(a), np.sin(a)
    t = np.stack([t[..., 0] * c + t[..., 1] * s, -t[..., 0] * s + t[..., 1] * c, t[..., 2]], -1)

    half = _torso_spline()(np.clip(t[..., 2], 0.78, 1.49))
    x, y = t[..., 0] - half[..., 2], t[..., 1]
    r = np.sqrt((y / half[..., 0]) ** 2 + (x / half[..., 1]) ** 2) + 1e-9
    g = np.sqrt((y / half[..., 0] ** 2) ** 2 + (x / half[..., 1] ** 2) ** 2) / r + 1e-9
    side = (r - 1) / g
    over = np.maximum(t[..., 2] - 1.49, 0.80 - t[..., 2])
    torso = np.where(over > 0, np.hypot(np.maximum(side, 0), np.maximum(over, 0)), side)
    for sign in (1, -1):                                       # shoulder slope
        torso = _smin(torso, _limb(t, [-0.016, sign * 0.045, 1.445], [-0.014, sign * 0.172, 1.395], 0.045, 0.050), 0.04)

    neck = _limb(t, [-0.012, 0, 1.42], [0.006, 0, 1.54], 0.057, 0.053)
    head = _smin(_ellipsoid(t, [0.012, 0, 1.628], [0.097, 0.076, 0.094]),
                 _ellipsoid(t, [0.034, 0, 1.566], [0.063, 0.054, 0.068]), 0.045)
    upper = _smin(_smin(torso, neck, 0.035), head, 0.022)

    def world(j):                                              # a joint on the torso, posed
        x, y, z = j
        c, s = np.cos(twist), np.sin(twist)
        x, y = x * c - y * s, x * s + y * c
        c, s = np.cos(lean), np.sin(lean)
        return np.array([x * c + (z - 0.9) * s, y, -x * s + (z - 0.9) * c + 0.9 + lift])

    arms = np.full(p.shape[:-1], 9.0)
    for sign, arm in ((1, pose["left_arm"]), (-1, pose["right_arm"])):
        shoulder = world([-0.012, sign * 0.186, 1.388])
        if "elbow" in arm:
            elbow, wrist = (np.array(arm[k]) * [1, sign, 1] for k in ("elbow", "wrist"))
        else:
            a, e = np.radians(arm["swing"]), np.radians(arm["bend"])
            d = np.array([np.sin(a), sign * 0.13, -np.cos(a)])
            elbow = shoulder + 0.295 * d / np.linalg.norm(d)
            d = np.array([np.sin(a + e), sign * -0.03, -np.cos(a + e)])
            wrist = elbow + 0.250 * d / np.linalg.norm(d)
        fore = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        d = _smin(_limb(p, shoulder, elbow, 0.053, 0.040), _limb(p, elbow, wrist, 0.040, 0.029), 0.010)
        palm = wrist + fore * 0.075 + [0.006, 0, 0]
        tips = wrist + fore * 0.145 + np.array([0.022, sign * -0.012, 0.004])
        flat = np.array([1, 1.5, 1])                          # hands are thinner from side to side
        hand = _smin(_limb(p * flat, wrist * flat, palm * flat, 0.031, 0.041),
                     _limb(p * flat, palm * flat, tips * flat, 0.040, 0.022), 0.02) / 1.25
        thumb = _limb(p, wrist + fore * 0.03 + [0.02, 0, 0], wrist + fore * 0.085 + [0.043, sign * -0.012, 0],
                      0.015, 0.011)
        d = _smin(d, _smin(hand, thumb, 0.012), 0.02)
        arms = np.minimum(arms, d)

    legs = np.full(p.shape[:-1], 9.0)
    for sign, leg in ((1, pose["left_leg"]), (-1, pose["right_leg"])):
        c, s = np.cos(hips), np.sin(hips)
        hip = np.array([-sign * 0.088 * s, sign * 0.088 * c, 0.895 + lift])
        a, k = np.radians(leg["hip"]), np.radians(leg["knee"])
        spread = sign * np.sin(np.radians(leg.get("spread", 0)))
        d = np.array([np.sin(a), spread, -np.cos(a)])
        knee = hip + 0.405 * d / np.linalg.norm(d)
        d = np.array([np.sin(a - k), spread * 0.3, -np.cos(a - k)])
        shin = d / np.linalg.norm(d)
        ankle = knee + 0.412 * shin
        d = _smin(_limb(p, hip, knee, 0.087, 0.059), _limb(p, knee, ankle, 0.058, 0.043), 0.012)   # trouser legs
        b = a - k + np.radians(leg["ankle"])                  # the foot's pitch, toes up positive
        fwd, up = np.array([np.cos(b), sign * 0.10, np.sin(b)]), np.array([-np.sin(b), 0, np.cos(b)])
        fwd /= np.linalg.norm(fwd)
        side_ = np.cross(up, fwd)
        o = p - ankle
        local = np.stack([o @ fwd, o @ side_, o @ up], -1)
        thin = np.array([1, 0.92, 1])
        foot = _smin(_limb(local * thin, [-0.042, 0, -0.040], [0.105, 0, -0.045], 0.040, 0.042),
                     _limb(local * thin, [0.105, 0, -0.050], [0.165, 0, -0.056], 0.042, 0.027), 0.02)
        foot = _smin(foot, _limb(local, [0, 0, 0], [0.07, 0, -0.035], 0.042, 0.036), 0.03)
        foot = -_smin(-foot, local[..., 2] + 0.078, 0.008)    # a flat sole
        legs = np.minimum(legs, _smin(d, foot, 0.02))

    blend = 0.012 + 0.035 * np.clip((p[..., 2] - lift - 1.2) / 0.12, 0, 1)
    body = _smin(_smin(upper, legs, 0.035), arms, blend)

    # the vest: hem to shoulder, a V at the front, open at the arms
    zt = t[..., 2]
    ay = np.abs(t[..., 1])
    vee = np.where(t[..., 0] > 0, (ay - (zt - 1.235) * 0.42) * 0.9, ay - 0.062 + (1.47 - zt) * 1.2)
    hole = np.where(zt > 1.18, 0.150 + 0.10 * np.clip((1.30 - zt) / 0.12, 0, 1) - ay, 0.2)
    vest = np.min([zt - 0.93, vee, hole, (arms - np.minimum(upper, legs)) * 0.7], 0)
    return body, vest, zt


def _curve(points):
    """A smooth closed curve through (phase, value) pairs."""
    from scipy.interpolate import CubicSpline
    p = np.array(points, float)
    return CubicSpline(np.r_[p[:, 0], 1.0], np.r_[p[:, 1], p[0, 1]], bc_type="periodic")


def walk_pose(phase):
    """Joint angles in degrees over one walk cycle; phase 0 is the left heel meeting the floor.
    The curves follow the usual sagittal gait plots: hip 25 to -12, knee 5, 16, 4, 58, ankle -4, 9, -15, 1."""
    hip = _curve([(0, 24), (0.12, 19), (0.30, 4), (0.50, -11), (0.62, -5), (0.75, 16), (0.87, 26)])
    knee = _curve([(0, 5), (0.13, 16), (0.38, 5), (0.50, 12), (0.60, 34), (0.72, 58), (0.86, 28), (0.96, 4)])
    ankle = _curve([(0, 0), (0.07, -5), (0.30, 6), (0.46, 9), (0.60, -15), (0.74, -2), (0.88, 2)])
    def leg(f):
        f %= 1
        return {"hip": float(hip(f)), "knee": max(2.0, float(knee(f))), "ankle": float(ankle(f)), "spread": -0.5}
    def arm(f):
        c = np.cos(2 * np.pi * f)
        return {"swing": -3 - 19 * c, "bend": 21 - 9 * c}
    turn = np.cos(2 * np.pi * phase)
    return {"left_leg": leg(phase), "right_leg": leg(phase + 0.5), "left_arm": arm(phase), "right_arm": arm(phase + 0.5),
            "lean": 2.5, "twist": 5 * turn, "pelvis": -4 * turn, "lift": 0.0}


STAND = {"left_leg": {"hip": 2, "knee": 4, "ankle": 2, "spread": 3}, "right_leg": {"hip": -1, "knee": 2, "ankle": 3, "spread": 3},
         "left_arm": {"swing": -1, "bend": 14}, "right_arm": {"swing": 2, "bend": 20},
         "lean": 1, "twist": 0, "pelvis": 0, "lift": 0.0}
SEATED = {"left_leg": {"hip": 76, "knee": 70, "ankle": -2, "spread": 6}, "right_leg": {"hip": 74, "knee": 62, "ankle": -8, "spread": 6},
          "left_arm": {"elbow": [0.12, 0.25, 1.36], "wrist": [0.33, 0.185, 1.245]},
          "right_arm": {"elbow": [0.12, 0.25, 1.36], "wrist": [0.33, 0.185, 1.245]},
          "lean": -5, "twist": 0, "pelvis": 0, "lift": 0.23, "x": -0.15}


def person(pose, cell):
    """Marching cubes over the field, vertices pulled onto the surface, normals from its gradient."""
    from skimage.measure import marching_cubes
    lo, hi = np.array([-0.62, -0.46, -0.12]), np.array([0.86, 0.46, 2.04])
    axes = [np.arange(a, b, cell) for a, b in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    v, f, _, _ = marching_cubes(person_field(grid, pose)[0], 0.0, spacing=(cell,) * 3)
    v += lo
    def grad(p, e=0.004):
        g = np.stack([person_field(p + d, pose)[0] - person_field(p - d, pose)[0] for d in np.eye(3) * e], -1)
        return g / (2 * e)
    for _ in range(2):
        g = grad(v)
        v = v - person_field(v, pose)[0][:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 0.2)
    n = grad(v)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    _, vest, zt = person_field(v, pose)
    v, f = _outward(v, f)
    if "x" in pose:                                           # the driver stays at the height of the seat
        v[:, 0] += pose["x"]
    else:
        v[:, 2] -= v[:, 2].min()
    return {"v": v, "n": n, "f": f, "mat": np.full(len(v), BODY), "vest": vest, "zt": zt}


# ---------------------------------------------------------------- ambient occlusion, baked per vertex
def _occupancy(mesh, cell):
    """A voxel shell of the mesh, from points spread over its faces."""
    p = mesh["v"][mesh["f"]]
    size = np.max(np.linalg.norm(p - np.roll(p, 1, 1), axis=2), 1)
    pts = []
    for k in np.unique(np.minimum(64, np.ceil(size / cell * 1.3)).astype(int)):
        q = p[np.minimum(64, np.ceil(size / cell * 1.3)).astype(int) == k]
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
        keep = i + j <= k
        a, b = i[keep] / k, j[keep] / k
        pts.append((q[:, None, 0] * (1 - a - b)[None, :, None] + q[:, None, 1] * a[None, :, None]
                    + q[:, None, 2] * b[None, :, None]).reshape(-1, 3))
    pts = np.concatenate(pts)
    lo = pts.min(0) - 2 * cell
    shape = np.ceil((pts.max(0) - lo) / cell).astype(int) + 3
    grid = np.zeros(shape, bool)
    grid[tuple(((pts - lo) / cell).astype(int).T)] = True
    return grid, lo


def _open_sky(points, normals, grid, lo, cell, reach, rays=72, floor=0.5):
    """The share of the hemisphere over each point that is free, cosine weighted."""
    i = np.arange(rays) + 0.5
    z = 1 - 2 * i / rays
    a = np.pi * (1 + 5 ** 0.5) * i
    dirs = np.c_[np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z]
    steps = np.geomspace(cell * 1.2, reach, 14)
    total, free = np.zeros(len(points)), np.zeros(len(points))
    start = points + normals * cell * 1.3
    for d in dirs:
        w = np.maximum(normals @ d, 0)
        hit = np.zeros(len(points))
        for s in steps:
            q = start + d * s
            idx = ((q - lo) / cell).astype(int)
            ok = ((idx >= 0) & (idx < grid.shape)).all(1)
            blocked = np.zeros(len(points), bool)
            blocked[ok] = grid[tuple(idx[ok].T)]
            hit = np.maximum(hit, blocked * (1 - 0.6 * s / reach))
            hit = np.maximum(hit, (q[:, 2] < 0) * floor * (1 - s / reach))
        total += w
        free += w * (1 - hit)
    return free / np.maximum(total, 1e-6)


def _bake(mesh, cell, reach, pad):
    grid, lo = _occupancy(mesh, cell)
    ao = _open_sky(mesh["v"], mesh["n"], grid, lo, cell, reach)
    from scipy.spatial import cKDTree                          # voxels leave blotches: average over near vertices
    near = cKDTree(mesh["v"]).query_ball_point(mesh["v"], 3.5 * cell)
    mesh["ao"] = np.array([ao[k][mesh["n"][k] @ n > 0.6].mean() for k, n in zip(map(np.array, near), mesh["n"] * 1.0001)])
    # contact shadow on the floor, a 96 x 96 picture of a square of side pad
    s = (np.arange(96) + 0.5) / 96 * pad - pad / 2
    x, y = np.meshgrid(s, s)
    pts = np.c_[x.ravel() + mesh.get("cx", 0.0), y.ravel(), np.zeros(x.size)]
    mesh["blob"] = 1 - _open_sky(pts, np.tile([0, 0, 1.0], (len(pts), 1)), grid, lo, cell, reach * 1.6, floor=0).reshape(96, 96)
    return mesh


TRUCK_PAD, PERSON_PAD, TRUCK_CX = 5.0, 2.0, 0.5


def build(path=CACHE):
    """Make every mesh and write the cache."""
    meshes = {}
    truck = forklift()
    truck["cx"] = TRUCK_CX
    meshes["truck"] = _bake(truck, 0.022, 0.6, TRUCK_PAD)
    poses = {f"walk{i:02d}": walk_pose(i / PHASES) for i in range(PHASES // 2)}
    poses.update(stand=STAND, driver=SEATED)
    for name, pose in poses.items():
        near = _bake(person(pose, 0.021), 0.02, 0.35, PERSON_PAD)
        meshes[name] = near
        far = person(pose, 0.040)
        far["ao"], far["blob"] = np.ones(len(far["v"])), near["blob"]
        from scipy.spatial import cKDTree
        far["ao"] = near["ao"][cKDTree(near["v"]).query(far["v"])[1]]
        meshes[name + "_far"] = far
    out = {}
    for name, m in meshes.items():
        out[name + ".v"] = np.round(m["v"] * 1e4).astype(np.int16)
        out[name + ".n"] = np.round(m["n"] * 127).astype(np.int8)
        out[name + ".f"] = m["f"].astype(np.uint16)
        out[name + ".mat"] = m["mat"].astype(np.uint8)
        out[name + ".ao"] = np.round(np.clip(m["ao"], 0, 1) * 255).astype(np.uint8)
        if "vest" in m:
            out[name + ".vest"] = np.round(np.clip(m["vest"], -0.06, 0.06) * 2000).astype(np.int8)
            out[name + ".zt"] = np.round(np.clip(m["zt"], 0, 1.8) / 1.8 * 255).astype(np.uint8)
        if not name.endswith("_far"):
            out[name + ".blob"] = np.round(np.clip(m["blob"], 0, 1) * 255).astype(np.uint8)
    np.savez_compressed(path, **out)
    return path


def load(path=CACHE):
    """name -> {"vertices": float32 (n, 10) = position, normal, material, ao, vest, torso height, "faces", "blob"}.
    Walk phases 12 to 23 are phases 0 to 11 mirrored left to right."""
    if not Path(path).exists():
        build(path)
    z = np.load(path)
    names = sorted({k.split(".")[0] for k in z.files})
    out = {}
    for name in names:
        v = z[name + ".v"].astype(np.float32) / 1e4
        n = z[name + ".n"].astype(np.float32) / 127
        vest = z[name + ".vest"] / 2000 if name + ".vest" in z.files else np.full(len(v), -1.0)
        zt = z[name + ".zt"] / 255 * 1.8 if name + ".zt" in z.files else np.zeros(len(v))
        f = z[name + ".f"].astype(np.uint32)
        blob = z[name.replace("_far", "") + ".blob"]
        rest = np.c_[z[name + ".mat"], z[name + ".ao"] / 255, vest, zt]
        out[name] = {"vertices": np.c_[v, n, rest].astype(np.float32), "faces": f, "blob": blob}
        if name.startswith("walk"):
            m = np.array([1, -1, 1], np.float32)
            twin = f"walk{int(name[4:6]) + PHASES // 2:02d}" + name[6:]
            out[twin] = {"vertices": np.c_[v * m, n * m, rest].astype(np.float32), "faces": f[:, ::-1], "blob": blob[::-1]}
    return out


# ---------------------------------------------------------------- racks, as boxes
def rack_boxes(block, seed=0):
    """Boxes for one block of the plan: (n, 14) = centre 3, half size 3, x axis 3, y axis 3, material, tint.
    Long blocks over 2.5 m high become pallet racks; lower ones become pallets standing on the floor."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = block["rect"]
    height = float(block["height"])
    along_x = (x1 - x0) >= (y1 - y0)
    length, depth = (x1 - x0, y1 - y0) if along_x else (y1 - y0, x1 - x0)
    out = []

    def add(u0, u1, v0, v1, z0, z1, mat, tint=0.0, tilt=0.0):
        c, s = np.cos(tilt), np.sin(tilt)
        out.append([(u0 + u1) / 2, (v0 + v1) / 2, (z0 + z1) / 2, (u1 - u0) / 2, (v1 - v0) / 2, (z1 - z0) / 2,
                    1, 0, 0, 0, c, s, mat, tint])

    def pallet(u, v, w, d, z):
        """1.2 m pallet: a deck on three runners. Returns the height it adds."""
        t = rng.uniform(-1, 1)
        add(u, u + w, v, v + d, z + 0.105, z + 0.144, PALLET, t)
        for q in (0.0, 0.5, 1.0):
            a = u + q * (w - 0.10)
            add(a, a + 0.10, v + 0.01, v + d - 0.01, z, z + 0.106, PALLET, t - 0.3)
        return 0.144

    def load_on(u, v, w, d, z, room, full=False):
        """Goods on one pallet place, no higher than room."""
        kind = rng.choice(["crate", "grid", "mixed", "pallets", "none"], p=[0.27, 0.36, 0.27, 0.05, 0.05])
        if full:
            kind = "crate" if rng.random() < 0.5 else "grid"
        if kind == "none":
            return
        if kind == "pallets":
            for _ in range(min(5, int(room / 0.15))):
                z += pallet(u, v, w, d, z)
            return
        z += pallet(u, v, w, d, z)
        room -= 0.16
        if kind == "crate":
            h = room * rng.uniform(0.80, 0.97)
            n = 2 if rng.random() < 0.4 else 1
            for i in range(n):
                add(u + i * w / n + 0.012, u + (i + 1) * w / n - 0.012, v + 0.01, v + d - 0.01, z, z + h, CRATE, rng.uniform(-1, 1))
            return
        cols = int(rng.integers(2, 4))
        rows = int(rng.integers(2, 4))
        h = room * (rng.uniform(0.86, 0.98) if kind == "grid" else 0.95) / rows
        deep = 2 if rng.random() < 0.45 else 1
        for c in range(cols):
            top = rows if kind == "grid" else int(rng.integers(max(1, rows - 1), rows + 1))
            zz = z
            for r in range(top):
                hh = h if kind == "grid" else h * rng.uniform(0.72, 1.0)
                for q in range(deep):
                    j = rng.uniform(0.003, 0.009, 4)
                    add(u + c * w / cols + j[0], u + (c + 1) * w / cols - j[1], v + q * d / deep + j[2],
                        v + (q + 1) * d / deep - j[3], zz, zz + hh - 0.004, CARTON, rng.uniform(-1, 1))
                zz += hh

    if height <= 2.5:
        nu, nv = max(1, round(length / 1.35)), max(1, round(depth / 1.15))
        du, dv = length / nu, depth / nv
        for i in range(nu):
            for j in range(nv):
                load_on(i * du + 0.06, j * dv + 0.06, du - 0.12, dv - 0.12, 0, height * rng.uniform(0.8, 1.0), full=True)
    else:
        bays = max(1, round(length / 4.1))
        sides = 2 if depth > 1.6 else 1
        flue = 0.10 if sides == 2 else 0.0
        d = (depth - 0.10 - flue) / sides                     # 5 cm at the faces for the end guards
        edge = 0.06
        bay = (length - 2 * edge) / bays
        scale = height / 6.0
        shelf = np.array([0.30, 1.38, 2.50, 3.68, 4.86]) * scale
        post = 0.09
        for side in range(sides):
            v0 = 0.05 + side * (d + flue)
            for i in range(bays + 1):
                u = edge + i * bay - post / 2 + (post / 2 if i == 0 else -post / 2 if i == bays else 0)
                for v in (v0, v0 + d - 0.07):
                    add(u, u + post, v, v + 0.07, 0, height, UPRIGHT)
                    add(u - 0.02, u + post + 0.02, v - 0.012, v + 0.082, 0, 0.012, UPRIGHT)
                n = max(3, round(height / 0.95))
                for k in range(n):
                    a, b = 0.2 + k * (height - 0.4) / n, 0.2 + (k + 1) * (height - 0.4) / n
                    rise, run = (b - a), d - 0.14
                    tilt = np.arctan2(rise, run) * (1 if k % 2 else -1)
                    half = np.hypot(rise, run) / 2
                    mid = v0 + d / 2
                    add(u + 0.025, u + 0.06, mid - half, mid + half, (a + b) / 2 - 0.018, (a + b) / 2 + 0.018, UPRIGHT, 0, tilt)
            for i in range(bays):
                u0, u1 = edge + i * bay + post / 2, edge + (i + 1) * bay - post / 2
                if i == 0:
                    u0 += post / 2
                if i == bays - 1:
                    u1 -= post / 2
                for z in shelf:
                    for v in (v0 + 0.005, v0 + d - 0.055):
                        add(u0, u1, v, v + 0.05, z - 0.12, z, BEAM)
                    add(u0, u1, v0 + 0.055, v0 + d - 0.055, z - 0.045, z - 0.012, DECK)
                w = (u1 - u0 - 0.06) / 3
                for level, z in enumerate(shelf):
                    room = (shelf[level + 1] - 0.12 if level + 1 < len(shelf) else height) - z - 0.05
                    for k in range(3):
                        end = (i == 0 and k == 0) or (i == bays - 1 and k == 2)
                        load_on(u0 + 0.03 + k * w + 0.03, v0 + 0.03, w - 0.06, d - 0.06, z, room, full=end and level < 3)
        # what is behind the front row of goods stays dark and closed, as deep shelves are
        add(0.42, length - 0.42, 0.19, depth - 0.19, 0.02, shelf[-1] - 0.05, CORE)
        for u0, u1 in ((0.0, 0.035), (length - 0.035, length)):                              # end guards
            add(u0, u1, 0, depth, 0.0, 0.32, GUARD)
        for u0, u1 in ((0.0, 0.17), (length - 0.17, length)):
            for v in (0.0, depth - 0.035):
                add(u0, u1, v, v + 0.035, 0.0, 0.32, GUARD)

    b = np.array(out, np.float32)
    if not along_x:                                            # turn the block a quarter
        for k in (0, 6, 9):
            u, v = b[:, k].copy(), b[:, k + 1].copy()
            b[:, k], b[:, k + 1] = (depth - v if k == 0 else -v), u
    b[:, 0] += x0
    b[:, 1] += y0
    return b


if __name__ == "__main__":
    p = build()
    m = load()
    print(p, f"{p.stat().st_size / 1e6:.2f} MB")
    for k in ("truck", "walk00", "walk00_far", "stand", "driver"):
        print(k, len(m[k]["vertices"]), "vertices", len(m[k]["faces"]), "triangles")
