"""Floor error when the 2D boxes are the truth's own: how good can the geometry be?
    gate2_oracle.py <scene folder>...
Objects within 25 m of the camera, box taller than 40 px, every 15th frame; 2 % box jitter."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twin.geometry import load_cameras
from twin import floorpoint as fp

def scene_errors(path):
    scene = Path(path).expanduser(); g = dict(np.load(scene / "gt.npz")); cams = load_cameras(scene)
    use = g["frame"] % 15 == 0; cls, loc, dim, rot, box = (g[k][use] for k in ("cls", "loc", "dim", "rot", "box"))
    names, out, rng = list(g["classes"]), {}, np.random.default_rng(0)
    for ci, cam in enumerate(cams):
        for name, kind in (("Person", fp.PERSON), ("Forklift", fp.FORKLIFT)):
            if name not in names: continue
            m = (cls == names.index(name)) & ~np.isnan(box[:, ci, 0]); b, t = box[m, ci].astype(float), loc[m, :2].astype(float)
            ok = (b[:, 3] - b[:, 1] > 40) & (np.hypot(*(t - cam.centre[:2]).T) < 25)
            b, t, yaw, d = b[ok], t[ok], rot[m][ok][:, 2] + np.pi / 2, dim[m][ok]
            if not len(b): continue
            b = b + rng.normal(0, .02, b.shape) * (b[:, 3] - b[:, 1])[:, None]
            err = lambda xy: np.hypot(*(xy - t).T)
            put = lambda k, e: out.setdefault((name, k), []).append(e)
            put("bottom centre, every box", err(fp.bottom_centre(cam, b)))
            xy, sig, _, _, ok = fp.locate(cam, b, kind); e = err(xy)
            put("located, every box", e); put("located, trusted", e[ok]); put("located, untrusted", e[~ok])
            put("bottom centre, trusted", err(fp.bottom_centre(cam, b))[ok]); put("~within 2 sigma, trusted", (e < 2 * sig)[ok]); put("~within 2 sigma, untrusted", (e < 2 * sig)[~ok])
            if name == "Forklift":
                q = fp.locate(cam, b, kind, yaw); xy, ok2 = q.xy, q.trusted; put("located with heading, trusted", err(xy)[ok2])
    return {k: np.concatenate(v) for k, v in out.items()}

if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool: parts = list(pool.map(scene_errors, sys.argv[1:]))
    for k in sorted({k for p in parts for k in p}):
        v = np.concatenate([p[k] for p in parts if k in p])
        if k[1][0] == "~": print(f"{k[0]:9} {k[1][1:]:32} n {len(v):6}  {v.mean():.0%}")
        else: print(f"{k[0]:9} {k[1]:32} n {len(v):6}  median {np.median(v):.2f} m  p90 {np.percentile(v, 90):.2f}  under 0.5 m {np.mean(v < .5):.0%}")
