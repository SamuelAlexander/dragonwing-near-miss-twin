"""Check the truth's conventions on one scene: yaw against motion, box size order, projection."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twin.geometry import load_cameras
scene = Path(sys.argv[1]).expanduser(); g = np.load(scene / "gt.npz"); cams = load_cameras(scene)
print(g["classes"], "frames", g["frame"].min(), g["frame"].max())
for c in cams: print(c.id, "centre", c.centre.round(2), "f", c.K[0, 0].round(0), c.K[1, 1].round(0))
for oid in np.unique(g["oid"]):
    m = g["oid"] == oid; k = g["classes"][g["cls"][m][0]]; loc = g["loc"][m]; rot = g["rot"][m]
    v = (loc[15:, :2] - loc[:-15, :2]) * 2; sp = np.hypot(*v.T); mv = sp > 0.4
    head = np.arctan2(v[:, 1], v[:, 0])[mv]; yaw = rot[15:, 2][mv]
    d = np.degrees((head - yaw + np.pi) % (2 * np.pi) - np.pi)
    print(oid, k, "dim", g["dim"][m][0].round(2), "z", loc[:, 2].mean().round(2), "moving %.0f%%" % (100 * mv.mean()),
          "max %.1f m/s" % np.percentile(sp, 99), "heading-yaw deg pcts", np.percentile(d, [10, 50, 90]).round(0) if mv.any() else "-",
          "rot", rot[0].round(2), "x", loc[:, 0].min().round(1), loc[:, 0].max().round(1), "y", loc[:, 1].min().round(1), loc[:, 1].max().round(1))
