"""Draw every crossing (PET under 3 s) of a scene on its map, with camera positions.
    plot_encounters.py <scene folder> <out.png>"""
import csv, json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twin.geometry import load_cameras
scene, out = Path(sys.argv[1]).expanduser(), sys.argv[2]
s0 = json.loads((scene / "calibration.json").read_text())["sensors"][0]
k, t = s0["scaleFactor"], s0["translationToGlobalCoordinates"]
img = cv2.imread(str(scene / "map.png")); H = img.shape[0]; Z = 3
img = cv2.resize(img, None, fx=Z, fy=Z)
px = lambda x, y: (int((x + t["x"]) * k * Z), int((H - (y + t["y"]) * k) * Z))
g = dict(np.load(scene / "gt.npz"))
for c in load_cameras(scene):
    p = px(*c.centre[:2]); look = c.Rt[2, :2] / np.hypot(*c.Rt[2, :2]) * 4
    cv2.arrowedLine(img, p, px(*(c.centre[:2] + look)), (255, 200, 0), 5); cv2.putText(img, c.id[-2:], p, 0, 1.3, (255, 200, 0), 4)
for i, r in enumerate(csv.DictReader(open(f"results/truth/{scene.name}.csv"))):
    if float(r["pet"]) < 3 and float(r["v_person"] or 0) > .3:
        f = int(r["frame"])
        for o, col in ((int(r["forklift"]), (60, 60, 255)), (int(r["person"]), (80, 255, 80))):
            m = (g["oid"] == o) & (abs(g["frame"] - f) < 150)
            cv2.polylines(img, [np.array([px(*q[:2]) for q in g["loc"][m]])], False, col, 3)
        cv2.putText(img, str(i), px(float(r["x"]), float(r["y"])), 0, 1.1, (0, 255, 255), 3)
x0, y0, x1, y1 = 400 * Z, 480 * Z, 1390 * Z, 1040 * Z
cv2.imwrite(out, cv2.resize(img[y0:y1, x0:x1], None, fx=.62, fy=.62, interpolation=cv2.INTER_AREA))
