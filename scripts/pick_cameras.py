"""Which four cameras of a scene can place the most crossings on the floor, from 4 s before to 1 s after?
    pick_cameras.py <scene folder> [--write | --split]
    --write saves the choice to results/dev/cams_NNN.txt; --split deals out every camera in sets of four

A camera counts for an object at a moment when its box puts the object on the floor to within GOOD_M (one standard
deviation, from floorpoint.py) and within the tracker's reach. The choice uses the truth of the scene, so it says
where to hang cameras; it is made before any score of that scene, and never changed after."""
import csv, sys
from itertools import combinations
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).parent))
from twin.boxes import KINDS, REACH
from twin.floorpoint import locate
from twin.geometry import load_cameras
GOOD_M, TALL = 2.0, 30      # metres; pixels


def placed(g, cams, oid, kind, N):
    """(frames, cameras): True where that camera places the object well."""
    m = g["oid"] == oid; box, fr = g["box"][m].astype(float), g["frame"][m]; out = np.zeros((N, len(cams)), bool)
    for c, cam in enumerate(cams):
        ok = np.flatnonzero(np.nan_to_num(box[:, c, 3] - box[:, c, 1]) > TALL)
        if len(ok):
            p = locate(cam, box[ok, c], KINDS[kind])
            out[fr[ok], c] = (p.sigma < GOOD_M) & (np.hypot(*(p.xy - cam.centre[:2]).T) < REACH)
    return out


def main():
    scene = Path(sys.argv[1]).expanduser(); g = dict(np.load(scene / "gt.npz")); N = int(g["frame"].max()) + 1; cams = load_cameras(scene)
    rows = [r for r in csv.DictReader(open(ROOT / f"results/truth/{scene.name}.csv")) if float(r["pet"]) < 3 and float(r["v_person"] or 0) > .3 or float(r["gap"]) < 1.5]
    cache = {}; see = np.zeros((len(rows), 2, 150, len(cams)), bool)
    for i, r in enumerate(rows):
        w = np.clip(np.arange(int(r["frame"]) - 120, int(r["frame"]) + 30), 0, N - 1)
        for j, k in enumerate(("forklift", "person")):
            o = int(r[k])
            if o not in cache: cache[o] = placed(g, cams, o, k, N)
            see[i, j] = cache[o][w]
    best = []
    for combo in combinations(range(len(cams)), 4):
        share = see[..., combo].any(-1).mean(-1)                       # events, truck or person
        best.append((int((share > .7).all(1).sum()), round(float(share.min(1).mean()), 3), [cams[k].id[-2:] for k in combo]))
    best.sort(key=lambda b: (-b[0], -b[1])); print(scene.name, len(rows), "events; (placed over 70 % of the time, mean share, cameras)")
    old = ROOT / f"results/dev/cams_{scene.name[-3:]}.txt"
    if old.exists(): print("  now ", next(b for b in best if b[2] == sorted(old.read_text().strip().split(","))))
    for b in best[:3]: print("  best", b)
    for i, c in enumerate(cams):
        if c.id[-2:] in best[0][2]: print("   ", c.id[-2:], c.centre.round(1))
    if "--split" in sys.argv:                                           # every camera once, in sets of four, best set first
        left, sets = set(range(len(cams))), []
        while len(left) >= 4:
            names = {cams[k].id[-2:] for k in left}
            pick = next(b for b in best if set(b[2]) <= names); sets.append(pick); left -= {k for k in left if cams[k].id[-2:] in pick[2]}
        for b in sets: print("  set", b)
        (ROOT / f"results/dev/sets_{scene.name[-3:]}.txt").write_text("".join(",".join(b[2]) + "\n" for b in sets))
    elif "--write" in sys.argv: old.write_text(",".join(best[0][2]) + "\n")


if __name__ == "__main__":
    main()
