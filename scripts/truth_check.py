#!/usr/bin/env python3
"""What a scene's truth holds, before anything is scored on it: drivers among the people, near misses, distance to the cameras.
    truth_check.py <data folder> [scenes, default 0,2,4,6,20,17,18,19]      no detector, no tracker, no alert is run

driver and near miss: as score_alerts.py defines them. Sets of cameras: the
           scored ones where they exist, else every camera. "distinct" counts one event once, however many sets see it.
distance: person boxes of 18 px or more within the picture, every 10th frame, by floor distance to that camera, and the same for people at the
          moment 2 s before a near miss begins, to their nearest camera that sees them."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import score_alerts as S
from mine_near_misses import track
from twin.geometry import load_cameras
EDGES = [0, 5, 10, 15, 20, 25, 30, 40, 60, 999]


def main():
    root = Path(sys.argv[1]).expanduser(); scenes = sys.argv[2] if len(sys.argv) > 2 else "0,2,4,6,20,17,18,19"
    for n in map(int, scenes.split(",")):
        scene = next(root.glob(f"*/Warehouse_{n:03d}")); g = dict(np.load(scene / "gt.npz")); cams = load_cameras(scene); ids = [c.id[-2:] for c in cams]; N = int(g["frame"].max()) + 1
        f = ROOT / f"results/dev/sets_{n:03d}.txt"; f = f if f.exists() else ROOT / f"results/dev/cams_{n:03d}.txt"
        sets = f.read_text().split() if f.exists() else [",".join(ids)]
        every = []; kinds = {int(o): str(g['classes'][g['cls'][g['oid'] == o][0]]) for o in np.unique(g['oid'])}
        D = S.drivers({o: track(g, o, N) for o, k in kinds.items() if k in ('Person', 'Forklift')}, kinds)
        for s in sets:
            cols = [ids.index(c) for c in s.split(",")]; T, kind, ev = S.events(g, cols, N, [cams[c] for c in cols]); every += ev
        seen = []
        for e in sorted(every, key=lambda e: e["enter"]):
            if not any((q["person"], q["forklift"]) == (e["person"], e["forklift"]) and abs(q["enter"] - e["enter"]) < 3 for q in seen): seen.append(e)
        print(f"{scene.name}: {len(sets)} set(s); drivers {D}; near misses {len(every)} over the sets, {len(seen)} distinct, by {len({(e['person'], e['forklift']) for e in seen})} pairs; seconds {[round(float(e['enter']), 1) for e in seen][:30]}")
        use = sorted({c for s in sets for c in s.split(",")}); m = (g["frame"] % 10 == 0) & np.isin(g["oid"], [o for o in T if kind[o] == "Person" and o not in D]); at, near = [], []
        for c in use:
            b = g["box"][m, ids.index(c)].astype(float); ok = np.nan_to_num(np.minimum(b[:, 3], 1080) - np.maximum(b[:, 1], 0)) >= 18
            at += np.hypot(*(g["loc"][m][ok, :2] - cams[ids.index(c)].centre[:2]).T).tolist()
        for e in seen:
            k = (g["oid"] == e["person"]) & (g["frame"] == int((e["enter"] - 2) * 30))
            for i in np.flatnonzero(k): near.append(min([np.hypot(*(g["loc"][i, :2] - cams[ids.index(c)].centre[:2])) for c in use if np.nan_to_num(g["box"][i, ids.index(c), 3]) > 0] or [999]))
        h = np.histogram(at, EDGES)[0]; print("   person boxes by metres: " + "  ".join(f"{a}-{b}: {v} ({v / max(h.sum(), 1):.0%})" for a, b, v in zip(EDGES, EDGES[1:], h) if v))
        print("   nearest camera to the person 2 s before a near miss, metres:", np.round(sorted(near), 1).tolist())


if __name__ == "__main__":
    main()
