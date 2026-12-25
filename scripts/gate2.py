#!/usr/bin/env python3
"""Gate 2: how far from the truth does the live tracker put people and forklifts, with the detector's own boxes?
    gate2.py <scene folder> --dets runs/dets --sets results/dev/sets_020.txt [--out results/gate2.json]
Per set of four cameras, the merged tracks at 15 steps a second are matched to the truth, one to one and per kind. An object counts
when it is within 25 m of a camera of the set that has it in the picture (box over 25 px). A match is closer than 2 m;
what has no match is reported as missed, and tracks without one as ghosts, so the error cannot look good by leaving things out."""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from score_alerts import FPS, detected
from twin.geometry import load_cameras
from twin.sight import Plan
from twin.tracker import FloorTracker
NEAR, MATCH = 25.0, 2.0


def one(job):
    scene, ids, folder, plan = job; g = dict(np.load(scene / "gt.npz")); every = load_cameras(scene); names = [c.id[-2:] for c in every]
    cols = [names.index(i) for i in ids.split(",")]; cams = [every[c] for c in cols]; frames = np.arange(0, int(g["frame"].max()) + 1, 2)
    dets, tr = detected(folder, scene.name, [c.id for c in cams], frames), FloorTracker(cams, plan=Plan.load(plan)); out = {k: dict(err=[], missed=0, ghosts=0) for k in ("person", "forklift")}
    want = {k: np.array([str(c) == n for c in g["classes"]])[g["cls"]] for k, n in (("person", "Person"), ("forklift", "Forklift"))}
    b = g["box"][:, cols].astype(float); tall = np.nan_to_num(b[..., 3] - b[..., 1]) > 25; away = np.stack([np.hypot(*(g["loc"][:, :2] - c.centre[:2]).T) for c in cams], 1)
    here, order = (tall & (away < NEAR)).any(1), np.argsort(g["frame"], kind="stable"); start = np.searchsorted(g["frame"][order], np.arange(frames[-1] + 2))
    for f in frames:
        tracks = tr.step(f / FPS, dets[int(f)]); rows = order[start[f]:start[f + 1]]
        if f < 2 * FPS: continue                                       # the tracker needs a moment to start
        for k, o in out.items():
            idx = rows[want[k][rows]]; T = g["loc"][idx][:, :2].astype(float); X = np.array([t.xy for t in tracks if t.kind == k]).reshape(-1, 2)
            d = np.linalg.norm(T[:, None] - X[None], axis=2); i, j = linear_sum_assignment(np.minimum(d, 9)); ok = d[i, j] < MATCH; i, j = i[ok], j[ok]
            must = here[idx]; o["err"] += d[i, j][must[i]].tolist(); o["missed"] += int(must.sum() - must[i].sum())
            alone = np.setdiff1d(np.arange(len(X)), j); o["ghosts"] += int(sum(min(np.hypot(*(X[a] - c.centre[:2])) for c in cams) < NEAR for a in alone))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene", type=Path); ap.add_argument("--dets", type=Path, required=True); ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--plan", default=str(ROOT / "configs/building_a.json")); ap.add_argument("--out", type=Path); a = ap.parse_args(); sets = a.sets.read_text().split()
    with ProcessPoolExecutor(4) as pool: parts = list(pool.map(one, [(a.scene.expanduser(), s, a.dets, a.plan) for s in sets]))
    res = {}
    for k in ("person", "forklift"):
        e = np.concatenate([p[k]["err"] for p in parts]); m, gh = (sum(p[k][x] for p in parts) for x in ("missed", "ghosts"))
        res[k] = dict(matched=len(e), median_m=round(float(np.median(e)), 3), p90_m=round(float(np.percentile(e, 90)), 3), missed_share=round(m / (m + len(e)), 3), ghost_share=round(gh / (gh + len(e)), 3))
        print(k, res[k], "per set medians", [round(float(np.median(p[k]["err"] or [np.nan])), 2) for p in parts])
    good = all(v["median_m"] < .5 for v in res.values()); print("GATE 2", "PASS" if good else "FAIL", "(median under 0.5 m for both)")
    if a.out: a.out.write_text(json.dumps(dict(scene=a.scene.name, sets=sets, within_m=NEAR, match_m=MATCH, gate_pass=good, **res), indent=1))


if __name__ == "__main__":
    main()
