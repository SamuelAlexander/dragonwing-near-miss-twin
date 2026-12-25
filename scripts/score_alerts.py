#!/usr/bin/env python3
"""Run the floor tracker and alarm over a scene and score them against the truth.

    score_alerts.py <scene folder> --cams 03,11,13,00 [--dets folder] [--fps 15] [--sweep]

Without --dets the boxes are the truth's own with 2 % jitter and 10 % dropped at random
("simulated boxes"): that tunes the logic and says nothing about the detector.
A near miss: a forklift moving at 0.5 m/s or more comes within 1.5 m of a person, and in the
two seconds before, a chosen camera within 30 m could see each of them. Lead time runs from the alert to the
closest moment, and (stricter) to the moment the 1.5 m is crossed. An alert is false when the
pair does not come within 1.5 m in the next 6 s; alerts for pairs that do, but with a slower
truck or barely in view, count as neither caught nor false.
A driver is part of the truck, not a person: a truth person inside one truck's outline for 80 % or more of the
time it moves. Drivers make no near miss, and an alert that rings for one is false.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from mine_near_misses import track as truth_track
from twin.geometry import gap_to_box, load_cameras
from twin.predict import NEAR, PERSON_R, Alarm, conflicts
from twin.sight import Plan
from twin.tracker import REACH, FloorTracker

FPS = 30


def simulated(g, cols, frames, rng):
    """Truth boxes with noise, as lists of (kind, conf, x0, y0, x1, y1) per frame and camera."""
    names = {i: {"Person": "person", "Forklift": "forklift"}.get(str(c)) for i, c in enumerate(g["classes"])}
    want = np.isin(g["frame"], frames) & np.array([names[c] is not None for c in range(len(names))])[g["cls"]]
    box, fr, cl = g["box"][want][:, cols].astype(float), g["frame"][want], g["cls"][want]
    h = box[..., 3] - box[..., 1]
    box += rng.normal(0, .02, box.shape) * h[..., None]
    ok = (h > 25) & (rng.random(h.shape) > .10)
    out = {int(f): [[] for _ in cols] for f in frames}
    for i, c in zip(*np.nonzero(ok)):
        out[int(fr[i])][c].append((names[cl[i]], .9, *box[i, c]))
    return out


def detected(folder, scene, ids, frames, floor=.1):
    """The detector's own boxes, one file per camera from train/detect.py, in the same shape as simulated()."""
    out = {int(f): [[] for _ in ids] for f in frames}
    for c, name in enumerate(ids):
        d = np.load(Path(folder) / f"{scene}_{name}.npz")
        assert set(np.unique(d["frames"])) >= set(out), f"{name}: some frames were never run"
        for f, k, s, b in zip(d["frame"].tolist(), d["cls"].tolist(), d["conf"].tolist(), d["box"].tolist()):
            if f in out and s >= floor: out[f][c].append((("person", "forklift")[k], s, *b))
    return out


def drivers(T, kind):
    """People who ride: {person: (forklift, share of its moving time spent inside its outline)}."""
    out = {}
    for p in (o for o in T if kind[o] == "Person"):
        for f in (o for o in T if kind[o] == "Forklift"):
            both = np.isfinite(T[p][0][:, 0]) & np.isfinite(T[f][0][:, 0]) & (np.hypot(*T[f][2].T) >= .5)
            if both.sum() < 2 * FPS: continue
            inside = gap_to_box(T[p][0], T[f][0], T[f][1], T[f][4][1], T[f][4][0])[both] <= 0
            if inside.mean() >= .8: out[p] = (f, round(float(inside.mean()), 2))
    return out


def events(g, cols, N, cams=None):
    kind = {int(o): str(g["classes"][g["cls"][g["oid"] == o][0]]) for o in np.unique(g["oid"])}
    T = {o: truth_track(g, o, N) for o, k in kind.items() if k in ("Person", "Forklift")}
    for p in drivers(T, kind): del T[p]
    tall = {}
    for o in T:
        m = g["oid"] == o; h = np.zeros(N, bool); b = g["box"][m][:, cols]
        see = np.nan_to_num(b[..., 3] - b[..., 1]) > 25
        if cams: see &= np.stack([np.hypot(*(g["loc"][m][:, :2] - c.centre[:2]).T) < REACH for c in cams], 1)
        h[g["frame"][m]] = see.any(1); tall[o] = h
    ev = []
    for f in (o for o in T if kind[o] == "Forklift"):
        fast = np.hypot(*T[f][2].T) >= 0.5
        for p in (o for o in T if kind[o] == "Person"):
            gap = gap_to_box(T[p][0], T[f][0], T[f][1], T[f][4][1], T[f][4][0]) - PERSON_R
            idx = np.flatnonzero((gap < NEAR) & fast)
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 3 * FPS) + 1) if len(idx) else []:
                a = run[0]; w = slice(max(0, a - 2 * FPS), a + 1)
                if a < 3 * FPS or tall[f][w].mean() < .5 or tall[p][w].mean() < .5: continue
                close = run[np.argmin(gap[run])]
                ev.append(dict(person=p, forklift=f, enter=a / FPS, close=close / FPS, gap=float(gap[close])))
    return T, kind, ev


def run(cams, dets, frames, plan, min_conf=.35):
    tr, log, t0 = FloorTracker(cams, min_conf=min_conf, plan=plan), [], time.perf_counter()
    for f in frames:
        tracks = tr.step(f / FPS, dets[int(f)])
        log.append((f / FPS, [(t.id, t.kind, t.x.copy(), t.yaw, t.cams, len(t.boxes)) for t in tracks],
                    conflicts(tracks, plan)))
    return log, (time.perf_counter() - t0) / len(frames) * 1000


def label(log, T, kind):
    """Nearest truth object of the same kind for every track at every step, and the errors."""
    who, err = {}, {"person": [], "forklift": []}
    group = {k: [o for o in T if kind[o].lower() == k] for k in err}
    place = {k: np.array([T[o][0] for o in v]) if v else None for k, v in group.items()}   # objects, frames, 2
    for s, (t, tracks, _) in enumerate(log):
        f = int(round(t * FPS))
        for k in err:
            mine = [(tid, x[:2]) for tid, kk, x, *_ in tracks if kk == k]
            if not mine or place[k] is None: continue
            d = np.linalg.norm(np.array([x for _, x in mine])[:, None] - place[k][None, :, f], axis=2)
            d[np.isnan(d)] = 1e9; j = d.argmin(1)
            for (tid, _), i, v in zip(mine, j, d.min(1)):
                who[s, tid] = group[k][i] if v < 2.0 else None
                if v < 2.0: err[k].append(float(v))
    return who, err


def nearest(T, p, f, t, ahead=6.0):
    """How close the pair really came in the next seconds (metres), whatever the truck's speed."""
    i = int(round(t * FPS)); w = slice(max(0, i - 15), i + int(ahead * FPS))
    gap = gap_to_box(T[p][0][w], T[f][0][w], T[f][1][w], T[f][4][1], T[f][4][0]) - PERSON_R
    return float(np.nanmin(gap)) if np.isfinite(gap).any() else 99.0


def score(log, who, ev, on, T, off_ratio=.6, rise=.2):
    alarm, alerts = Alarm(on=on, off=on * off_ratio, rise=rise), []
    for s, (t, _, found) in enumerate(log):
        for c in alarm.step(t, found):
            alerts.append((t, who.get((s, c.person)), who.get((s, c.forklift)), c))
    caught, false, slow, last = {}, 0, 0, {}
    for t, p, f, c in alerts:
        hit = [i for i, e in enumerate(ev) if (e["person"], e["forklift"]) == (p, f) and -1.0 <= e["enter"] - t <= 6.0]
        if hit: caught.setdefault(hit[0], t)
        elif p is not None and f is not None and nearest(T, p, f, t) < NEAR: slow += 1     # real, but not on the list
        elif t - last.get((p, f), -99) > 5 or p is None or f is None: false += 1
        last[p, f] = t
    hours = (log[-1][0] - log[0][0]) / 3600
    lead = [ev[i]["close"] - t for i, t in caught.items()]; strict = [ev[i]["enter"] - t for i, t in caught.items()]
    return dict(threshold=on, events=len(ev), caught=len(caught), false=false, also_real=slow, hours=hours, lead=lead, strict=strict,
                alerts=len(alerts), missed=[ev[i] for i in range(len(ev)) if i not in caught])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene", type=Path); ap.add_argument("--cams", required=True)
    ap.add_argument("--dets", type=Path); ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--plan", default=str(ROOT / "configs/building_a.json")); ap.add_argument("--json", type=Path)
    a = ap.parse_args(); scene = a.scene.expanduser(); g = dict(np.load(scene / "gt.npz"))
    cams = load_cameras(scene); ids = [c.id[-2:] for c in cams]; cols = [ids.index(c) for c in a.cams.split(",")]
    N = int(g["frame"].max()) + 1; frames = np.arange(0, N, FPS // a.fps)
    if a.dets:
        dets = detected(a.dets, scene.name, [cams[c].id for c in cols], frames)
    else: dets = simulated(g, cols, frames, np.random.default_rng(0))
    T, kind, ev = events(g, cols, N, [cams[c] for c in cols]); log, ms = run([cams[c] for c in cols], dets, frames, Plan.load(a.plan))
    who, err = label(log, T, kind)
    owner, swaps = {}, 0
    for (s, tid), o in who.items():
        if o is None: continue
        swaps += owner.get(tid, o) != o; owner[tid] = o
    out = dict(scene=scene.name, cams=a.cams, boxes="detector" if a.dets else "simulated", ms_per_step=round(ms, 2),
               error={k: [round(float(np.median(v)), 3), round(float(np.percentile(v, 90)), 3)] for k, v in err.items() if v},
               ghosts=round(np.mean([o is None for o in who.values()]), 3), id_changes=swaps, tracks=len({t for _, t in who}),
               sweep=[score(log, who, ev, on, T) for on in (.3, .4, .5, .6, .7, .8, .9, .95)])
    if a.json: a.json.parent.mkdir(parents=True, exist_ok=True); a.json.write_text(json.dumps(out))
    print(scene.name, a.cams, out["boxes"], "boxes; error median/p90", out["error"], "ghost share", out["ghosts"], "id changes", swaps, "over", out["tracks"], "tracks;", out["ms_per_step"], "ms a step")
    for s in out["sweep"]:
        print(f"  on {s['threshold']:.2f}: caught {s['caught']}/{s['events']}, false {s['false']} (+{s['also_real']} real but slow or half hidden) in {s['hours'] * 60:.0f} min, lead to closest {np.median(s['lead'] or [0]):.1f} s, to 1.5 m {np.median(s['strict'] or [0]):.1f} s")


if __name__ == "__main__":
    main()
