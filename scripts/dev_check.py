#!/usr/bin/env python3
"""Everything we look at while tuning, from one tracker run per development scene, in parallel.

    dev_check.py <train folder> [--on 0.7] [--scenes 0,2,4,6] [--detail] [--brief]
                 [--dets runs/dets --sets results/dev/sets_021.txt]      <train folder> is then one scene; the detector's own boxes
                 [--try "tracker.COAST=1.0" "tracker.COAST=1.0; predict.MAX_COAST=0.5"]   compare settings, "" is as is

Scores come from score_alerts.py unchanged. Added: why each false alarm rang, and what ghost
track steps have in common. Truth and simulated boxes are cached in runs/dev/ (delete to redo).
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import argparse, ast, copy, hashlib, importlib, shutil, pickle, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import score_alerts as S
from twin import predict, tracker
from twin.boxes import prepare_all
from twin.predict import NEAR, Alarm
from twin.sight import Plan


LEVELS = (.5, .6, .7, .75, .8, .85, .9)


def load(scene, cam_ids, real=None):
    """Cameras, boxes on the floor and truth events. Boxes and events are slow to work out, so they are kept in
    runs/dev/, which is all this check needs: it also runs on a machine without the dataset."""
    keep = ROOT / "runs/dev"; calib = keep / f"{scene.name}.json"
    if not calib.exists(): keep.mkdir(parents=True, exist_ok=True); shutil.copy(scene / "calibration.json", calib)
    cams = S.load_cameras(calib); ids = [c.id[-2:] for c in cams]
    cols = [ids.index(c) for c in cam_ids.split(",")]; use = [cams[c] for c in cols]

    def kept(name, sources, make):
        code = b"".join((ROOT / p).read_bytes() for p in sources) + f"{scene.name} {cam_ids}".encode()
        if real:
            name += "_det_" + cam_ids.replace(",", ""); code += b"".join(f.name.encode() + hashlib.md5(f.read_bytes()).digest() for f in sorted(Path(real).glob(f"{scene.name}_*.npz")))
        f = keep / f"{scene.name}_{name}_{hashlib.md5(code).hexdigest()[:10]}.pkl"
        if f.exists(): return pickle.loads(f.read_bytes())
        made = make()
        for old in keep.glob(f"{scene.name}_{name}_*.pkl"): old.unlink(missing_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}"); tmp.write_bytes(pickle.dumps(made)); tmp.rename(f); return made

    def truth():
        g = dict(np.load(scene / "gt.npz")); N = int(g["frame"].max()) + 1; frames = np.arange(0, N, 2)
        boxes = S.detected(real, scene.name, [c.id for c in use], frames) if real else S.simulated(g, cols, frames, np.random.default_rng(0))
        return frames, boxes, *S.events(g, cols, N, use)

    base = ("scripts/score_alerts.py", "scripts/mine_near_misses.py")
    frames, dets, T, kind, ev = kept("truth", base, truth)
    return use, frames, dets, T, kind, ev


def causes(log, who, ev, T, on):
    """The false alarms of score(), each with its reason and the state of the two tracks."""
    alarm, C, rows, seen, born = Alarm(on=on, off=on * .6), Counter(), [], {}, {}
    for s, (t, tracks, found) in enumerate(log):
        for q in tracks:
            born.setdefault(q[0], t)
            if q[5]: seen[q[0]] = t
        for c in alarm.step(t, found):
            p, f = who.get((s, c.person)), who.get((s, c.forklift))
            if any((e["person"], e["forklift"]) == (p, f) and -1 <= e["enter"] - t <= 6 for e in ev): continue
            coast = {k: round(t - seen.get(i, born[i]), 2) for k, i in (("person", c.person), ("forklift", c.forklift))}
            age = {k: round(t - born[i], 2) for k, i in (("person", c.person), ("forklift", c.forklift))}
            if p is None or f is None: tag = "ghost " + "+".join(k for k, o in (("person", p), ("forklift", f)) if o is None)
            else:
                near = S.nearest(T, p, f, t); v = T[f][2][int(round(t * 30))]; now = np.hypot(*v)
                if near < NEAR: continue
                tag = "truck standing still" if now < .2 else "passed at 1.5 to 2.5 m" if near < 2.5 else "wrong path"
            C[tag] += 1; rows.append((round(t, 1), tag, "coast", coast, "age", age, f"risk {c.risk:.2f} in {c.when:.1f} s"))
    return C, rows


def ghosts(log, who):
    """Share of ghost steps by how long the track has gone without a box, and by age."""
    seen, born, R = {}, {}, []
    for s, (t, tracks, _) in enumerate(log):
        for q in tracks:
            born.setdefault(q[0], t)
            if q[5]: seen[q[0]] = t
            R.append((q[1] == "person", who[s, q[0]] is None, t - seen.get(q[0], t), t - born[q[0]]))
    R = np.array(R, float); out = {}
    for name, m in (("person", R[:, 0] == 1), ("forklift", R[:, 0] == 0)):
        g = R[m]; bad = g[:, 1] == 1
        part = lambda k: f"{bad[k].mean():.0%} of {k.mean():.0%}" if k.any() else "-"
        out[name] = {"all": f"{bad.mean():.1%}", "box now": part(g[:, 2] < .01), "coast to 0.5 s": part((g[:, 2] >= .01) & (g[:, 2] <= .5)),
                     "coast longer": part(g[:, 2] > .5), "first second": part(g[:, 3] < 1)}
    return out


FIRST = {}       # what every changed constant was at the start; a worker process serves many jobs


def apply(change):
    """Set module constants for one variant, after putting every earlier change back."""
    for (m, attr), v in FIRST.items(): setattr(m, attr, v)
    for c in change:
        name, value = c.split("=", 1); mod, attr = name.strip().split("."); m = importlib.import_module("twin." + mod)
        FIRST.setdefault((m, attr), getattr(m, attr)); setattr(m, attr, ast.literal_eval(value.strip()))


def one(job):
    """One scene, every variant. Variants that differ only in twin.predict share one tracker run."""
    scene, cams, on, real, variants = job; t0 = time.time(); runs, out = {}, []; apply(())
    use, frames, dets, T, kind, ev = load(scene, cams, real); plan = Plan.load(ROOT / "configs/building_a.json")
    for change in variants:
        apply(change); key = tuple(sorted(c for c in change if not c.startswith("predict.")))
        if key not in runs:
            ready = prepare_all(use, [dets[int(f)] for f in frames], .35)
            tr, steps, c0 = tracker.FloorTracker(use, plan=plan), [], time.process_time()
            for f, made in zip(frames, ready):
                now = tr.step(f / S.FPS, dets[int(f)], made); steps.append((f / S.FPS, [copy.copy(t) for t in now]))
                for t in steps[-1][1]: t.x = t.x.copy()
            ms = (time.process_time() - c0) / len(frames) * 1000
            bare = [(t, [(q.id, q.kind, q.x, q.yaw, q.cams, len(q.boxes)) for q in tracks], None) for t, tracks in steps]
            who, err = S.label(bare, T, kind); owner, swaps = {}, 0
            for (_, tid), o in who.items():
                if o is None: continue
                swaps += owner.get(tid, o) != o; owner[tid] = o
            runs[key] = steps, bare, who, dict(ms=ms, err={k: (float(np.median(v)), float(np.percentile(v, 90))) for k, v in err.items() if v},
                                               swaps=swaps, tracks=len({t for _, t in who}), ghosts=ghosts(bare, who))
        steps, bare, who, facts = runs[key]
        log = [(t, b[1], predict.conflicts(tracks, plan)) for (t, tracks), b in zip(steps, bare)]
        out.append(dict(facts, scene=scene.name[-3:], sweep=[S.score(log, who, ev, x, T) for x in LEVELS],
                        causes=causes(log, who, ev, T, on), took=time.time() - t0))
    apply(()); return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("train", type=Path); ap.add_argument("--on", type=float, default=.7)
    ap.add_argument("--scenes", default="0,2,4,6"); ap.add_argument("--detail", action="store_true"); ap.add_argument("--brief", action="store_true"); ap.add_argument("--dets", type=Path); ap.add_argument("--sets", type=Path, default=ROOT / "results/dev/sets_021.txt"); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--base", default="", help="settings every variant starts from"); ap.add_argument("--try", nargs="*", default=[""], dest="variants"); a = ap.parse_args()
    root = a.train.expanduser(); nums = [int(s) for s in a.scenes.split(",")]; tries = [[c for c in (a.base + ";" + v).split(";") if c.strip()] for v in a.variants]
    if a.dets: jobs = [(root, ids, a.on, str(a.dets), tries) for ids in a.sets.read_text().split()]
    else: jobs = [(root / f"Warehouse_{n:03d}", (ROOT / f"results/dev/cams_{n:03d}.txt").read_text().strip(), a.on, None, tries) for n in nums]
    with ProcessPoolExecutor(a.jobs) as ex: 
        # one job per scene and tracker setting; settings of the prediction alone stay together
        packs = defaultdict(list)
        for i, v in enumerate(tries): packs[tuple(c.strip() for c in v if not c.strip().startswith("predict."))].append(i)
        todo = [(j[:4] + ([tries[i] for i in idx],), n, idx) for idx in packs.values() for n, j in enumerate(jobs)]
        every = [[None] * len(a.variants) for _ in jobs]
        for (_, n, idx), got in zip(todo, ex.map(one, [t[0] for t in todo])):
            for i, r in zip(idx, got): every[n][i] = r
    for name, res in zip(a.variants, zip(*every)): show(name or "as is", res, a)


def show(name, res, a):
    print("==", name)
    if a.brief:
        C = sum((r["causes"][0] for r in res), Counter()); print("  ghosts", [(r["ghosts"]["person"]["all"], r["ghosts"]["forklift"]["all"]) for r in res], "id changes", sum(r["swaps"] for r in res), "\n  at", a.on, "false", dict(C.most_common()))
    for r in [] if a.brief else res:
        e = ", ".join(f"{k} {m:.2f}/{p:.2f} m" for k, (m, p) in r["err"].items())
        print(f"{r['scene']}: error {e}; id changes {r['swaps']} over {r['tracks']} tracks; {r['ms']:.1f} ms a step; {r['took']:.0f} s")
        for k, v in r["ghosts"].items(): print(f"   ghost {k}: {v}")
        print("   false:", dict(r["causes"][0].most_common()))
        if a.detail: [print("     ", *row) for row in r["causes"][1]]
    for i, on in enumerate(LEVELS):
        if a.brief and on < .6: continue
        q = [r["sweep"][i] for r in res]; n = lambda k: sum(x[k] for x in q); hours = sum(x["hours"] for x in q)
        lead, strict = (np.concatenate([x[k] or [np.nan] for x in q]) for k in ("lead", "strict"))
        print(f"  on {on:.2f}: caught {n('caught')}/{n('events')}, false {n('false')} in {hours * 60:.0f} min ({n('false') / hours:.0f} an hour), "
              f"+{n('also_real')} real but slow; lead {np.nanmedian(lead):.1f} s to closest, {np.nanmedian(strict):.1f} s to 1.5 m")


if __name__ == "__main__":
    main()
