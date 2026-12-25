#!/usr/bin/env python3
"""Which caught near misses could be shown? The app on a recording's saved boxes, every caught one listed.     pick_moment.py <data folder> <boxes folder> <rack map> <scene> <cameras, as 01,05,12,16> ...
For each: when, the lead, whether the app's own line of sight was blocked at the warning, and per camera in the 2 s before the closest moment whether it shows the truck (T) or the person (P), box 60 px or more.
A choice of pictures, not a score: it uses the frozen settings and changes nothing."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import score_alerts as S
from twin.geometry import load_cameras
from twin.predict import Alarm
from twin.sight import Plan
data, dets, plan, scene, *sets = sys.argv[1:]; plan = Plan.load(plan); folder = next(Path(data).expanduser().glob(f"*/{scene}")); g = dict(np.load(folder / "gt.npz")); every = load_cameras(folder); short = [c.id[-2:] for c in every]; N = int(g["frame"].max()) + 1; frames = np.arange(0, N, 2)
for ids in sets:
    cols = [short.index(c) for c in ids.split(",")]; cams = [every[c] for c in cols]; T, kind, ev = S.events(g, cols, N, cams); log, _ = S.run(cams, S.detected(dets, scene, [c.id for c in cams], frames), frames, plan); who, _ = S.label(log, T, kind); alarm = Alarm(on=.7, off=.42, rise=.2); done = set()
    for s, (t, _, found) in enumerate(log):
        for c in alarm.step(t, found):
            p, f = who.get((s, c.person)), who.get((s, c.forklift))
            for i, e in enumerate(ev):
                if i in done or (e["person"], e["forklift"]) != (p, f) or not -1 <= e["enter"] - t <= 6: continue
                done.add(i); show = []
                for k in cols:
                    has = lambda o, a, b: (lambda q: np.nan_to_num(q[:, 3] - q[:, 1]))(g["box"][(g["oid"] == o) & (g["frame"] >= a * 30) & (g["frame"] < b * 30)][:, k].astype(float)); show.append("".join(n for n, o in (("T", f), ("P", p)) if (lambda h: len(h) and (h > 60).mean() > .5)(has(o, t - .5, t + .5))) or "-")
                print(f"{scene[-3:]} {ids} warn {t:6.1f} closest {e['close']:6.1f} lead {e['close'] - t:4.1f} gap {e['gap']:.2f} truck {np.hypot(*T[f][2][int(t * 30)]):.1f} m/s blind {getattr(c, 'blind', None)} at the warning {show}")
    print(scene, ids, len(done), "of", len(ev))
