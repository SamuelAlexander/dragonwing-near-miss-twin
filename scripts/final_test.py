#!/usr/bin/env python3
"""The one final alert test, from configs/final_test.json.     final_test.py <data folder> <the board's model.tflite> <boxes folder> [--check | --rehearse]
Refuses to run unless the settings are frozen and equal to the code's, everything it uses is committed, the model is the frozen export, the boxes were made by it
on the board (model.sha256 beside them, from scripts/board_dets.sh), and there is no result yet.
--check stops after those tests. --rehearse runs the same code on the tuning recording (021, first set of cameras, threshold 0.7) and writes nothing. Writes results/final/alerts.json."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "results/final/alerts.json"


def in_code():
    """The settings the alerts really run with, read from the code."""
    from twin import boxes, floorpoint, predict, tracker
    pick = lambda m: {k: v for k, v in sorted(vars(m).items()) if k.isupper() and isinstance(v, (int, float, dict, tuple)) and not isinstance(v, bool)}
    return json.loads(json.dumps({m.__name__.split(".")[1]: pick(m) for m in (boxes, floorpoint, predict, tracker)}, default=str))


def ready(cfg, weights, dets):
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip(); wrong = []
    if not cfg["frozen"] or None in cfg.values(): wrong.append("the settings are not frozen")
    if git("status", "--porcelain", "--", "src", "scripts", "configs", "app"): wrong.append("there are uncommitted changes in src, scripts, configs or app")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != cfg["detector_sha256"]: wrong.append("this is not the frozen export")
    if not (dets / "model.sha256").exists() or (dets / "model.sha256").read_text().split()[0] != cfg["detector_sha256"]: wrong.append("these boxes are not from the frozen export on the board")
    if cfg["code_settings"] != in_code(): wrong.append("the code's settings are not the frozen ones")
    if OUT.exists(): wrong.append(f"{OUT.relative_to(ROOT)} exists: this test runs once")
    return wrong, git("rev-parse", "HEAD")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data", type=Path); ap.add_argument("weights", type=Path); ap.add_argument("dets", type=Path); ap.add_argument("--check", action="store_true"); ap.add_argument("--rehearse", action="store_true"); ap.add_argument("--settings", action="store_true", help="print the code's settings and stop"); a = ap.parse_args()
    if a.settings: return print(json.dumps(in_code(), indent=1))
    cfg = json.loads((ROOT / "configs/final_test.json").read_text()); wrong, commit = ready(cfg, a.weights.expanduser(), a.dets) if not a.rehearse else ([], None)
    if a.rehearse: cfg.update(scenes={"Warehouse_021": (ROOT / "results/dev/sets_021.txt").read_text().split()[0]}, map="configs/building_a.json", alarm_on=.7)
    if wrong: sys.exit("NOT RUN: " + "; ".join(wrong))
    if a.check: return print("ready at", commit)
    import score_alerts as S
    from twin.geometry import load_cameras
    from twin.sight import Plan
    plan, parts, lead, strict = Plan.load(ROOT / cfg["map"]), {}, [], []
    for name, ids in cfg["scenes"].items():
        scene = next(a.data.expanduser().glob(f"*/{name}")); g = dict(np.load(scene / "gt.npz")); every = load_cameras(scene); short = [c.id[-2:] for c in every]
        cols = [short.index(c) for c in ids.split(",")]; cams = [every[c] for c in cols]; N = int(g["frame"].max()) + 1; frames = np.arange(0, N, cfg["every_nth_frame"])
        dets = S.detected(a.dets, name, [c.id for c in cams], frames)
        T, kind, ev = S.events(g, cols, N, cams); log, _ = S.run(cams, dets, frames, plan, cfg["min_conf"]); who, err = S.label(log, T, kind); r = S.score(log, who, ev, cfg["alarm_on"], T)
        lead += r["lead"]; strict += r["strict"]
        parts[name] = dict(near_misses=r["events"], caught=r["caught"], false=r["false"], real_but_not_counted=r["also_real"], minutes=round(r["hours"] * 60, 2), lead_s=[round(v, 2) for v in r["lead"]],
                           floor_error_m={k: [round(float(np.median(v)), 2), round(float(np.percentile(v, 90)), 2)] for k, v in err.items() if v}, missed=[round(e["enter"], 1) for e in r["missed"]])
    add = lambda k: sum(p[k] for p in parts.values()); mins = add("minutes"); mid = lambda v: round(float(np.median(v)), 2) if v else None
    total = dict(near_misses=add("near_misses"), caught=add("caught"), false=add("false"), real_but_not_counted=add("real_but_not_counted"), minutes=round(mins, 1), false_per_hour=round(add("false") / mins * 60, 1),
                 lead_to_closest_s=mid(lead), lead_to_1_5_m_s=mid(strict))
    m = cfg["marks"]; checks = dict(caught=total["caught"] >= m["caught_at_least"], false_alarms=total["false_per_hour"] < m["false_per_hour_under"], lead=(total["lead_to_closest_s"] or 0) >= m["median_lead_s_at_least"]); checks = {k: bool(v) for k, v in checks.items()}; total.update(checks=checks, good=all(checks.values()))
    text = json.dumps(dict(commit=commit, settings=cfg, total=total, scenes=parts), indent=1) + "\n"
    if a.rehearse: return print("REHEARSAL on the tuning recording, nothing written\n" + json.dumps(dict(total=total, scenes=parts), indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(text); print(json.dumps(dict(total=total, scenes=parts), indent=1))


if __name__ == "__main__":
    main()
