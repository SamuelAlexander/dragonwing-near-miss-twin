#!/usr/bin/env python3
"""results/gate3_final/speed.json: the live app's six 40 s runs on the board (runs of app/run_all.sh, governor as booted and pinned, in turns), median and range."""
import json, re
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1] / "results/gate3_final"; out = {}
for g in ("schedutil", "performance"):
    v = {k: [] for k in ("camera fps", "3D view fps", "tracking and prediction ms", "drawing ms", "boxes to picture ms", "boxes to picture p90 ms", "pictures missing", "steps without all cameras")}
    for d in sorted(R.glob(g + "_*")):
        v["camera fps"] += [float(x) for f in ("core0.txt", "core1.txt") for x in re.findall(r"^camera.*frames, ([\d.]+) fps", (d / f).read_text(), re.M)]; t = (d / "live.txt").read_text().strip().splitlines()[-1]; f = lambda p: float(re.search(p, t)[1])
        for k, p in (("3D view fps", r"3D view ([\d.]+)"), ("tracking and prediction ms", r"prediction ([\d.]+)"), ("drawing ms", r"drawing ([\d.]+)"), ("boxes to picture ms", r"to picture ([\d.]+)"), ("boxes to picture p90 ms", r"to picture [\d.]+ \(p90 ([\d.]+)"), ("pictures missing", r"(\d+) of \d+ camera pictures"), ("steps without all cameras", r"(\d+) without all")): v[k].append(f(p))
    out[g] = {k: dict(median=float(np.median(x)), min=min(x), max=max(x), n=len(x)) for k, x in v.items()}
(R / "speed.json").write_text(json.dumps(dict(what="4 x 1080p30 files at camera speed, detection on every frame on both NPU cores (htp_performance_mode 1), 3D view 1920 x 1080 off screen, 40 s a run", model=(R / "model.sha256").read_text().split()[0], idle=(R / "idle.txt").read_text().strip(), runs=out), indent=1) + "\n"); print(json.dumps(out, indent=1))
