#!/usr/bin/env python3
"""AP50 by recording from saved boxes (scripts/board_boxes.py or train/detect.py), so the shipped 8-bit model on the board gets its own score.     ap_boxes.py <boxes folder> <val.json> <out.json>
Same pictures, truth and groups as train/ap_by.py: 020 and 021 are one recording rendered twice, so "020+022" is the number to publish. Python with pycocotools."""
import contextlib, io, json, sys
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
folder, val, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; GROUPS = {"020+022": (20, 22), "020": (20,), "021, the same recording rendered again": (21,), "022": (22,)}
with contextlib.redirect_stdout(io.StringIO()): gt = COCO(val)
rows, files, known = [], {}, set()
for i, m in gt.imgs.items():
    _, scene, _, cam, frame = Path(m["file_name"]).stem.split("_"); p = folder / f"Warehouse_{scene}_Camera_{cam}.npz"
    if not p.exists(): continue
    if p not in files: files[p] = dict(np.load(p))
    d = files[p]; assert int(frame) in d["frames"], f"{p.name}: frame {frame} was never run"; known.add(i); k = d["frame"] == int(frame); s = np.array([m["width"] / 1920, m["height"] / 1080] * 2)
    for c, q, b in zip(d["cls"][k], d["conf"][k], d["box"][k] * s): rows.append(dict(image_id=i, category_id=int(c) + 1, score=float(q), bbox=[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]))
res = {}
with contextlib.redirect_stdout(io.StringIO()):
    found = gt.loadRes(rows)
    for name, scenes in GROUPS.items():
        ids = [i for i in gt.imgs if int(gt.imgs[i]["file_name"].split("_")[1]) in scenes]
        if not ids or not set(ids) <= known: continue
        res[name] = dict(pictures=len(ids))
        for c, kind in ((1, "person"), (2, "forklift")):
            e = COCOeval(gt, found, "bbox"); e.params.catIds, e.params.imgIds = [c], ids; e.evaluate(); e.accumulate(); p = e.eval["precision"][0, :, 0, 0, 2]
            res[name][kind] = dict(AP50=round(float(p[p > -1].mean()), 4), recall50=round(float(e.eval["recall"][0, 0, 0, 2]), 4))
Path(out).write_text(json.dumps(dict(boxes=str(folder), groups=res), indent=1) + "\n"); [print(k, json.dumps(v)) for k, v in res.items()]
