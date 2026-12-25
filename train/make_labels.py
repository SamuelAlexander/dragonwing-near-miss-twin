#!/usr/bin/env python3
"""COCO labels for the detector from the compact truth (gt.npz) of every scene.

    train/make_labels.py ~/Datasets/smartspaces-2026 --out train/labels

Two classes, person and forklift. Every other object (pallet trucks, robots) is background.
Scenes 020, 021 and 022 are never trained on. With --hold 8,9,17,18,19 those stay out of both lists too: 017 to 019 are the
final alert test, 008 and 009 the same hall. The odd-numbered scenes below are the same
recordings re-rendered by NVIDIA with Cosmos Transfer, so they share their source's truth.
Also writes frames.csv: which frame of which video becomes which image (made on Colab).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

RERENDER = {1: 0, 3: 2, 5: 4, 7: 6, 21: 20}
SPLITS = {"train": [*range(0, 20)], "val": [20, 21, 22]}
STEP = {"train": 45, "val": 300}         # every 1.5 s to train on, every 10 s to score
OUT_W, OUT_H = 1280, 720                 # images are stored at two thirds of 1080p
MIN_H = 18                               # pixels at 1080p; smaller ones are not scored
CLASSES = ("Person", "Forklift")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, default=Path("train/labels"))
    ap.add_argument("--hold", default="", help="scenes to leave out altogether, as 8,9,17,18,19")
    a = ap.parse_args(); hold = {int(v) for v in a.hold.split(",") if v}
    a.out.mkdir(parents=True, exist_ok=True)
    plan, scale = [], OUT_W / 1920
    for split, scenes in SPLITS.items():
        images, notes = [], []
        for n in (n for n in scenes if n not in hold):
            name, source = f"Warehouse_{n:03d}", f"Warehouse_{RERENDER.get(n, n):03d}"
            folder = next(a.data.glob(f"*/{source}"))
            g = dict(np.load(folder / "gt.npz"))
            code = {list(g["classes"]).index(c): i for i, c in enumerate(CLASSES) if c in g["classes"]}
            step = STEP[split]
            # Shift each camera and each re-render, so no two images show the same instant.
            for ci, cam in enumerate(g["cams"]):
                first = (7 * ci + (step // 2 if n in RERENDER else 0)) % step
                wanted = np.arange(first, int(g["frame"].max()) + 1, step)
                keep = np.isin(g["frame"], wanted) & np.isin(g["cls"], list(code))
                box, frame, cls = g["box"][keep, ci], g["frame"][keep], g["cls"][keep]
                ok = ~np.isnan(box[:, 0])
                by = {}
                for b, f, c in zip(box[ok], frame[ok], cls[ok]):
                    by.setdefault(int(f), []).append((b, code[int(c)]))
                for f in wanted.tolist():
                    file = f"{name}_{cam}_{f:05d}.jpg"
                    i = len(images) + 1
                    images.append(dict(id=i, file_name=file, width=OUT_W, height=OUT_H))
                    plan.append((split, name, str(cam), f, file))
                    for b, c in by.get(f, []):
                        x0, y0 = np.maximum(b[:2], 0) * scale
                        x1, y1 = min(b[2], 1920) * scale, min(b[3], 1080) * scale
                        w, h = float(x1 - x0), float(y1 - y0)
                        if w < 2 or h < 2:
                            continue
                        small = h / scale < MIN_H
                        if small and split == "train":
                            continue
                        notes.append(dict(id=len(notes) + 1, image_id=i, category_id=c + 1, area=round(w * h, 1),
                                          bbox=[round(float(v), 1) for v in (x0, y0, w, h)], iscrowd=int(small)))
        coco = dict(images=images, annotations=notes,
                    categories=[dict(id=1, name="person"), dict(id=2, name="forklift")])
        (a.out / f"{split}.json").write_text(json.dumps(coco, separators=(",", ":")))
        count = [sum(n["category_id"] == k for n in notes) for k in (1, 2)]
        print(split, len(images), "images", count[0], "people", count[1], "forklifts")
    with (a.out / "frames.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([("split", "scene", "camera", "frame", "file"), *plan])


if __name__ == "__main__":
    main()
