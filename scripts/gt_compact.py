#!/usr/bin/env python3
"""Turn a SmartSpaces ground_truth.json (hundreds of MB) into a small .npz.

    gt_compact.py <scene folder>...     writes <scene folder>/gt.npz

Arrays, one row per object per frame: frame, oid, cls, loc (x, y, z in metres),
dim (w, l, h), rot (pitch, roll, yaw), box (cameras x 4, NaN when not visible).
The file is parsed one frame at a time, so memory stays near the size of the file.
"""
import json
import mmap
import re
import sys
from pathlib import Path

import numpy as np
import orjson

FRAME = re.compile(rb'"(\d+)": \[')     # a key of digits only is a frame


def frames(path):
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as text:
        marks = [(m.start(), m.end() - 1, int(m[1])) for m in FRAME.finditer(text)]
        for i, (_, start, number) in enumerate(marks):
            stop = marks[i + 1][0] if i + 1 < len(marks) else text.rfind(b"}")
            yield number, orjson.loads(text[start:stop].rstrip(b", \n\r\t"))


def compact(scene: Path) -> dict:
    calib = json.loads((scene / "calibration.json").read_text())
    cams = [s["id"] for s in calib["sensors"] if s["type"] == "camera"]
    column = {c: i for i, c in enumerate(cams)}
    rows, boxes, names = [], [], []
    for number, objects in frames(scene / "ground_truth.json"):
        for o in objects:
            # The card shows object_type; the files say "object type".
            o = {k.replace(" ", "_"): v for k, v in o.items()}
            names.append(o["object_type"])
            rows.append((number, o["object_id"], *o["3d_location"],
                         *o["3d_bounding_box_scale"], *o["3d_bounding_box_rotation"]))
            box = np.full((len(cams), 4), np.nan, np.float32)
            for cam, b in o["2d_bounding_box_visible"].items():
                if cam in column:
                    box[column[cam]] = b
            boxes.append(box)
    rows = np.array(rows, float)
    order = np.argsort(rows[:, 0], kind="stable")
    rows = rows[order]
    classes, code = np.unique(names, return_inverse=True)
    return dict(
        frame=rows[:, 0].astype(np.int32), oid=rows[:, 1].astype(np.int32),
        cls=code[order].astype(np.int8), loc=rows[:, 2:5].astype(np.float32),
        dim=rows[:, 5:8].astype(np.float32), rot=rows[:, 8:11].astype(np.float32),
        box=np.array(boxes)[order], classes=classes, cams=np.array(cams))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        scene = Path(arg).expanduser()
        data = compact(scene)
        np.savez_compressed(scene / "gt.npz", **data)
        ids = {str(c): len(np.unique(data["oid"][data["cls"] == k])) for k, c in enumerate(data["classes"])}
        print(scene.name, "frames", len(np.unique(data["frame"])), "cams", len(data["cams"]), ids)
