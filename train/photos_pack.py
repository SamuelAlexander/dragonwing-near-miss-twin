#!/usr/bin/env python3
"""Put the checked real photos into one folder for the training machine.     photos_pack.py <photo folder> <out folder>
Reads checked.jsonl (one line a picture: file, w, h, source, times (how often an epoch shows it), boxes [[x0, y0, x1, y1, "person" or "forklift"]]) and writes the pictures, at most 1280 px wide,
photos.json (COCO, two classes) and a count by source."""
import collections, json, sys
from pathlib import Path
from PIL import Image, ImageOps
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); images, notes, count = [], [], collections.defaultdict(collections.Counter)
for line in (src / "checked.jsonl").open():
    r = json.loads(line); im = ImageOps.exif_transpose(Image.open(src / r["file"])).convert("RGB"); assert im.size == (r["w"], r["h"]), r["file"]
    s = min(1280 / max(im.size), 1.0); size = tuple(round(v * s) for v in im.size); name = "photo_" + r["file"].replace("/", "_"); im.resize(size, Image.LANCZOS).save(out / name, quality=90)
    images.append(dict(id=len(images) + 1, file_name=name, width=size[0], height=size[1], source=r["source"], times=r["times"])); count[r["source"]]["pictures"] += 1; count[r["source"]]["shown an epoch"] += r["times"]
    for x0, y0, x1, y1, k in r["boxes"]:
        b = [round(max(v, 0) * s, 1) for v in (x0, y0)]; w, h = min(x1 * s, size[0]) - b[0], min(y1 * s, size[1]) - b[1]
        if w < 4 or h < 4: continue
        notes.append(dict(id=len(notes) + 1, image_id=len(images), category_id=["person", "forklift"].index(k) + 1, bbox=[*b, round(w, 1), round(h, 1)], area=round(w * h, 1), iscrowd=0)); count[r["source"]][k] += 1
(out / "photos.json").write_text(json.dumps(dict(images=images, annotations=notes, categories=[dict(id=1, name="person"), dict(id=2, name="forklift")])))
for k, v in count.items(): print(k, dict(v))
