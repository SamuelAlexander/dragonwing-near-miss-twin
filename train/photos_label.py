#!/usr/bin/env python3
"""Draft boxes for photos that come without them: people and forklifts, by Grounding DINO (IDEA-Research, Apache-2.0).
    photos_label.py <folder of pictures> <out.jsonl> [--size 800]        resumes; every draft is then checked by eye on sheets
One line a picture: file, width, height, boxes [[x0, y0, x1, y1, score, name]]."""
import argparse, json, time
from pathlib import Path
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
NAME, REV = "IDEA-Research/grounding-dino-base", "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
ASK = "a person. a forklift. a reach truck. a pallet jack. a car. a truck."                    # the last three soak up what is not a forklift


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--size", type=int, default=800); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    pro = AutoProcessor.from_pretrained(NAME, revision=REV); model = AutoModelForZeroShotObjectDetection.from_pretrained(NAME, revision=REV).to(dev).eval()
    done = {json.loads(l)["file"] for l in a.out.open()} if a.out.exists() else set()
    todo = [f for f in sorted(a.folder.rglob("*.jpg")) if str(f.relative_to(a.folder)) not in done]; todo = todo[:a.limit] if a.limit else todo; t0 = time.time()
    with a.out.open("a") as fh, torch.no_grad():
        for n, f in enumerate(todo):
            try: im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            except Exception as e: print("unreadable", f, e); continue
            x = pro(images=im, text=ASK, return_tensors="pt", size=dict(shortest_edge=a.size, longest_edge=1333)).to(dev); o = model(**x)
            r = pro.post_process_grounded_object_detection(o, x.input_ids, threshold=.25, text_threshold=.2, target_sizes=[im.size[::-1]])[0]
            boxes = [[*(round(v, 1) for v in b), round(s, 3), l] for b, s, l in zip(r["boxes"].tolist(), r["scores"].tolist(), r.get("text_labels", r["labels"]))]
            fh.write(json.dumps(dict(file=str(f.relative_to(a.folder)), w=im.size[0], h=im.size[1], boxes=boxes)) + "\n"); fh.flush()
            if n % 50 == 0: print(n, len(todo), f"{(time.time() - t0) / (n + 1):.2f} s a picture", flush=True)


if __name__ == "__main__":
    main()
