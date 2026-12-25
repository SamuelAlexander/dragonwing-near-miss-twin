#!/usr/bin/env python3
"""On the training machine: fetch each video, keep the planned frames, delete the video.
Adds 2017 COCO validation images with people (real photos) so the detector keeps seeing
real people next to rendered ones. Images holding a truck are skipped: COCO files some
forklifts under "truck". Then the real forklift photos of job/photos (photos_pack.py), as often as their source is worth.
prepare.py <labels folder> <data folder>"""
import csv, json, os, random, subprocess, sys, zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "d38193be60906679124732a4be9a6516821e2bed"
BASE = f"https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/{REV}/MTMC_Tracking_2026"
labels, data = Path(sys.argv[1]), Path(sys.argv[2])
for d in ("images", "annotations", "tmp"):
    (data / d).mkdir(parents=True, exist_ok=True)


def video(job):
    (split, scene, cam), rows = job
    rows = [(int(f), name) for f, name in rows]
    if all((data / "images" / n).exists() for _, n in rows):
        return 0
    tag = f"{scene}_{cam}"
    mp4, tmp = data / "tmp" / f"{tag}.mp4", data / "tmp" / tag
    tmp.mkdir(exist_ok=True)
    folder = "val" if split == "val" else "train"
    subprocess.run(["curl", "-sSfL", "--retry", "8", "--retry-all-errors", "-o", mp4, f"{BASE}/{folder}/{scene}/videos/{cam}.mp4"], check=True)
    first, step = rows[0][0], rows[1][0] - rows[0][0]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", mp4, "-vf",
                    f"select='gte(n,{first})*not(mod(n-{first},{step}))',scale=1280:720:flags=area",
                    "-vsync", "0", "-q:v", "3", tmp / "%05d.jpg"], check=True)
    files = sorted(tmp.glob("*.jpg"))
    assert len(files) == len(rows), (tag, len(files), len(rows))
    for f, (_, name) in zip(files, rows):
        f.rename(data / "images" / name)
    mp4.unlink(); tmp.rmdir()
    return len(rows)


jobs = defaultdict(list)
for r in csv.DictReader(open(labels / "frames.csv")):
    jobs[r["split"], r["scene"], r["camera"]].append((r["frame"], r["file"]))
with ThreadPoolExecutor(os.cpu_count()) as pool:
    done = 0
    for i, n in enumerate(pool.map(video, sorted(jobs.items()))):
        done += n
        if i % 20 == 0:
            print(f"video {i + 1}/{len(jobs)}, {done} new images", flush=True)

for url, name in (("http://images.cocodataset.org/zips/val2017.zip", "val2017.zip"),
                  ("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", "ann.zip")):
    if not (data / name).exists():
        subprocess.run(["curl", "-sSfL", "--retry", "8", "--retry-all-errors", "-o", data / name, url], check=True)
zipfile.ZipFile(data / "val2017.zip").extractall(data / "tmp")
coco = json.loads(zipfile.ZipFile(data / "ann.zip").read("annotations/instances_val2017.json"))
cat = {c["name"]: c["id"] for c in coco["categories"]}
truck = {a["image_id"] for a in coco["annotations"] if a["category_id"] == cat["truck"]}
people = defaultdict(list)
for a in coco["annotations"]:
    if a["category_id"] == cat["person"]:
        people[a["image_id"]].append(a)
crowd = {i for i, v in people.items() if any(a["iscrowd"] for a in v)}
train = json.loads((labels / "train.json").read_text())
size = {i["id"]: i for i in coco["images"]}
n_img, n_ann, added = len(train["images"]), len(train["annotations"]), 0
for i in sorted(set(people) - truck - crowd):
    src = data / "tmp" / "val2017" / size[i]["file_name"]
    dst = data / "images" / f"coco_{size[i]['file_name']}"
    if not dst.exists():
        os.link(src, dst)
    for _ in range(3):
        n_img += 1; added += 1
        train["images"].append(dict(id=n_img, file_name=dst.name, width=size[i]["width"], height=size[i]["height"]))
        for a in people[i]:
            n_ann += 1
            train["annotations"].append(dict(id=n_ann, image_id=n_img, category_id=1, bbox=a["bbox"], area=a["area"], iscrowd=0))
photos, pictures = Path(__file__).parent.parent / "photos", 0                      # real forklift photos, packed on the Mac
if (photos / "photos.json").exists():
    p = json.loads((photos / "photos.json").read_text()); notes = defaultdict(list)
    for a in p["annotations"]:
        notes[a["image_id"]].append(a)
    for im in p["images"]:
        dst = data / "images" / im["file_name"]
        if not dst.exists():
            os.link(photos / im["file_name"], dst)
        for _ in range(im["times"]):
            n_img += 1; pictures += 1
            train["images"].append(dict(id=n_img, file_name=dst.name, width=im["width"], height=im["height"]))
            for a in notes[im["id"]]:
                n_ann += 1; train["annotations"].append(dict(a, id=n_ann, image_id=n_img))
(data / "annotations/train.json").write_text(json.dumps(train))
(data / "annotations/val.json").write_text((labels / "val.json").read_text())
print("ready:", len(train["images"]), "train images,", added, "of them COCO people (each photo three times),", pictures, "real forklift photos, repeats counted", flush=True)
