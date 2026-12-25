#!/usr/bin/env python3
"""From drafts to checked boxes.     photos_check.py <photo folder>
What we saw on the review sheets on 24 Dec 2026, as rules: which pictures to drop, which boxes are wrong. LOCO brings its own forklift boxes (good ones), people are drafts.
Needs drafts.jsonl, loco/picked.json, and for the web photos commons/list.csv, oi/*.meta, web_keep.txt and web_negative.txt. Writes checked.jsonl and train/photos_web.csv."""
import csv, html, json, re, sys
from pathlib import Path
root = Path(sys.argv[1]); rows = []


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return w / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w + 1e-9)


def best(boxes, limit):
    out = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(b, o) < limit for o in out): out.append(b)
    return out


def drafts(r, person, truck, twice=.6):
    people = [b[:5] for b in r["boxes"] if "person" in b[5] and b[4] >= person]; trucks = [b[:5] for b in r["boxes"] if re.search("fork|reach", b[5]) and b[4] >= truck]
    return [[*b[:4], "person"] for b in best(people, twice)], best(trucks, .5)


D = {r["file"]: r for r in map(json.loads, (root / "drafts.jsonl").open())}
def add(f, source, times, boxes): rows.append(dict(file="pics/" + f, w=D[f]["w"], h=D[f]["h"], source=source, times=times, boxes=boxes))


# LOCO: numbers are places in the list of pictures with a forklift. Dropped: a stacker with a mast filed under pallet trucks or not boxed, one truck filed both ways, a box on the ceiling, a face over the lens.
loco = json.loads((root / "loco/picked.json").read_text()); drop = {8, 16, 76, 104, 118, 119, 128, 176, 213, 218, 220, 222, 242, 265, 276, 277}; nobody = {250, 266, 273, 441}
for i, x in enumerate(x for x in loco if not x["neg"]):
    if i in drop: continue
    people = [] if i in nobody else drafts(D[x["file"]], .4, 1)[0]
    add(x["file"], "LOCO", 10, people + [[a[0], a[1], a[0] + a[2], a[1] + a[3], "forklift"] for k, a in x["boxes"] if k == "forklift"])
for x in loco:                                                                # 300 without any truck; where a truck was drafted it was a shelf, a pallet or a box
    if x["neg"]: add(x["file"], "LOCO, no truck", 4, drafts(D[x["file"]], .4, 1)[0])
# Factory camera: every second frame with a truck; two presses are not one, at (827, 195) and in the box PRESS
keep, PRESS = [], [361, 2, 459, 182]
for f in sorted(D):
    if not f.startswith("factory/"): continue
    people, trucks = drafts(D[f], .3, .35, .35); trucks = [b for b in trucks if b[3] - b[1] >= 60 and not (abs((b[0] + b[2]) / 2 - 827) < 12 and abs((b[1] + b[3]) / 2 - 195) < 25 and b[4] < .5) and iou(b, PRESS) < .7]
    if trucks: keep.append((f, people + [[*b[:4], "forklift"] for b in trucks]))
wrong = "3_te3_02 3_te4_05 3_tr10_07 3_tr14_08 3_tr17_02 3_tr21_07 3_tr23_01 3_tr28_04 3_tr2_10 3_tr5_01 7_te1_02 7_tr14_03 7_tr16_01".split()   # seen by eye: the box is on the load, a cart or a machine, or the truck has none
for f, boxes in keep[::2]:
    if Path(f).stem not in wrong: add(f, "Factory camera", 4, boxes)
# Web photos: only those in web_keep.txt (every truck in view well boxed) and web_negative.txt (a warehouse, no truck), picked on the sheets, and only with a license line. Their credits go to photos_web.csv.
read = lambda n: (root / n).read_text().split() if (root / n).exists() else []
credit = {"commons/" + r["file"]: (r["title"], r["author"], r["license"], r["page"]) for r in csv.DictReader((root / "commons/list.csv").open())} if (root / "commons/list.csv").exists() else {}
for m in (root / "oi").glob("*.meta"):                                       # Open Images' own columns: id, subset, picture, page, license, author's page, author, title
    credit |= {f"oi/oi_{r[0]}.jpg": (r[7], html.unescape(r[6]), {"https://creativecommons.org/licenses/by/2.0/": "CC BY 2.0"}[r[4]], r[3]) for r in csv.reader(m.open()) if len(r) > 7}
web = [(f, False) for f in read("web_keep.txt")] + [(f, True) for f in read("web_negative.txt")]; used = [(f, n) for f, n in web if f in credit]; print(len(web) - len(used), "web photos left out: no license line")
for f, empty in used:
    people, trucks = drafts(D[f], .35, .35); add(f, "Wikimedia Commons" if f.startswith("commons") else "Open Images", 5, people + [[*b[:4], "forklift"] for b in trucks if not empty])
with (Path(__file__).parent / "photos_web.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file", "title", "author", "license", "page"]); w.writerows([(Path(f).name, *credit[f]) for f, _ in used])
(root / "checked.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows)); print(len(rows), "pictures")
