#!/usr/bin/env python3
"""Every ratio, size and duration the README states, worked out from the raw result files: results/readme_numbers.json.     readme_numbers.py [--sizes]   (--sizes asks the dataset's server again)"""
import json, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"; load = lambda p: json.loads((R / p).read_text()); out = R / "readme_numbers.json"; old = json.loads(out.read_text()) if out.exists() else {}; n = {}
a = load("final/alerts.json"); n["final test caught"] = f"{a['total']['caught']} of {a['total']['near_misses']}"
for k, s in a["scenes"].items(): n[f"{k} caught"] = f"{s['caught']} of {s['near_misses']}"
for name, f in (("board", "gate4_second_board.json"), ("trained model", "gate4_second.json"), ("first detector", "gate4_first.json")):
    c = load(f)["cameras"].values(); add = lambda k: sum(v[k] for v in c); n[f"real truck, {name}"] = f"{add('truck_hit')} of {add('truck_frames')}"; n[f"walkers, {name}"] = f"{add('walkers_hit')} of the {add('walkers')}"
for k, s in load("stray_people_026.json")["spots"].items(): n[f"{k}, boxed"] = f"{s['person_boxed_in']} of {s['frames']}"; n[f"{k}, shown"] = f"{s['app_shows_a_person_there_in']} of {s['frames']}"
log = (R / "dev/train_second_detector.log").read_text(); sec = lambda t: sum(int(x) * w for x, w in zip(t.split(":"), (3600, 60, 1))); n["training"] = f"{(sec(re.search(r'(\S+) epoch 5 val', log)[1]) - sec(re.search(r'STEP (\S+) training', log)[1])) / 3600:.2f} hours"
n["farthest person from a camera that sees them"] = f"{max(v['person_to_nearest_camera_that_sees_them_max_m'] for k, v in load('final/test_size.json').items() if k != 'Warehouse_020')} m"
size, close, wide = load("final/test_size.json"), [], []                  # every crossing of the final test: how close it came, caught or missed
for k, v in a["scenes"].items():
    for t, gap in size[k]["closest_gap_m"].items(): (wide if float(t) in v["missed"] else close).append(gap)
n["crossings under 1.1 m, caught"] = f"{sum(g < 1.1 for g in close)} of {sum(g < 1.1 for g in close + wide)}"; n["closest gaps of the missed ones"] = f"{min(wide)} to {max(wide)} m"; n["closest gaps of the caught ones"] = f"{min(close)} to {max(close)} m"
if "--sizes" in sys.argv:
    B = "https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/d38193be60906679124732a4be9a6516821e2bed/MTMC_Tracking_2026/"
    size = lambda f: int(urllib.request.urlopen(urllib.request.Request(B + f, method="HEAD"), timeout=20).headers["content-length"])
    for s, cams in (("Warehouse_022", range(4)), ("Warehouse_020", [1])):
        with ThreadPoolExecutor(6) as ex: n[f"download {s}"] = f"{sum(ex.map(size, [f'val/{s}/calibration.json', f'val/{s}/ground_truth.json', *(f'val/{s}/videos/Camera_{c:04d}.mp4' for c in cams)])) / 1e6:.0f} MB"
    truth = [f"{'val' if i == 20 else 'train'}/Warehouse_{i:03d}/{f}.json" for i in (0, 2, 4, 6, *range(10, 17), 20) for f in ("calibration", "ground_truth")]
    with ThreadPoolExecutor(6) as ex: n["download the truth of step 2"] = f"{sum(ex.map(size, truth)) / 1e9:.1f} GB"
else: n.update({k: v for k, v in old.items() if k.startswith("download")})
out.write_text(json.dumps(n, indent=1) + "\n"); print(json.dumps(n, indent=1))
