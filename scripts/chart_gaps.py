#!/usr/bin/env python3
"""images/gaps.png: the final test's 20 near misses by how close the two came, caught or missed. From results/final/{alerts,test_size}.json.
    STUDIO=~/Projects/studio  uv run --with matplotlib --with pillow --with numpy --with fonttools --with opencv-python-headless scripts/chart_gaps.py"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand"))
import charts as C, tokens as T
load = lambda n: json.loads((ROOT / "results/final" / n).read_text()); S, size, px = load("alerts.json")["scenes"], load("test_size.json"), C.px; LIMIT, SURE = 1.5, 1.1
E = sorted((g, float(t) not in s["missed"]) for n, s in S.items() for t, g in size[n]["closest_gap_m"].items()); got, lost = [g for g, ok in E if ok], [g for g, ok in E if not ok]
assert len(got) == sum(s["caught"] for s in S.values()) and all(ok for g, ok in E if g < SURE); near = sum(g < SURE for g, _ in E)


def plot(fig, ax):
    bone, dim, copper = C.hexc(T.TEXT), C.hexc(T.TEXT_2), C.hexc(T.ACCENT); ax.set_xlim(.6, 1.56); ax.set_ylim(-.75, 1.95); ax.grid(False)
    ax.set_yticks([0, 1], ["Missed", "Caught"], fontsize=px(34), color=bone); ax.set_xticks([.7, .9, 1.1, 1.3, 1.5], ["0.7 m", "0.9 m", "1.1 m", "1.3 m", "1.5 m"])
    ax.axvline(SURE, color=dim, lw=px(2), ls=(0, (4, 4))); ax.axvline(LIMIT, color=dim, lw=px(2), ls=(0, (4, 4))); ax.text(LIMIT - .01, -.7, "my limit", color=dim, fontsize=px(26), ha="right", va="bottom")
    for y, row in ((1, got), (0, lost)):
        last, up = -9, 0
        for g in row:                                                    # dots that would touch go one step up
            up = up + 1 if g - last < .024 else 0; last = g
            ax.plot(g, y + .2 * up, "o", ms=px(30), color=copper if y else "none", mec=C.hexc(T.PETROL) if y else bone, mew=px(2 if y else 3.5))
    ax.text(.62, 1.9, f"Under {SURE} m: {near} of {near} caught", color=bone, fontsize=px(32), weight="bold", va="top"); ax.text(1.12, 1.9, f"Above: {len(got) - near} of {len(E) - near}", color=bone, fontsize=px(32), weight="bold", va="top")
    ax.set_xlabel("closest gap between the person and the forklift's outline", color=dim, fontsize=px(26))


C.chart(str(ROOT / "images/gaps.png"), f"The {len(E) - len(got)} it missed were over {SURE} m apart", f"The {len(E)} near misses of the final test, by how close the two came. Looked at after the score",
        ["Synthetic scenes 017 to 019, boxes from the IQ-9075", "PhysicalAI-SmartSpaces, NVIDIA, CC BY 4.0"], plot, seed=7, left=170); print(near, len(got) - near, len(E) - near, lost)
