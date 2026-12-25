#!/usr/bin/env python3
"""images/warnings.png from results/final/alerts.json: every near miss of the final test, how early it was warned about, scene by scene, with the false alarms beside it.
    STUDIO=~/Projects/studio  uv run --with matplotlib --with pillow --with numpy --with fonttools --with opencv-python-headless scripts/chart_warnings.py"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, os.path.join(os.path.expanduser(os.environ.get("STUDIO", "~/Projects/studio")), "brand"))
import charts as C, tokens as T
d = json.loads((ROOT / "results/final/alerts.json").read_text()); tot = d["total"]; S = d["scenes"]; px = C.px


def plot(fig, ax):
    bone, dim, copper = C.hexc(T.TEXT), C.hexc(T.TEXT_2), C.hexc(T.ACCENT); names = list(S)
    ax.set_xlim(-1.02, 4.25); ax.set_ylim(len(names) - .45, -.62); ax.grid(False); ax.set_yticks([]); ax.set_xticks([-.6, 0, 1, 2, 3], ["no warning", "0 s", "1 s", "2 s", "3 s"])
    ax.axvline(2, color=dim, lw=px(2), ls=(0, (4, 4))); ax.text(2.03, -.6, "target: 2 s", color=dim, fontsize=px(26), va="top"); ax.axvline(-.12, color=C.hexc(T.LINE), lw=px(2))
    for r, n in enumerate(names):
        s = S[n]; lead = sorted(s["lead_s"]); last = -9; up = 0
        ax.text(4.2, r - .08, f"{s['caught']} of {s['near_misses']}", color=bone, fontsize=px(40), ha="right", va="center", weight="bold")
        ax.text(4.2, r + .26, f"{s['false']} false", color=dim, fontsize=px(26), ha="right", va="center")
        for v in lead:                                                  # dots that would touch go one step up
            up = up + 1 if v - last < .1 else 0; last = v; ax.plot(v, r + .1 - .2 * up, "o", ms=px(26), color=copper if v >= 2 else bone, mec=C.hexc(T.PETROL), mew=px(2))
        for i in range(len(s["missed"])): ax.plot(-.9 + .18 * i, r + .1, "o", ms=px(24), mfc="none", mec=dim, mew=px(3))
        ax.text(-.95, r - .22, "Scene " + n[-3:], color=bone, fontsize=px(28), va="center")
        if r: ax.axhline(r - .5, color=C.hexc(T.LINE), lw=px(1.5))
    ax.set_xlabel("how long before the closest moment the warning came", color=dim, fontsize=px(26))


C.chart(str(ROOT / "images/warnings.png"), f"{tot['caught']} of {tot['near_misses']} near misses caught, {tot['false']} false alarms", f"Synthetic scenes, {tot['minutes']:.0f} minutes, scored once. Each dot is a near miss; median warning {tot['lead_to_closest_s']} s",
        ["Boxes from the IQ-9075, settings frozen before the run", "PhysicalAI-SmartSpaces, NVIDIA, CC BY 4.0"], plot, seed=7, left=20)
