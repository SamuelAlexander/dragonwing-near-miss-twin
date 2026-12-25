#!/bin/bash
# images/floor.gif: scene 019 from the board's saved boxes (runs/clips/catch_019, made by scripts/scene_clip.sh). Heavy: run through offload.
set -eu; cd "$(dirname "$0")/.."; O=runs/clips/catch_019
.venv/bin/python scripts/explain.py floor $O "$O/cam{}.mp4" media/clips/explain --scene ~/Datasets/smartspaces-2026/train/Warehouse_019 --cams 0000,0001,0002 --plan configs/hall_b.json --fps 30 --azimuth -60 --note "Synthetic scene, detections from the board"
scripts/gif.sh media/clips/explain/floor_4x3.mp4 images/floor.gif 760
