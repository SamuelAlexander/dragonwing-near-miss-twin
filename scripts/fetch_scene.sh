#!/bin/bash
# scripts/fetch_scene.sh [scene] [cameras...]: one scene of PhysicalAI-SmartSpaces (NVIDIA, CC BY 4.0) into ~/Datasets/smartspaces-2026, pinned to one version. Default: Warehouse_022 and its four cameras, 420 MB.
# "none" for the cameras fetches the calibration and the truth only, which is all train/make_labels.py needs.
# Safe to run again: files that are complete stay. Python: .venv/bin/python, or set PY.
set -eu; cd "$(dirname "$0")/.."; S=${1:-Warehouse_022}; [ $# -gt 0 ] && shift; C=("$@"); [ ${#C[@]} -gt 0 ] || C=(0000 0001 0002 0003)
case $S in Warehouse_02[012]) D=val;; Warehouse_02[3-9]) D=test;; *) D=train;; esac
OUT=${DATASETS:-$HOME/Datasets}/smartspaces-2026/$D/$S; mkdir -p "$OUT/videos"
URL=https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/d38193be60906679124732a4be9a6516821e2bed/MTMC_Tracking_2026/$D/$S
get() {
  head=$(curl -sfIL --retry 5 "$URL/$1") || { echo "not in the dataset: $D/$S/$1"; return 1; }; want=$(echo "$head" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n}')
  [ "$( (wc -c < "$OUT/$1") 2>/dev/null | tr -d ' ')" = "$want" ] || curl -fL --progress-bar --retry 5 -o "$OUT/$1" "$URL/$1"; echo "$1  $((want / 1000000)) MB"
}
get calibration.json; [ $D = test ] || get ground_truth.json; [ "${C[0]}" = none ] || for c in "${C[@]}"; do get "videos/Camera_$c.mp4"; done
[ $D = test ] || [ "$OUT/gt.npz" -nt "$OUT/ground_truth.json" ] || ${PY:-.venv/bin/python} scripts/gt_compact.py "$OUT"
echo "$OUT"
