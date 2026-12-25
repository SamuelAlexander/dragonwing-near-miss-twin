#!/bin/bash
# On the board, container running: the shipped 8-bit detector over whole videos, two at a time on each NPU core, as in the live app.
#   scripts/board_dets.sh <model.tflite> <out folder> <fps> <lowest confidence kept> VIDEO...      one <video name>.jsonl each; scripts/board_boxes.py makes npz files of them
set -u; cd "$(dirname "$0")/.."; M=$1 O=$2 FPS=$3 LOW=$4; shift 4; mkdir -p "$O"
core() { # core, then the videos it does, two at a time
  local c=$1; shift
  while [ $# -gt 0 ]; do
    local d="$O/.core$c" s="0=$1"; [ $# -gt 1 ] && s="$s 1=$2"; sudo rm -rf "$d"
    sudo docker exec qimsdk-twin python3 app/detect.py --core "$c" --model "$M" --fps "$FPS" --conf "$LOW" --save "$d" $s 2>/dev/null | grep "^camera" || echo "FAILED $s"
    sudo mv "$d/cam0.jsonl" "$O/$(basename "$1" .mp4).jsonl"; [ $# -gt 1 ] && { sudo mv "$d/cam1.jsonl" "$O/$(basename "$2" .mp4).jsonl"; shift; }; shift
  done; }
A=() B=(); while [ $# -gt 0 ]; do A+=("$1"); [ $# -gt 1 ] && { A+=("$2"); shift; }; shift; [ $# -gt 0 ] && { B+=("$1"); [ $# -gt 1 ] && { B+=("$2"); shift; }; shift; }; done
core 0 "${A[@]}" & [ ${#B[@]} -gt 0 ] && core 1 "${B[@]}" & wait; sha256sum "$M" | tee "$O/model.sha256"
