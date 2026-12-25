#!/bin/bash
# The live app on a moment of a recording, from the board's saved boxes, filmed: scripts/scene_clip.sh <name> <scene> <cameras> <rack map> <first second> <seconds> <x,y,z looked at> <distance,azimuth,elevation as live.py --orbit>
# Boxes: runs/bd/<folder>/<scene>_<camera>.jsonl (scripts/board_dets.sh). Only the needed seconds of video are fetched, at 960 x 540. Writes runs/clips/<name>/{screen.mp4,live.jsonl,live.txt}.
set -eu; cd "$(dirname "$0")/.."; N=$1 S=$2 C=$3 PLAN=$4 T=$5 L=$6 AT=$7 ORBIT=$8; O=runs/clips/$N; mkdir -p "$O"; case $S in 02[012]) D=val;; 02?) D=test;; *) D=train;; esac
SCENE=$(ls -d ~/Datasets/smartspaces-2026/$D/Warehouse_$S); U=https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/d38193be60906679124732a4be9a6516821e2bed/MTMC_Tracking_2026/$D/Warehouse_$S/videos
i=0; V=(); pids=(); for c in $(echo $C | tr , ' '); do v=$O/cam$i.mp4; V+=("$v"); if [ ! -s "$v" ]; then src=$SCENE/videos/Camera_$c.mp4; [ -f "$src" ] || src=$U/Camera_$c.mp4
  ffmpeg -v error -y -ss $T -i "$src" -t $L -vf scale=960:540:flags=area -r 30 -c:v libx264 -crf 16 -preset veryfast -an "$v" & pids+=($!); fi; i=$((i + 1)); done
[ ${#pids[@]} -eq 0 ] || for p in "${pids[@]}"; do wait $p; done
.venv/bin/python - "$O" "$S" "$C" "$T" "$L" <<'P'
import json, sys; from pathlib import Path
o, s, cams, t, n = sys.argv[1:]; a = round(float(t) * 30); b = a + round(float(n) * 30)
for i, c in enumerate(cams.split(",")):
    f = next(Path("runs/bd").glob(f"*/{s}_{c}.jsonl")); rows = [json.loads(l) for l in f.open()]; first = min(r["frame"] for r in rows)
    Path(o, f"cam{i}.jsonl").write_text("".join(json.dumps(dict(cam=i, frame=r["frame"] - first - a, t=0, boxes=[b for b in r["boxes"] if b[1] >= .1])) + "\n" for r in rows if a <= r["frame"] - first < b))
P
K=/tmp/clip_$N.sock R=/tmp/clip_$N.ring; rm -f "$O/live.txt"
.venv/bin/python app/live.py --scene "$SCENE" --plan "$PLAN" --cams "$C" --from "$K" --pictures "$R" --log "$O/live.jsonl" --video "$O/screen.mp4" --fps 30 --target="$AT" --orbit="$ORBIT" ${LIVE:-} > "$O/live.txt" 2>&1 & P=$!
for k in $(seq 80); do grep -q ready "$O/live.txt" && break; sleep .25; done
.venv/bin/python scripts/feed.py --to "$K" --pictures "$R" --saved "$O" --videos "${V[@]}"; wait $P || true; rm -f "$K" "$R"; tail -3 "$O/live.txt"
