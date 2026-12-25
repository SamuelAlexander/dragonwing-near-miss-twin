#!/bin/bash
# Everything at once on the board, for gate 3: four files at camera speed, two NPU cores, tracking, 3D view.
#   app/run_all.sh <model.tflite> <kinds> <out folder> [extra detect.py flags]      LIVE="--mqtt localhost --video x.mp4" adds live.py flags
#   Another recording: CLIPS=<folder with cam0..3.mp4 and calibration.json> PLAN=<rack map> CAMS=<its four cameras>
set -u
cd "$(dirname "$0")/.."; MODEL=$1; KINDS=$2; OUT=$3; shift 3; mkdir -p "$OUT"; rm -f "$OUT"/*.txt; RING=/dev/shm/twin_pictures; CLIPS=${CLIPS:-runs/board}; sudo rm -f $RING
echo "SoC before: $(cat /sys/class/thermal/thermal_zone0/temp), governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" > "$OUT/board.txt"
.venv/bin/python app/live.py --backend egl --scene "$CLIPS" --plan "${PLAN:-configs/warehouse_022.json}" --cams "${CAMS:-0000,0001,0002,0003}" --from "$PWD/runs/twin.sock" --pictures "$RING" ${LIVE:-} --log "$OUT/live.jsonl" > "$OUT/live.txt" 2>&1 & LIVE=$!
for i in $(seq 40); do grep -q ready "$OUT/live.txt" 2>/dev/null && break; sleep .3; done
START=$(awk '{print $1 + 8}' /proc/uptime)      # monotonic clock; the models need about 5 s to load
det() { sudo docker exec qimsdk-twin python3 app/detect.py --core "$1" --model "$MODEL" --kinds "$KINDS" --to runs/twin.sock --pictures "$RING" --live --start-at "$START" "${@:2}"; }
det 0 0="$CLIPS/cam0.mp4" 1="$CLIPS/cam1.mp4" "$@" > "$OUT/core0.txt" 2>&1 & A=$!
det 1 2="$CLIPS/cam2.mp4" 3="$CLIPS/cam3.mp4" "$@" > "$OUT/core1.txt" 2>&1 & B=$!
sleep 20; top -b -n 1 -d 5 | sed -n '1,14p' >> "$OUT/board.txt"
wait $A $B $LIVE; echo "SoC after: $(cat /sys/class/thermal/thermal_zone0/temp)" >> "$OUT/board.txt"
grep -h "^camera" "$OUT/core0.txt" "$OUT/core1.txt"; tail -1 "$OUT/live.txt"; grep -E "SoC|Cpu|python|v4l2" "$OUT/board.txt" | head -8
