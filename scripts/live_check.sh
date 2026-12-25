#!/bin/bash
# The whole live app on this computer with stand-in detectors: scripts/live_check.sh <name> <feed.py flags...>
# Writes runs/check/<name>/{live.txt,live.jsonl,mqtt.txt,screen.mp4}. LIVE= adds flags for app/live.py.
set -u; cd "$(dirname "$0")/.."; NAME=$1; shift; OUT=runs/check/$NAME; mkdir -p "$OUT"; rm -f "$OUT"/*
FPS=30; P=; for w in "$@"; do [ "$P" = --fps ] && FPS=$w; P=$w; done      # the app must count time as the feeder does
SOCK=/tmp/twin_$NAME.sock; RING=/tmp/twin_$NAME.ring; PORT=$((20000 + RANDOM % 20000)); SCENE=${SCENE:-$(ls -d ~/Datasets/smartspaces-2026/*/Warehouse_022)}
printf 'listener %s 127.0.0.1\nallow_anonymous true\n' $PORT > "$OUT/broker.conf"; "$(which mosquitto || echo /usr/sbin/mosquitto)" -c "$OUT/broker.conf" > "$OUT/broker.txt" 2>&1 & BROKER=$!
sleep .5; mosquitto_sub -p $PORT -t 'twin/#' -v > "$OUT/mqtt.txt" & SUB=$!
.venv/bin/python app/live.py --scene "$SCENE" --plan configs/warehouse_022.json --cams 0000,0001,0002,0003 --from "$SOCK" --pictures "$RING" --mqtt 127.0.0.1:$PORT --log "$OUT/live.jsonl" --video "$OUT/screen.mp4" --fps $FPS ${LIVE:-} > "$OUT/live.txt" 2>&1 & LIVEPID=$!
for i in $(seq 60); do grep -q ready "$OUT/live.txt" && break; sleep .25; done
.venv/bin/python scripts/feed.py --to "$SOCK" --pictures "$RING" --scene "$SCENE" "$@"; wait $LIVEPID; CODE=$?; sleep .3; kill $SUB $BROKER; rm -f "$SOCK" "$RING"; cat "$OUT/live.txt"; echo "MQTT: $(grep -c ^twin/alert "$OUT/mqtt.txt") alerts, $(grep -c ^twin/status "$OUT/mqtt.txt") status"; exit $CODE
