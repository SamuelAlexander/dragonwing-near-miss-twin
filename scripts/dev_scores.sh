#!/bin/bash
# Score the four development scenes in parallel with simulated boxes. dev_scores.sh <train folder>
cd "$(dirname "$0")/.."; mkdir -p results/dev
for s in 0 2 4 6; do ( C=results/dev/cams_00$s.txt
  [ -s $C ] || .venv/bin/python scripts/pick_cameras.py "$1/Warehouse_00$s" | sed -n 2p | grep -oE "'[0-9]{2}'" | tr -d "'" | paste -sd, - > $C
  .venv/bin/python scripts/score_alerts.py "$1/Warehouse_00$s" --cams "$(cat $C)" --json results/dev/sim_00$s.json > results/dev/sim_00$s.txt 2>&1 ) & done; wait; cat results/dev/sim_00?.txt
