#!/bin/bash
# Convert and mine every scene whose ground truth is complete; three at a time.
#   mine_all.sh <dataset folder>      one csv and one log per scene in results/truth/
cd "$(dirname "$0")/.."; D=$1; mkdir -p results/truth
one() { D=$1; s=$2; n=$(basename "$s")
  [ -f "$s/gt.npz" ] || .venv/bin/python scripts/gt_compact.py "$s" > "results/truth/$n.log" 2>&1 || exit 1
  .venv/bin/python scripts/mine_near_misses.py "$s" --csv "results/truth/$n.csv" > "results/truth/$n.mine.log" 2>&1; head -1 "results/truth/$n.mine.log"; }
export -f one
while read -r size p; do case $p in *ground_truth.json) [ "$(stat -f%z "$D/$p" 2>/dev/null)" = "$size" ] && dirname "$D/$p";; esac; done < "$D/urls.txt" |
  while read -r s; do [ -f "results/truth/$(basename "$s").csv" ] || echo "$s"; done | xargs -P 3 -I{} bash -c 'one "$0" "$1"' "$D" {}
