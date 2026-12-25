#!/bin/bash
# The README's three clips of the staged blind corner: hero, sight, replay. Needs runs/clips/staged_corner (scripts/staged_boxes.py) and its log (scripts/live_check.sh staged_corner --saved ...). Heavy: run through offload. staged_clips.sh hero makes only the hero.
set -eu; cd "$(dirname "$0")/.."; O=runs/clips/staged_corner; P=configs/warehouse_022.json; C=0000,0001,0002,0003; Y=.venv/bin/python N="Staged scene, simulated detections"
hero() {      # the sentences follow the app: warning at 1.62 s, the driver's view open from 2.62 s, closest from 4.12 s and "now" on its chip from 4.75 s; the clip starts at 0.375 s, with a box in every view, and holds 2 s at the warning
$Y scripts/clip.py $O $O/scene $C $P media/clips/hero --from 0.375 --to 5.95 --fps 24 --target=-65.6,-81.3,0.5 --orbit=16.5,-35,55 --stop 1.25:2.0 --note "$N" \
  --say "0:Cameras 1 and 2: a forklift. 3 and 4: a worker" --say "1.25:The floor turns red. Neither can see the other" --say "4.25:Now the driver can see the worker" --say "6.375:They pass 0.5 m apart"
scripts/gif.sh media/clips/hero_4x3.mp4 images/hero.gif 800 12; }
hero; [ "${1:-}" = hero ] && exit
$Y scripts/explain.py sight $O "$O/cam{}.mp4" media/clips --fps 24 --scene $O/scene --cams $C --plan $P --note "$N"
$Y app/replay.py --log runs/check/staged_corner/live.jsonl --plan $P --out runs/replay_corner_clean.mp4 --before 1.5 --after 2.4
WIDE=1 $Y scripts/mark_clip.py runs/replay_corner_clean.mp4 0.6 8 media/clips/replay_16x9.mp4 "$N"
[ -f runs/replay_staged_clean.mp4 ] && $Y scripts/mark_clip.py runs/replay_staged_clean.mp4 3.7 6.5 media/clips/replay_staged_4x3.mp4 "$N"
scripts/gif.sh media/clips/sight_4x3.mp4 images/sight.gif 720 10
scripts/gif.sh media/clips/replay_16x9.mp4 images/replay.gif 720 10; scripts/gif.sh media/clips/replay_staged_4x3.mp4 images/replay-staged.gif 640 10
