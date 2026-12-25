#!/bin/bash
# The README's clips of recorded scenes, from the saved runs in runs/clips (scripts/scene_clip.sh): scene_clips.sh [busy miss quiet meet before live real heat]. In turn, never at once: each needs up to 1 GB. Run through offload.
set -eu; cd "$(dirname "$0")/.."; S=~/Datasets/smartspaces-2026 C=media/clips P=.venv/bin/python G=scripts/gif.sh
busy() { $P scripts/clip.py runs/clips/busy_020 $S/val/Warehouse_020 0000,0018,0009,0002 configs/building_a.json $C/busy --from 4 --to 10 --target=-61.5,-83,0.8 --orbit=20,-20,62 --show 0,1 --shapes 4x3,4x5,9x16 --say "0:Busy crossing: the floor turns red"; $G $C/busy_4x3.mp4 images/scenario-busy.gif; }
miss() { $P scripts/clip.py runs/clips/miss_017a $S/train/Warehouse_017 0000,0001,0002 configs/hall_b.json $C/miss --from 3 --to 9 --target=4,-14,0.5 --orbit=14,-60,50 --say "0:They pass 1.4 m apart. No warning"; $G $C/miss_4x3.mp4 images/miss.gif; }
quiet() { $P scripts/clip.py runs/clips/quiet_022 $S/val/Warehouse_022 0000,0001,0002,0003 configs/warehouse_022.json $C/quiet --from 2 --to 8 --target=-61.5,-83,0.8 --orbit=22,-20,58 --say "0:Nobody in danger, nothing rings"; $G $C/quiet_4x3.mp4 images/scenario-quiet.gif; }
meet() { $P scripts/explain.py meet runs/clips/catch_019 "runs/clips/catch_019/cam{}.mp4" $C/explain --scene $S/train/Warehouse_019 --cams 0000,0001,0002 --plan configs/hall_b.json --fps 30 --azimuth -60 --note "Synthetic scene, detections from the board"; $G $C/explain/meet_4x3.mp4 images/meet.gif; }
before() { $P scripts/before_after.py runs/clips/board_standin_false_warning/screen.mp4 13.5 runs/clips/after_022/screen.mp4 3.5 5 $C/before_after_4x3.mp4; $G $C/before_after_4x3.mp4 images/before-after.gif; }
live() { $P scripts/screen_clip.py runs/clips/live_board_020/screen.mp4 13.5 7 $C/live_16x9.mp4; $G $C/live_16x9.mp4 images/live.gif 960 12; }
real() { $P scripts/real_clip.py $S/test/Warehouse_026 runs/dets2_board $C/real_4x3.mp4 38.5 6 "A real warehouse, detections from the board"; $G $C/real_4x3.mp4 images/scenario-real.gif 720 8; }
heat() { $P scripts/heat_clip.py $S/val/Warehouse_020 runs/bd/020 020 0000,0018,0009,0002 configs/building_a.json -61.5,-78,0.5 40,-20,68 6 $C/heat_4x3.mp4; $G $C/heat_4x3.mp4 images/heat.gif; }
for c in ${*:-busy miss quiet meet before live real heat}; do $c; done
