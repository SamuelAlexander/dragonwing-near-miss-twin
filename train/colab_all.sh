#!/bin/bash
# On the Colab machine, everything in one go: images, training, then boxes on every video we need and AP by recording. Safe to start again: finished parts are skipped, training resumes at the last epoch.
cd /content; say() { echo "STEP $(date +%T) $*"; }
[ -f data/annotations/train.json ] || { say images; bash setup.sh || { say FAILED images; exit 1; }; }
echo "ready: again"; (bash job/train/fetch_videos.sh </dev/null >/dev/null 2>&1 &)
trained() { python -c 'import sys, torch; sys.exit(torch.load("runs/s960/ema.pth", map_location="cpu", weights_only=False)["epoch"] != 4)' 2>/dev/null; }      # epochs count from 0
if ! trained; then say training
  python job/train/train.py --data data --out runs/s960 --epochs 5 --no-aug 2 --batch 24 --workers 8 --resume || { say FAILED training; exit 1; }; fi
trained || { say FAILED no fifth epoch; exit 1; }
[ -f s1vid.tgz ] || { python job/train/calib.py data; say "TRAINED: /content/runs/s960/ema.pth and /content/calib.tgz"; say ALL DONE; exit; }      # the rest makes boxes for our own checks
say videos; for i in $(seq 120); do tail -n 1 vid/fetch.log | grep -q ^done && break; sleep 5; done
n=$(ls vid/Warehouse_02[016]/videos/*.mp4 | wc -l); [ "$n" -eq 36 ] || { say "FAILED videos: $n of 36"; exit 1; }
say boxes; D="python job/train/detect.py --weights runs/s960/ema.pth --out dets"; mkdir -p vid/s1/videos; tar xzf s1vid.tgz -C vid/s1/videos
$D --every 1 vid/s1/videos/*.mp4 && $D --every 2 vid/Warehouse_026/videos/*.mp4 vid/Warehouse_021/videos/*.mp4 vid/Warehouse_020/videos/*.mp4 || { say FAILED boxes; exit 1; }
tar czf dets.tgz dets; say "DETS DONE $(ls dets | wc -l) files"
python job/train/ap_by.py data runs/s960/ema.pth ap_by.json || { say FAILED ap; exit 1; }
say ALL DONE
