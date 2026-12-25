#!/bin/bash
# On the Colab machine: the videos the detector is run on after training (026, 021, 020).
B=https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/resolve/d38193be60906679124732a4be9a6516821e2bed/MTMC_Tracking_2026
cd /content; mkdir -p vid; : > vid/fetch.log
for s in test/Warehouse_026:"0000 0001 0002 0003" val/Warehouse_021:"0000 0001 0002 0003 0004 0005 0009 0010 0011 0012 0013 0015 0016 0017 0018 0019" val/Warehouse_020:"0000 0001 0002 0003 0004 0005 0009 0010 0011 0012 0013 0015 0016 0017 0018 0019"; do
  p=${s%%:*}; d=vid/$(basename $p)/videos; mkdir -p $d
  for c in ${s#*:}; do echo "$B/$p/videos/Camera_$c.mp4 $d/Camera_$c.mp4"; done
done | xargs -P 4 -L 1 sh -c '[ -f $1 ] || { curl -sSfL --retry 8 --retry-all-errors -o $1.part $0 && mv $1.part $1; }' >> vid/fetch.log 2>&1
echo done >> vid/fetch.log
