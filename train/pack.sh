#!/bin/bash
# train/pack.sh: job.tgz for the training machine: these scripts, the labels of train/labels_hold and, if photos/photos.json is there (photos_pack.py), the real photos. Refuses labels that hold a scene of the final alert test.
set -eu; cd "$(dirname "$0")/.."; J=$(mktemp -d); trap 'rm -rf "$J"' EXIT; mkdir -p "$J/train/labels"
cp train/*.py train/*.sh train/PHOTOS.md "$J/train/"; cp train/labels_hold/* "$J/train/labels/"; P=${PHOTOS:-photos}; D=train
if cut -d, -f1-4 "$J/train/labels/frames.csv" | grep -qE 'Warehouse_0(08|09|17|18|19)'; then echo "a held-out scene is in the labels"; exit 1; fi
if [ -f "$P/photos.json" ]; then cp -R "$P" "$J/photos"; D="train photos"; else echo "no photos: rendered scenes and COCO people only"; fi
COPYFILE_DISABLE=1 tar czf job.tgz -C "$J" $D; ls -la job.tgz
