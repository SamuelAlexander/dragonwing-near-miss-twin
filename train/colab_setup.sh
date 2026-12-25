#!/bin/bash
# Runs on the Colab machine: YOLOX at the pinned commit, its weights, and the images.
set -eu; cd /content
pip install -q loguru tabulate pycocotools thop psutil tqdm 2>&1 | tail -1
[ -d YOLOX ] || { git clone -q https://github.com/Megvii-BaseDetection/YOLOX; git -C YOLOX checkout -q 6ddff4824372906469a7fae2dc3206c7aa4bbaee; }
[ -f yolox_s.pth ] || curl -sSfL -o yolox_s.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1
mkdir -p job; tar xzf job.tgz -C job
python job/train/prepare.py job/train/labels data
