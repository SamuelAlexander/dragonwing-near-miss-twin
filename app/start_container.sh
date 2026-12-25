#!/bin/bash
# Start Qualcomm's IMSDK 2.1 Python container for this project. On the board: app/start_container.sh
set -eu
NAME=qimsdk-twin; IMAGE=artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python:latest
HERE=$(cd "$(dirname "$0")/.." && pwd)
sudo docker rm -f $NAME >/dev/null 2>&1 || true
sudo docker run -d -t --net host --env-file /etc/docker/env/qimsdk.env -v "$HOME/Downloads/qimsdk_samples":/samples:ro \
  -v "$HERE":/home/qimsdk/twin -v /dev/shm:/dev/shm -w /home/qimsdk/twin --device qualcomm.com/device=qimsdk -h $NAME --name $NAME $IMAGE >/dev/null
echo "started $NAME"
