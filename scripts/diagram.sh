#!/bin/bash
# scripts/diagram.sh <screen.mp4 of the live app> <seconds> <seconds to closest, as that screen shows>: draws images/how-it-works.png and its phone version with the four cameras and the screen as the app showed them at that moment.
set -eu; cd "$(dirname "$0")/.."; V=$1 T=$2; A=images/src/assets; B=~/Projects/studio/brand/tools; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
if [ "$V" != - ]; then                                   # "-" keeps the pictures of last time
ffmpeg -v error -y -ss "$T" -i "$V" -frames:v 1 "$W/s.png"
for i in 0 1 2 3; do ffmpeg -v error -y -i "$W/s.png" -vf "crop=480:270:0:$((270 * i))" -q:v 2 $A/cam$((i + 1)).jpg & done
ffmpeg -v error -y -i "$W/s.png" -vf scale=960:-1 -q:v 2 $A/screen.jpg; wait
fi
G=$A/ground-low-1080x1350.png; [ -f $G ] || { echo "{\"assets\":[{\"kind\":\"ground\",\"name\":\"low\",\"size\":[1080,1350],\"out\":\"$PWD/$G\"}]}" > "$W/ground.json"; $B/render.py "$W/ground.json"; }
page() { sed "s/@CLOSEST@/$C/" images/src/$1.html > images/src/.$1.html; echo "{\"url\":\"file://$PWD/images/src/.$1.html\",\"out\":\"$W/$1.png\",\"w\":$2,\"h\":$3}"; }
C=$3; echo "[$(page how-it-works 1600 1200),$(page how-it-works-phone 1080 1350)]" > "$W/shots.json"; /opt/homebrew/bin/node $B/shoot.mjs "$W/shots.json"; rm images/src/.how-it-works*.html
mark() { echo "{\"kind\":\"mark\",\"src\":\"$W/$1.png\",\"out\":\"$PWD/images/$1.png\"}"; }
echo "{\"assets\":[$(mark how-it-works),$(mark how-it-works-phone)]}" > "$W/mark.json"; $B/render.py "$W/mark.json"
