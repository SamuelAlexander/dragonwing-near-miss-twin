#!/bin/bash
# photos_openimages.sh <folder>: Open Images V7 pictures that people confirmed to show a forklift truck (/m/01jfkf), with author and license of each (CC BY 2.0).
# The big label lists are read as a stream and never stored.
set -eu; mkdir -p "$1"; cd "$1"; B=https://storage.googleapis.com/openimages
[ -f ids.csv ] || { for s in train val test; do curl -sSfL --retry 5 $B/v7/oidv7-$s-annotations-human-imagelabels.csv | LC_ALL=C grep -F "/m/01jfkf," | awk -F, -v s=$s '$4==1{print s","$1}' > $s.pos & done; wait; sort -u train.pos val.pos test.pos > ids.csv; }
cut -d, -f2 ids.csv | sort -u > want.txt
for u in v6/oidv6-train-images-with-labels-with-rotation.csv 2018_04/validation/validation-images-with-rotation.csv 2018_04/test/test-images-with-rotation.csv; do
  curl -sSfL --retry 5 $B/$u | LC_ALL=C grep -F -f want.txt > "$(basename $u .csv).meta" & done; wait; cat *.meta > list.csv
# About a third of them are in the public store; the rest exist only on Flickr and are left out.
sed "s/^val,/validation,/" ids.csv | tr , " " | xargs -n2 -P4 sh -c '[ -s oi_$1.jpg ] || curl -sfL --max-time 60 --retry 2 -o oi_$1.jpg https://open-images-dataset.s3.amazonaws.com/$0/$1.jpg' || true
wc -l ids.csv list.csv; ls oi_*.jpg | wc -l
