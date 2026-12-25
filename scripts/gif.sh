#!/bin/bash
# scripts/gif.sh <clip.mp4> <out.gif> [width 800] [fps 12]: a README GIF with its own palette
W=${3:-800} F=${4:-12}; ${FFMPEG:-ffmpeg} -v error -y -i "$1" -filter_complex "fps=$F,scale=$W:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" "$2"; ls -la "$2" | awk '{print $NF, $5 / 1e6, "MB"}'
