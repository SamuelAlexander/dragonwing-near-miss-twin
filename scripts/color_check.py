#!/usr/bin/env python3
"""Do the 3D truck and vest carry the colors of the footage?  color_check.py <log> <videos folder pattern with {}> <out.jpg> [frame ...]
Draws the live screen at some frames of a saved run, with the camera pictures and boxes left as the app had them."""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from twin.pictures import SIZE
from twin.render3d import driver_seat, orbit
from twin.screen import Screen

log, videos, out, *want = sys.argv[1:]
rows = {r["frame"]: r for r in map(json.loads, open(log))}; alert = next((f, e) for f, r in rows.items() for e in r["alerts"])
want = [int(w) for w in want] or [alert[0], alert[0] + 45]
screen = Screen(json.loads((ROOT / "configs/warehouse_022.json").read_text())); made = []
for f in want:
    tiles = []
    for c in range(4):
        v = cv2.VideoCapture(str(Path(videos.format(c)).expanduser())); v.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = v.read()
        tiles.append((cv2.cvtColor(cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGBA) if ok else None, []))
    s = rows[f]["state"]; truck = next((o for o in s["objects"] if o["kind"] == "forklift"), None)
    made.append(screen.draw(s, orbit((*alert[1]["where"], .5), 25, -75, 30), tiles, {}))
    if truck: made.append(screen.draw(s, driver_seat(truck), tiles, {}))
# the same moment with a heat map of seven warnings: does the amber stay apart from the yellow truck?
from twin.heat import HeatMap                     # noqa: E402
heat = HeatMap(json.loads((ROOT / "configs/warehouse_022.json").read_text())["floor"]); at = np.array(alert[1]["where"])
for step in ((0, 0), (.4, 0), (0, .3), (4, 0), (-3, .5), (0, 6), (.5, 6)): heat.add(at + step)
screen.view.set_heat(heat.level(), heat.rect)
made.append(screen.draw(dict(s, heat=1.0, conflicts=[]), orbit((*at, .5), 25, -75, 30), tiles, {}))
cv2.imwrite(out, cv2.cvtColor(np.vstack(made), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out, want, alert[1])
