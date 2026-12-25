#!/usr/bin/env python3
"""The detector's boxes on a scene's own frames, for judging by eye (gate 4).
    contact_sheet.py <scene folder> --dets runs/dets --out results/gate4.jpg [--rows 5] [--conf 0.35] [--cams 0000,0001] [--film out.mp4]
One column per camera, one row per moment, evenly spread, so no frame is picked for looking good. --film writes every detected frame
of all cameras in one 2 x 2 video. Blue is a forklift, white a person; the number is the confidence. On the moments with
hand-marked heads (configs/heads_026.json) every head is blurred; elsewhere only the heads the detector boxed, so don't publish those."""
import argparse, subprocess
from pathlib import Path
import cv2, numpy as np
from hide_heads import MARKS, hide, hide_heads, marked
COLOR = ((238, 244, 242), (255, 158, 30))        # person, forklift, as BGR


def draw(img, d, frame, conf, scale, camera=None):
    if camera is not None and marked(frame): hide(img, camera, frame)
    else: hide_heads(img, d["box"][(d["frame"] == frame) & (d["conf"] >= .25) & (d["cls"] == 0)])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA); m = (d["frame"] == frame) & (d["conf"] >= conf)
    for k, s, b in zip(d["cls"][m], d["conf"][m], d["box"][m] * scale):
        x0, y0, x1, y1 = b.round().astype(int).tolist(); cv2.rectangle(img, (x0, y0), (x1, y1), COLOR[k], 2)
        cv2.putText(img, f"{s:.2f}", (x0, max(y0 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(img, f"{s:.2f}", (x0, max(y0 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, .42, COLOR[k], 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene", type=Path); ap.add_argument("--dets", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--conf", type=float, default=.35); ap.add_argument("--cams"); ap.add_argument("--film"); a = ap.parse_args(); scene = a.scene.expanduser()
    films = sorted((scene / "videos").glob("*.mp4")); films = [f for f in films if not a.cams or f.stem[-4:] in a.cams.split(",")]; cols = []
    boxes = {f: dict(np.load(a.dets / f"{scene.name}_{f.stem}.npz")) for f in films}
    for f in films:
        d, cap, col = boxes[f], cv2.VideoCapture(str(f)), []; picks = d["frames"][np.linspace(0, len(d["frames"]) - 1, a.rows + 2).round().astype(int)[1:-1]]
        for p in picks.tolist():
            cap.set(cv2.CAP_PROP_POS_FRAMES, p); ok, img = cap.read(); assert ok, (f, p); col.append(draw(img, d, p, a.conf, 640 / img.shape[1], int(f.stem[-1]) if scene.name == MARKS["scene"] else None))
        cols.append(np.vstack(col)); n = len(d["frames"])
        for k, name in enumerate(("person", "forklift")):
            m = (d["cls"] == k) & (d["conf"] >= a.conf); print(f"{f.stem} {name:8}: {m.sum() / n:.2f} boxes a frame, in {len(np.unique(d['frame'][m])) / n:.0%} of {n} frames")
    a.out.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(a.out), np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if a.film:
        step = int(np.diff(boxes[films[0]]["frames"][:2])[0]); caps = [cv2.VideoCapture(str(f)) for f in films[:4]]; rate = caps[0].get(cv2.CAP_PROP_FPS) / step
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", f"{rate:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", a.film], stdin=subprocess.PIPE); i = 0
        while all(c.grab() for c in caps):
            if i % step == 0:
                t = [draw(c.retrieve()[1], boxes[f], i, a.conf, .5, int(f.stem[-1]) if scene.name == MARKS["scene"] else None) for c, f in zip(caps, films)]; p.stdin.write(np.vstack([np.hstack(t[:2]), np.hstack(t[2:])]).tobytes())
            i += 1
        p.stdin.close(); p.wait()


if __name__ == "__main__":
    main()
