#!/usr/bin/env python3
"""Is any training photo a picture we judge on?     photos_compare.py <photo folder> <out.json> <video> [<video> ...]
Takes the key frames of every video (the cameras never move) and compares perceptual hashes (64 bits, also mirrored) with every photo in checked.jsonl. Two pictures of the same moment stay under about 12 bits apart;
unrelated ones sit near 32. As a check on the method, frames between the key frames are cropped 4 %, brightened and saved as poor JPEGs: those must be found. Writes the closest pairs, to be looked at."""
import io, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import imagehash, numpy as np
from PIL import Image, ImageEnhance, ImageOps
root, out, videos = Path(sys.argv[1]), Path(sys.argv[2]), [Path(v) for v in sys.argv[3:]]; W, H = 480, 270
bits = lambda im: imagehash.phash(im).hash.ravel()


def frames(v, *at):
    """The key frames, or the one frame at a time given."""
    how = ["-ss", str(at[0]), "-i", v, "-frames:v", "1"] if at else ["-skip_frame", "nokey", "-i", v, "-vsync", "0"]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", *how, "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return [Image.fromarray(a) for a in np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)]


def worse(im):
    b = io.BytesIO(); ImageEnhance.Brightness(im.crop((W * .04, H * .04, W * .96, H * .96))).enhance(1.25).save(b, "JPEG", quality=30); return Image.open(b)


def look(v): return v, frames(v), [worse(frames(v, t)[0]) for t in (4, 29, 54)]


names, B, control = [], [], []
with ThreadPoolExecutor(3) as pool:
    for v, f, copies in pool.map(look, videos):
        names += [f"{v.parts[-3]}/{v.stem} key frame {i}" for i in range(len(f))]; B += [bits(x) for x in f]; control += [bits(x) for x in copies]; print(names[-1], flush=True)
B = np.array(B); far = lambda h: (B != h).sum(1); found = [int(far(h).min()) for h in control]; rows = []
for r in map(json.loads, (root / "checked.jsonl").open()):
    im = ImageOps.exif_transpose(Image.open(root / r["file"])).convert("RGB")
    d = np.minimum(far(bits(im)), far(bits(ImageOps.mirror(im)))); k = int(d.argmin()); rows.append((int(d[k]), r["file"], names[k]))
rows.sort(); d = [r[0] for r in rows]
res = dict(photos=len(rows), frames=len(B), videos=len(videos), closest_bits=d[0], median_bits=float(np.median(d)), photos_at_12_bits_or_less=sum(x <= 12 for x in d),
           control=dict(copies=len(found), found_at_12_bits_or_less=sum(x <= 12 for x in found), farthest_bits=max(found)), closest=rows[:20])
out.write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "closest"})); print(*rows[:8], sep="\n")
