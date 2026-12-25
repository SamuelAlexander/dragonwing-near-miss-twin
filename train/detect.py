#!/usr/bin/env python3
"""Run the trained detector over whole videos and keep every box, one npz per camera.
    detect.py --weights runs/s960/ema.pth --out dets --every 2 VIDEO...      on the CUDA machine; also on a Mac with YOLOX=<its folder>
VIDEO is a file or URL ending in <scene>/videos/<camera>.mp4; boxes are saved in 1920 x 1080 pixels."""
import argparse, os, subprocess, sys, threading, queue, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.environ.get("YOLOX", "/content/YOLOX")); sys.path.insert(0, str(Path(__file__).parent))
from exp import TwinExp
from yolox.utils import postprocess
W, H, PAD, BATCH = 960, 540, 544, 32


def read(url, every, q, size=BATCH):
    """Frames of one video, scaled like the training images, into the queue in batches."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", url, "-vf", f"select='not(mod(n,{every}))',scale={W}:{H}:flags=area",
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n, batch = 0, []
    while True:
        raw = p.stdout.read(W * H * 3)
        if len(raw) < W * H * 3: break
        batch.append(np.frombuffer(raw, np.uint8).reshape(H, W, 3)); n += 1
        if len(batch) == size: q.put((url, (n - len(batch)) * every, np.stack(batch))); batch = []
    if batch: q.put((url, (n - len(batch)) * every, np.stack(batch)))
    assert p.wait() == 0 and n, f"{url}: ffmpeg failed after {n} frames"
    q.put((url, None, n))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("videos", nargs="+"); ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--conf", type=float, default=.05); ap.add_argument("--nms", type=float, default=.65); ap.add_argument("--readers", type=int, default=6); ap.add_argument("--batch", type=int, default=BATCH)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    name = lambda u: "_".join(np.array(u.split("/"))[[-3, -1]]).replace(".mp4", "")
    todo = [v for v in a.videos if not (a.out / f"{name(v)}.npz").exists()]
    exp = TwinExp("."); model = exp.get_model(); model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=False)["model"])
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"; model.to(dev).eval(); model.head.decode_in_inference = True
    q, rows, left, t0, total = queue.Queue(24), {v: [] for v in todo}, len(todo), time.time(), 0
    pool = ThreadPoolExecutor(a.readers); jobs = [pool.submit(read, v, a.every, q, a.batch) for v in todo]
    while left:
        try: url, first, x = q.get(timeout=5)
        except queue.Empty:
            for j in jobs:
                if j.done(): j.result()                         # a reader that failed raises here
            continue
        if first is None:
            r = np.concatenate(rows.pop(url)) if rows[url] else np.zeros((0, 7)); left -= 1
            np.savez_compressed(a.out / f"{name(url)}.npz", frames=np.arange(x) * a.every, frame=r[:, 0].astype(np.int32), cls=r[:, 1].astype(np.int8),
                                conf=r[:, 2].astype(np.float32), box=r[:, 3:].astype(np.float32))
            print(f"{name(url)}: {x} frames, {len(r)} boxes, {total / (time.time() - t0):.0f} frames/s so far", flush=True); continue
        t = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float()
        t = torch.nn.functional.pad(t, (0, 0, 0, PAD - H), value=114.0)
        with torch.no_grad(), torch.autocast("cuda", enabled=dev == "cuda"): out = model(t)
        for i, o in enumerate(postprocess(out.float().cpu() if dev == "mps" else out.float(), 2, a.conf, a.nms)):
            if o is None: continue
            o = o.cpu().numpy(); b = np.clip(o[:, :4] * 2, 0, [1920, 1080, 1920, 1080])
            rows[url].append(np.c_[np.full(len(o), first + i * a.every), o[:, 6], o[:, 4] * o[:, 5], b])
        total += len(x)
    for j in jobs: j.result()


if __name__ == "__main__":
    main()
