#!/usr/bin/env python3
"""Stand in for the detectors: send boxes to app/live.py at the cameras' pace.
    feed.py --staged | --saved folder | --truth scene      [--to /tmp/twin.sock] [--speed 1] [--pictures ring --videos v0.mp4 ...]
--staged projects the scripted near miss of stage_near_miss.py into the four cameras (simulated boxes, hidden ones left out).
--truth sends the dataset's own boxes with 2 % jitter, so the pictures of --videos (camera order) match them."""
import argparse, json, socket, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def staged(scene):
    from stage_near_miss import T, TRUCK, WALKER
    from twin.geometry import load_cameras
    from twin.sight import Plan
    plan, rng = Plan.load(ROOT / "configs/warehouse_022.json"), np.random.default_rng(0)
    vt, vw = (np.gradient(P, axis=0) for P in (TRUCK, WALKER)); turn = lambda v, i: np.arctan2(v[i, 1], v[i, 0]) if np.hypot(*v[i]) > 1e-4 else -np.pi / 2
    for i in range(len(T)):
        for c, cam in enumerate(load_cameras(scene)):
            out = []
            for kind, P, v, (l, w, h) in (("forklift", TRUCK, vt, (1.9, 1.15, 2.77)), ("person", WALKER, vw, (.35, .55, 1.87))):
                a = turn(v, i); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                corner = np.array([[*(P[i] + R @ (x, y)), z] for x in (-l / 2, l / 2) for y in (-w / 2, w / 2) for z in (0, h)])
                seen = plan.clear(np.repeat(cam.centre[None, :2], 8, 0), corner[:, :2], cam.centre[2], h / 2); uv, z = cam.project(corner)
                if seen.mean() < .5 or (z < .5).any(): continue
                b = np.r_[uv.min(0), uv.max(0)]; b = b + rng.normal(0, .015, 4) * (b[3] - b[1]); b = np.clip(b, 0, [1920, 1080] * 2)
                if (b[2] - b[0]) * (b[3] - b[1]) > 400 and rng.random() > .05: out.append([kind, .9, *np.round(b, 1).tolist()])
            yield dict(cam=c, frame=i, boxes=out)


def saved(folder):
    rows = [json.loads(l) for f in sorted(Path(folder).glob("cam*.jsonl")) for l in f.open()]; return sorted(rows, key=lambda r: (r["frame"], r["cam"]))


def truth(scene, first, count, cams=4):
    g = dict(np.load(Path(scene) / "gt.npz")); rng = np.random.default_rng(0); kinds = [{"Person": "person", "Forklift": "forklift"}.get(str(c)) for c in g["classes"]]
    for f in range(first, first + count):
        m = g["frame"] == f
        for c in range(cams):
            out = [[kinds[k], .9, *np.round(b + rng.normal(0, .02, 4) * (b[3] - b[1]), 1).tolist()] for k, b in zip(g["cls"][m], g["box"][m][:, c].astype(float)) if kinds[k] and b[3] - b[1] > 25]
            yield dict(cam=c, frame=f - first, boxes=out)


def small(path, first):
    """A video's frames in the size of the live screen's tiles."""
    from twin.pictures import SIZE
    w, h = SIZE; p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(first / 30), "-i", path, "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgba", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    while len(raw := p.stdout.read(w * h * 4)) == w * h * 4: yield raw
    p.wait()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--staged", action="store_true"); ap.add_argument("--saved"); ap.add_argument("--to", default="/tmp/twin.sock")
    ap.add_argument("--speed", type=float, default=1); ap.add_argument("--scene"); ap.add_argument("--fps", type=float, default=30); ap.add_argument("--truth"); ap.add_argument("--first", type=int, default=0); ap.add_argument("--count", type=int, default=600)
    ap.add_argument("--pictures"); ap.add_argument("--videos", nargs="*", default=[]); a = ap.parse_args()
    rows = list(staged(a.scene) if a.staged else truth(a.truth, a.first, a.count) if a.truth else saved(a.saved)); ring, films = None, []
    if a.pictures:
        from twin.pictures import Pictures
        ring, films = Pictures(a.pictures, len(a.videos) or 4), [small(v, a.first) for v in a.videos]
    s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM); t0 = time.monotonic(); first = rows[0]["frame"]
    for r in rows:
        wait = t0 + (r["frame"] - first) / a.fps / a.speed - time.monotonic()
        if wait > 0: time.sleep(wait)
        if r["cam"] < len(films):
            raw = next(films[r["cam"]], None)
            if raw: ring.put(r["cam"], r["frame"], raw)
        s.sendto(json.dumps(dict(r, t=time.monotonic())).encode(), a.to)
    print(f"sent {len(rows)} datagrams in {time.monotonic() - t0:.1f} s")


if __name__ == "__main__":
    main()
