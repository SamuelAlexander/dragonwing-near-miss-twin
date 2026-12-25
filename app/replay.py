#!/usr/bin/env python3
"""Watch a near miss again: from the driver's seat, then lift off to see what the racks hid.

    replay.py --log live.jsonl --plan configs/warehouse_022.json --out replay.mp4 [--event 0] [--backend egl] [--slow 0.5] [--before 2.6] [--after 2.4]

Reads the log of app/live.py, so it shows what the system knew, not the truth. The shot: the driver's own view with
nothing drawn on it, a stop at the moment of the alert with the hidden walker revealed, then up to the overview."""
import argparse, copy, json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from twin.render3d import View3D, driver_seat, lerp, orbit
FPS = 30


def between(a, b, u):
    """The state part-way between two logged steps, for slow motion."""
    out = copy.deepcopy(a); later = {o["id"]: o for o in b["objects"]}
    for o in out["objects"]:
        q = later.get(o["id"])
        if q:
            o["xy"] = [(1 - u) * x + u * y for x, y in zip(o["xy"], q["xy"])]
            o["yaw"] += u * ((q["yaw"] - o["yaw"] + np.pi) % (2 * np.pi) - np.pi); o["phase"] = (o["phase"] + u * ((q["phase"] - o["phase"]) % 1)) % 1
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--log", type=Path, required=True); ap.add_argument("--plan", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--event", type=int, default=0); ap.add_argument("--backend"); ap.add_argument("--slow", type=float, default=.5)
    ap.add_argument("--before", type=float, default=2.6); ap.add_argument("--after", type=float, default=2.4); ap.add_argument("--hold", type=float, default=1.4)
    a = ap.parse_args(); rows = [json.loads(l) for l in a.log.open()]; alerts = [(r["frame"], e) for r in rows for e in r["alerts"]]; rate = rows[0].get("fps", 30)
    if not alerts: sys.exit("no alert in this log")
    at, event = alerts[a.event]; frames = np.array([r["frame"] for r in rows]); smooth = {}
    def state(f):
        i = int(np.clip(np.searchsorted(frames, f, "right") - 1, 0, len(rows) - 2)); u = (f - frames[i]) / (frames[i + 1] - frames[i])
        return between(rows[i]["state"], rows[i + 1]["state"], float(np.clip(u, 0, 1)))
    # (frame of the log, seconds since the alert's freeze began or None, how far the camera has lifted off)
    shots = [(f, None, 0.0) for f in np.arange(at - a.before * rate, at, a.slow * rate / FPS)]
    shots += [(at, k / FPS, 0.0) for k in range(int(a.hold * FPS))]
    rise = int(1.6 * FPS); shots += [(at, a.hold + k / FPS, k / rise) for k in range(rise)]
    shots += [(f, 9.0, 1.0) for f in np.arange(at, at + a.after * rate, a.slow * rate / FPS)]
    view = View3D(json.loads(Path(a.plan).read_text()), (1920, 1080), look="real", backend=a.backend)
    pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    above = orbit((*event["where"], .5), 23, -35, 55)
    for f, since, up in shots:
        s = state(f); truck = next((o for o in s["objects"] if o["id"] == event["forklift"]), None)
        if truck:                                                       # the seat follows a smoothed heading, or it shakes
            for k, v in (("x", truck["xy"][0]), ("y", truck["xy"][1]), ("c", np.cos(truck["yaw"])), ("s", np.sin(truck["yaw"]))):
                smooth[k] = smooth.get(k, v) + (v - smooth.get(k, v)) * .12
            seat = driver_seat(dict(truck, xy=[smooth["x"], smooth["y"]], yaw=float(np.arctan2(smooth["s"], smooth["c"]))))
        if up == 0:
            for o in s["objects"]:
                if since is None or o["id"] != event["person"]: o["path"] = []
                if since is not None and o["id"] == event["person"]: o["reveal"] = True
            if since is None: s["conflicts"] = []
        view_from = seat if up == 0 else above if up == 1 else lerp(seat, above, up)
        pipe.stdin.write(view.draw(s, view_from).tobytes())
    pipe.stdin.close(); pipe.wait(); view.release(); print(f"{a.out}: {len(shots) / FPS:.1f} s, alert at {event['t']} s of the log")


if __name__ == "__main__":
    main()
