#!/usr/bin/env python3
"""The live twin: boxes from the two detector processes in, one 3D floor and its warnings out.

    live.py --scene <folder with calibration.json> --plan configs/warehouse_022.json --cams 0000,0001,0002,0003 --from /tmp/twin.sock
            [--pictures /dev/shm/twin_pictures] [--video out.mp4] [--show] [--log out.jsonl] [--mqtt host[:port]] [--backend egl] [--fps 30]

MQTT: twin/alert, one message per alert; twin/status every second; send "heat" or "floor" to twin/view to switch the 3D floor.

Frames of the four cameras are matched by number. A step waits for all four, but never longer than PATIENCE after the
first arrived: a camera that is late is left out of that step, and counted."""
import argparse, fcntl, json, os, queue, shlex, shutil, signal, socket, subprocess, sys, threading, time
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from twin.geometry import load_cameras
from twin.heat import HeatMap
from twin.pictures import Pictures
from twin.predict import Alarm, conflicts, future
from twin.sight import Plan
from twin.tracker import FloorTracker
PATIENCE, IDLE = 0.12, 0.3        # seconds a step waits for a late camera; a truck slower than this (m/s) is idle


class Twin:
    """Everything between the boxes and the picture; no input or output, so tests and replays can drive it."""

    def __init__(self, cams, plan, on=0.7):
        self.tracker, self.plan, self.alarm = FloorTracker(cams, plan=plan), plan, Alarm(on=on, off=on * .6)
        self.tracks, self.found, self.events, self.phase, self.idle = [], [], [], {}, defaultdict(lambda: [0.0, 0.0])
        self.time, self.heat = None, HeatMap(plan.floor)

    def step(self, t, detections):
        dt = 0.0 if self.time is None else t - self.time; self.time = t
        self.tracks = self.tracker.step(t, detections); self.found = conflicts(self.tracks, self.plan)
        for q in self.tracks:
            self.phase[q.id] = (self.phase.get(q.id, q.id * .37) + q.speed * dt / 1.4) % 1      # one walk cycle is 1.4 m
            if q.kind == "forklift": self.idle[q.id][q.speed < IDLE] += dt
        new = self.alarm.step(t, self.found)
        self.events += [dict(t=round(t, 2), person=c.person, forklift=c.forklift, risk=round(c.risk, 2), seconds=round(c.when, 1), gap=round(c.gap, 2),
                             where=[round(float(v), 2) for v in c.where], blind=c.blind) for c in new]
        for c in new: self.heat.add(c.where)
        return self.events[len(self.events) - len(new):]

    def state(self):
        """What the 3D view draws."""
        live = self.alarm.active(); hot = {i for pair in live for i in pair}; ahead = np.arange(0, 3.01, .1); objects = []
        for q in self.tracks:
            xy, _, sd = future(q, ahead); yaw = q.yaw if np.isfinite(q.yaw) else 0.0
            objects.append(dict(kind=q.kind, id=q.id, xy=q.xy.tolist(), yaw=yaw, speed=q.speed, phase=self.phase[q.id],
                                path=xy.tolist() if q.speed > .3 else [], sigma=np.minimum(sd, .8).tolist() if q.speed > .3 else [], level="alert" if q.id in hot else "calm"))
        return dict(objects=objects, hide=[], conflicts=[dict(xy=[float(v) for v in c.where], radius=3.0, level="alert", blind=c.blind)
                                                        for c in self.found if (c.person, c.forklift) in live])


    def next_alert(self):
        """(seconds to the closest moment, blind) of the most urgent live alert, or None."""
        live = self.alarm.active(); return min(((c.when, c.blind) for c in self.found if (c.person, c.forklift) in live), default=None)

    def status(self):
        moving, idle = (sum(v[i] for v in self.idle.values()) for i in (0, 1)); kinds = [q.kind for q in self.tracks]
        return dict(t=round(self.time or 0, 2), people=kinds.count("person"), forklifts=kinds.count("forklift"), moving_s=round(moving, 1), idle_s=round(idle, 1), alerts=len(self.events))

    def boxes(self, cam):
        """What the tracks took from one camera at the last step, for its picture: (box, kind, about to meet)."""
        hot = {i for pair in self.alarm.active() for i in pair}; return [(q.boxes[cam], q.kind, q.id in hot) for q in self.tracks if cam in q.boxes]


def totals(s):
    """The status as the few words on the screen."""
    clock = lambda v: f"{int(v) // 60}:{int(v) % 60:02d}"; n = s["alerts"]
    return ((("Forklifts moving", "SemiBold"), (clock(s["moving_s"]), "Bold")), (("Idle", "SemiBold"), (clock(s["idle_s"]), "Bold")), (("Warnings", "SemiBold"), (str(n), "Bold")))


class Inbox(threading.Thread):
    """Collects datagrams into steps of one frame number each."""

    def __init__(self, path, n):
        super().__init__(daemon=True); self.n, self.wait, self.steps, self.lock = n, {}, [], threading.Condition(); self.newest, self.late = -1, 0
        if os.path.exists(path): os.unlink(path)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM); self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        self.sock.bind(path); os.chmod(path, 0o666)

    def run(self):
        self.sock.settimeout(.02)
        while True:
            try: m = json.loads(self.sock.recv(262144))
            except socket.timeout: m = None
            now = time.monotonic()
            with self.lock:
                if m:
                    if m["frame"] <= self.newest: self.late += 1
                    else: self.wait.setdefault(m["frame"], [now, {}])[1][m["cam"]] = (m["t"], m["boxes"])
                for f in sorted(self.wait):
                    first, got = self.wait[f]
                    if len(got) < self.n and now - first < PATIENCE: break
                    self.steps.append((f, got)); self.newest = f; del self.wait[f]; self.lock.notify()

    def take(self, timeout):
        with self.lock:
            if not self.steps: self.lock.wait(timeout)
            out, self.steps = self.steps, []; return out


class Recorder(threading.Thread):
    """Hands pictures to the output process from its own thread, so drawing never waits for an 8 MB picture to go through a pipe."""

    def __init__(self, process):
        super().__init__(daemon=True); self.process, self.queue = process, queue.Queue(12); self.start()
        try: fcntl.fcntl(process.stdin.fileno(), 1031, 1 << 20)             # F_SETPIPE_SZ, Linux: 1 MB instead of 64 kB
        except OSError: pass

    def run(self):
        while (item := self.queue.get()) is not None:
            for _ in range(item[1]): self.process.stdin.write(item[0])

    def close(self): self.queue.put(None); self.join(); self.process.stdin.close(); self.process.wait()


def output(video, show, fps):
    """A process that takes RGBA pictures on its standard input: into a file, and with --show onto the monitor. The board encodes in hardware."""
    raw = "x264" if not shutil.which("gst-inspect-1.0") or subprocess.run(["gst-inspect-1.0", "v4l2h264enc"], capture_output=True).returncode else "gst"
    if raw == "x264":
        return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1920x1080", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                 "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", video], stdin=subprocess.PIPE)
    file = f'! queue ! videoconvert n-threads=4 ! video/x-raw,format=NV12 ! v4l2h264enc extra-controls="controls,video_bitrate=16000000" ! h264parse ! mp4mux ! filesink location="{video}" ' if video else ""
    line = f"fdsrc blocksize={1920 * 1080 * 4} ! rawvideoparse width=1920 height=1080 format=rgba framerate={round(fps)}/1 " + (("! tee name=t t. " if show else "") + file) + (("t. " if file else "") + "! queue ! waylandsink fullscreen=true sync=false" if show else "")
    return subprocess.Popen(["gst-launch-1.0", "-q", *shlex.split(line)], stdin=subprocess.PIPE)


def tidy(v):
    """Round the numbers of a state, or the log is mostly digits."""
    return {k: tidy(x) for k, x in v.items()} if isinstance(v, dict) else [tidy(x) for x in v] if isinstance(v, list) else round(v, 3) if isinstance(v, float) else v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--cams", required=True)
    ap.add_argument("--from", dest="path", default="/tmp/twin.sock"); ap.add_argument("--backend"); ap.add_argument("--video"); ap.add_argument("--show", action="store_true", help="full screen on the board's monitor"); ap.add_argument("--log", type=Path)
    ap.add_argument("--mqtt"); ap.add_argument("--on", type=float, default=.7); ap.add_argument("--seconds", type=float, default=0); ap.add_argument("--no-view", action="store_true"); ap.add_argument("--fps", type=float, default=30); ap.add_argument("--pictures"); ap.add_argument("--heat", action="store_true", help="start with the heat map on the floor")
    ap.add_argument("--target", default="-64.5,-81.5,0.5"); ap.add_argument("--orbit", default="25,-35,55"); a = ap.parse_args()
    ids = a.cams.split(","); byid = {c.id[-4:]: c for c in load_cameras(a.scene)}; cams = [byid[i] for i in ids]; raw = json.loads(Path(a.plan).read_text())
    plan = Plan.load(a.plan); show = {"heat": float(a.heat)}
    twin, box = Twin(cams, plan, a.on), Inbox(a.path, len(cams)); log = a.log.open("w") if a.log else None; client = None
    if a.mqtt:
        import paho.mqtt.client as mqtt
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2); 
        client.on_connect = lambda c, *_: c.subscribe("twin/view", qos=1); client.on_message = lambda c, u, m: show.update(heat=float(m.payload == b"heat"))
        host, _, port = a.mqtt.partition(":"); client.connect(host, int(port or 1883)); client.loop_start()
    view = pipe = None
    if not a.no_view:
        from twin.render3d import orbit
        from twin.screen import Screen
        view = Screen(raw, backend=a.backend, cams=len(cams)); pictures = Pictures(a.pictures, len(cams)) if a.pictures else None; heat_seen, faded = 0, show["heat"]; camera = orbit(tuple(map(float, a.target.split(","))), *map(float, a.orbit.split(",")))
        if a.video or a.show:
            pipe = Recorder(output(a.video, a.show, a.fps))
    stop = []; signal.signal(signal.SIGTERM, lambda *_: stop.append(1)); signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    box.start(); print("ready", flush=True); steps, frames, delay, logic, draw, short, blank, held, begin, last = 0, 0, [], [], [], 0, 0, 0, None, time.monotonic()
    while not stop:
        got = box.take(.5); now = time.monotonic()
        if not got:
            if begin and now - last > 3: break
            continue
        last = now; begin = begin or now
        for f, rows in got:
            c0 = time.perf_counter(); fresh = twin.step(f / a.fps, [[tuple(r) for r in rows[i][1]] if i in rows else [] for i in range(len(cams))])
            logic.append((time.perf_counter() - c0) * 1e3); steps += 1; short += len(rows) < len(cams)
            for e in fresh:
                line = json.dumps(e); print("NEAR MISS AHEAD", line, flush=True)
                if client: client.publish("twin/alert", line, qos=1)
            if client and steps % max(1, round(a.fps)) == 0: client.publish("twin/status", json.dumps(twin.status()))
            if log: log.write(json.dumps(dict(frame=f, fps=a.fps, cams=sorted(rows), tracks=[[q.id, q.kind, *np.round(q.x, 3).tolist()] for q in twin.tracks], alerts=fresh, state=tidy(twin.state()))) + "\n")
        if view:
            c0 = time.perf_counter(); faded += float(np.clip(show["heat"] - faded, -.08, .08))
            if twin.heat.count != heat_seen: view.view.set_heat(twin.heat.level(), twin.heat.rect); heat_seen = twin.heat.count
            tiles = [(pictures.get(i, f) if pictures else None, twin.boxes(i)) for i in range(len(cams))]; blank += sum(p is None for p, _ in tiles)
            image = view.stream(dict(twin.state(), heat=faded), camera, tiles, dict(alert=twin.next_alert(), totals=totals(twin.status())))
            draw.append((time.perf_counter() - c0) * 1e3); frames += 1
            if pipe and image is not None:                       # one picture per step it stands for, so a recording keeps real time
                pipe.queue.put((image, held))
            held = len(got)
        delay.append((time.monotonic() - max(t for t, _ in got[-1][1].values())) * 1e3)
        if a.seconds and now - begin > a.seconds: break
    span = max(last - (begin or last), 1e-6); med = lambda v: f"{np.median(v):.1f} (p90 {np.percentile(v, 90):.1f})" if v else "-"
    print(f"{steps} steps at {steps / span:.1f} a second, {short} without all cameras, {box.late} datagrams too late; 3D view {frames / span:.1f} fps; "
          f"ms: tracking and prediction {med(logic)}, drawing {med(draw)}, from boxes to picture {med(delay)}; {len(twin.events)} alerts" + (f"; {blank} of {frames * len(cams)} camera pictures missing" if a.pictures else ""), flush=True)
    if pipe: pipe.close()
    if log: log.close()
    if client: client.publish("twin/status", json.dumps(twin.status()), qos=1).wait_for_publish(3); client.loop_stop(); client.disconnect()


if __name__ == "__main__":
    main()
