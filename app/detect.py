#!/usr/bin/env python3
"""Detection for two cameras on one NPU core, inside Qualcomm's IMSDK container. Start one process per core.

    detect.py --core 0 --model M.tflite --to /tmp/twin.sock 0=cam0.mp4 1=cam1.mp4 [--live] [--pictures /dev/shm/twin_pictures] [--fps 30]

Per camera: hardware decode -> qtimlvconverter -> YOLOX on the NPU -> raw outputs -> yolox_out.py -> boxes. Every frame goes out as one JSON
datagram {"cam", "frame", "t", "boxes": [[kind, confidence, x0, y0, x1, y1], ...]} in pixels of the camera, "t" being
the board's monotonic clock when the boxes were ready. (The dataset's color tag, bt470bg, is one the hardware decoder
refuses, so the pipeline relabels it.) --live plays files at their own speed, as cameras would;
--pictures also scales every frame down for the live screen. --start-at puts all of them, in every process, on the same clock, so frame N means the same moment everywhere."""
import argparse, json, os, socket, sys, time
from pathlib import Path
import numpy as np
import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1] / "src")]
from yolox_out import CELLS, detections  # noqa: E402
from twin.pictures import SIZE, Pictures  # noqa: E402
W, H, N = 1920, 1080, len(CELLS)


def outputs(buf):
    """The network's four outputs as float arrays, told apart by size and order: offset, size, scores, class."""
    raw = []
    for i in range(buf.n_memory()):
        ok, m = buf.peek_memory(i).map(Gst.MapFlags.READ); raw.append(bytes(m.data)); buf.peek_memory(i).unmap(m)
    return raw


def rows(raw, names, floor):
    pair, single = [np.frombuffer(r, np.float32).reshape(-1, 2) for r in raw[:2]], np.frombuffer(raw[2], np.float32)
    assert len(single) == N, f"{len(single)} outputs, expected {N}"
    kind = np.frombuffer(raw[3], np.float32 if len(raw[3]) == 4 * N else np.uint8).astype(int)
    k, sc, box = detections(*pair, single, kind, 2.0, floor)
    box = np.clip(box, 0, (W, H, W, H))
    return [[names[i], round(float(c), 4), *np.round(b, 1).tolist()] for i, c, b in zip(k.tolist(), sc, box) if i in names]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("streams", nargs="+"); ap.add_argument("--core", default="0"); ap.add_argument("--model", required=True)
    ap.add_argument("--kinds", default="0=person,1=forklift"); ap.add_argument("--to", help="unix datagram socket"); ap.add_argument("--save", help="folder for one jsonl per camera")
    ap.add_argument("--live", action="store_true"); ap.add_argument("--start-at", type=float, help="monotonic clock at which frame 0 of every camera is due"); ap.add_argument("--conf", type=float, default=.10); ap.add_argument("--perf", default="1")
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--pictures"); ap.add_argument("--cams", type=int, default=4, help="cameras in all processes together")
    ap.add_argument("--every", type=int, default=1); ap.add_argument("--frames", type=int, default=0); ap.add_argument("--show", action="store_true")
    a = ap.parse_args(); Gst.init(None); names = {int(k): v for k, v in (q.split("=") for q in a.kinds.split(","))}; loop = GLib.MainLoop()
    out = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) if a.to else None
    pictures = Pictures(a.pictures, a.cams) if a.pictures else None
    stats, files, left, failed, pipes = {}, {}, set(), [], []

    def ready(sink, cam):
        sample = sink.emit("pull-sample"); buf = sample.get_buffer(); st = stats[cam]; raw = outputs(buf)
        if st["n"] == 0 and a.show: print(sample.get_caps().to_string(), [len(r) for r in raw], flush=True)
        found = rows(raw, names, a.conf); now = time.monotonic()
        row = {"cam": cam, "frame": round(buf.pts / Gst.SECOND * a.fps), "t": round(now, 4), "boxes": found}
        if st["n"] == 0: st["first"] = now
        st["n"] += 1; st["last"] = now; st["boxes"] += len(row["boxes"]); line = json.dumps(row)
        if out:
            try: out.sendto(line.encode(), a.to)
            except OSError: st["lost"] += 1
        if cam in files: files[cam].write(line + "\n")
        if a.frames and st["n"] >= a.frames: done(cam)
        return Gst.FlowReturn.OK

    def picture(sink, cam):
        buf = sink.emit("pull-sample").get_buffer(); ok, m = buf.map(Gst.MapFlags.READ)
        if ok: pictures.put(cam, round(buf.pts / Gst.SECOND * a.fps), bytes(m.data[:SIZE[0] * SIZE[1] * 4])); buf.unmap(m)
        return Gst.FlowReturn.OK

    def done(cam):
        left.discard(cam)
        if not left: GLib.idle_add(loop.quit)

    def message(_, msg, cam):
        if msg.type == Gst.MessageType.EOS: done(cam)
        elif msg.type == Gst.MessageType.ERROR:
            failed.append(cam); print(f"camera {cam}: {msg.parse_error()}", file=sys.stderr, flush=True); done(cam)
        return True

    delegate = f"QNNExternalDelegate,backend_type=htp,htp_device_id=(string){a.core},htp_performance_mode=(string){a.perf};"
    for s in a.streams:
        cam, path = s.split("=", 1); cam = int(cam); left.add(cam); stats[cam] = dict(n=0, first=0, last=0, boxes=0, lost=0)
        if a.save: os.makedirs(a.save, exist_ok=True); files[cam] = open(f"{a.save}/cam{cam}.jsonl", "w")
        rate = f"! videorate drop-only=true max-rate={a.fps // a.every} " if a.every > 1 else ""
        pace = "! identity sync=true " if a.live else ""
        p = Gst.parse_launch(f'filesrc location="{path}" ! qtdemux ! h264parse ! capssetter caps="video/x-h264,colorimetry=(string)bt709" ! v4l2h264dec capture-io-mode=4 output-io-mode=4 ! video/x-raw,format=NV12 '
                             f'{rate}{pace}! {"tee name=t ! " if pictures else ""}queue max-size-buffers=4 ! qtimlvconverter ! queue ! qtimltflite name=nn model="{a.model}" delegate=external '
                             f'external-delegate-path=libQnnTFLiteDelegate.so ! queue '
                             f'! appsink name=out emit-signals=true sync=false async=false max-buffers=0'
                             + (f' t. ! queue max-size-buffers=4 ! qtivtransform ! video/x-raw,format=RGBA,width={SIZE[0]},height={SIZE[1]} '
                                f'! appsink name=small emit-signals=true sync=false async=false max-buffers=4' if pictures else ""))
        if pictures: p.get_by_name("small").connect("new-sample", picture, cam)
        p.get_by_name("nn").set_property("external-delegate-options", Gst.Structure.from_string(delegate)[0])
        p.get_by_name("out").connect("new-sample", ready, cam)
        if a.start_at:
            p.use_clock(Gst.SystemClock.obtain()); p.set_start_time(Gst.CLOCK_TIME_NONE); p.set_base_time(int(a.start_at * Gst.SECOND))
        bus = p.get_bus(); bus.add_signal_watch(); bus.connect("message", message, cam); p.set_state(Gst.State.PLAYING); pipes.append(p); time.sleep(1)
    try: loop.run()
    except KeyboardInterrupt: pass
    for p in pipes: p.set_state(Gst.State.NULL)
    for f in files.values(): f.close()
    for cam, s in sorted(stats.items()):
        print(f"camera {cam} core {a.core}: {s['n']} frames, {(s['n'] - 1) / max(s['last'] - s['first'], 1e-6):.1f} fps, {s['boxes'] / max(s['n'], 1):.1f} boxes a frame, {s['lost']} not delivered", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
