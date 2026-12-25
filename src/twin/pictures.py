"""Small camera pictures from the detector processes to the live app, through shared memory.

One ring of SLOTS pictures per camera, each stamped with its frame number, so the app can show exactly the frame its
boxes came from. One writer per camera. A slot is stamped -1 while it is being written, and the reader checks the stamp
before and after copying."""
import os
import numpy as np
SIZE, SLOTS = (480, 270), 24          # width and height; at 30 fps the ring holds 0.8 s


class Pictures:
    def __init__(self, path, cams, create=False):
        self.path, (w, h) = str(path), SIZE; head = cams * SLOTS * 8; total = head + cams * SLOTS * w * h * 4
        if create or not os.path.exists(self.path) or os.path.getsize(self.path) != total:
            with open(self.path, "wb") as f: f.truncate(total)
            os.chmod(self.path, 0o666); fresh = True
        else: fresh = False
        raw = np.memmap(self.path, np.uint8, "r+", shape=(total,))
        self.stamp, self.pixels = raw[:head].view(np.int64).reshape(cams, SLOTS), raw[head:].reshape(cams, SLOTS, h, w, 4)
        if fresh: self.stamp[:] = -1

    def put(self, cam, frame, rgba):
        """rgba: anything with the bytes of one picture, top row first."""
        k = frame % SLOTS; self.stamp[cam, k] = -1
        self.pixels[cam, k] = np.frombuffer(rgba, np.uint8).reshape(self.pixels.shape[2:]); self.stamp[cam, k] = frame

    def get(self, cam, frame):
        """The picture of that frame, or None when it is not there (any more)."""
        k = frame % SLOTS
        if self.stamp[cam, k] != frame: return None
        out = self.pixels[cam, k].copy(); return out if self.stamp[cam, k] == frame else None
