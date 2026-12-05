"""Camera capture thread (OBS Virtual Camera or any other webcam) via OpenCV."""
import bisect
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np


class Frame:
    """One captured camera frame, already cropped/resized to the processing resolution.

    ``lat`` and ``cond`` are caches filled by the diffusion backend so that a frame which stays
    in the sliding window across several passes is only VAE-encoded / pre-processed once.
    """
    __slots__ = ("ts", "rgb", "fid", "lat", "cond", "cond_sig", "noise", "noise_key")

    def __init__(self, ts, rgb, fid):
        self.ts = ts
        self.rgb = rgb
        self.fid = fid
        self.lat = None
        self.cond = None
        self.cond_sig = None
        self.noise = None
        self.noise_key = None


def fit_frame(bgr, width, height, mirror):
    """Center-crop to the target aspect ratio, resize, optionally mirror, return RGB uint8."""
    ih, iw = bgr.shape[:2]
    target = width / float(height)
    cur = iw / float(ih)
    if cur > target:
        nw = max(1, int(round(ih * target)))
        x0 = (iw - nw) // 2
        bgr = bgr[:, x0:x0 + nw]
    elif cur < target:
        nh = max(1, int(round(iw / target)))
        y0 = (ih - nh) // 2
        bgr = bgr[y0:y0 + nh]
    interp = cv2.INTER_AREA if bgr.shape[1] > width else cv2.INTER_LINEAR
    bgr = cv2.resize(bgr, (width, height), interpolation=interp)
    if mirror:
        bgr = cv2.flip(bgr, 1)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _backend_flag(name):
    name = (name or "auto").lower()
    if name == "auto":
        return cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    return {
        "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
        "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
        "avfoundation": getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY),
    }.get(name, cv2.CAP_ANY)


class CameraCapture:
    def __init__(self, io):
        self.io = io
        self.cond = threading.Condition()
        self.frames = deque(maxlen=150)
        self._stop = threading.Event()
        self._thread = None
        self._dev = None
        self._counter = 0
        self.error = None
        self.measured_fps = 0.0

    # -- device -------------------------------------------------------------------------------
    def _open_device(self):
        io = self.io
        cap = cv2.VideoCapture(int(io.camera_index), _backend_flag(io.camera_backend))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                "Could not open camera index %d (backend=%s). Start OBS 'Start Virtual Camera' first, "
                "close other apps using the camera, and try another index (see tools/list_cameras.py)."
                % (io.camera_index, io.camera_backend))
        if io.camera_width > 0 and io.camera_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, io.camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, io.camera_height)
        if io.camera_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, io.camera_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self):
        self._dev = self._open_device()
        self._thread = threading.Thread(target=self._loop, name="rt-capture", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self.cond:
            self.cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._dev is not None:
            try:
                self._dev.release()
            except Exception:
                pass
            self._dev = None

    def _loop(self):
        io = self.io
        fails = 0
        last_ts = None
        while not self._stop.is_set():
            ok, img = self._dev.read()
            ts = time.monotonic()
            if not ok or img is None:
                fails += 1
                if fails == 200:
                    self.error = "camera stopped delivering frames (is OBS Virtual Camera still running?)"
                time.sleep(0.01)
                continue
            fails = 0
            self.error = None
            rgb = fit_frame(img, io.width, io.height, io.mirror)
            if last_ts is not None and ts > last_ts:
                inst = 1.0 / (ts - last_ts)
                self.measured_fps = inst if self.measured_fps == 0 else 0.9 * self.measured_fps + 0.1 * inst
            last_ts = ts
            with self.cond:
                self._counter += 1
                self.frames.append(Frame(ts, rgb, self._counter))
                self.cond.notify_all()

    # -- consumers ----------------------------------------------------------------------------
    def latest_ts(self):
        with self.cond:
            return self.frames[-1].ts if self.frames else None

    def wait_newer(self, ts, timeout):
        with self.cond:
            self.cond.wait_for(lambda: self._stop.is_set() or (self.frames and self.frames[-1].ts > ts),
                               timeout)
            return bool(self.frames and self.frames[-1].ts > ts)

    def sample_window(self, n, sample_fps):
        """Return ``n`` frames (oldest first) spaced ``1/sample_fps`` seconds apart, ending at the
        newest camera frame. Frames are picked by timestamp, so the window has a steady temporal
        spacing regardless of the camera's own frame rate. At start-up, when the buffer does not
        reach back far enough, the oldest frame is repeated."""
        with self.cond:
            frames = list(self.frames)
        if not frames:
            return None
        ts = [f.ts for f in frames]
        t_end = ts[-1]
        step = 1.0 / max(0.5, float(sample_fps))
        out = []
        for i in range(n - 1, -1, -1):
            target = t_end - i * step
            j = bisect.bisect_left(ts, target)
            if j <= 0:
                pick = 0
            elif j >= len(ts):
                pick = len(ts) - 1
            else:
                pick = j if (ts[j] - target) < (target - ts[j - 1]) else j - 1
            out.append(frames[pick])
        return out
