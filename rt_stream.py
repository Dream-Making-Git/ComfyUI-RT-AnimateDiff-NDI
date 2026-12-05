"""Threads + scheduling. Knows nothing about torch: the diffusion work is behind ``backend``.

camera thread ──> sliding window ──> diffusion thread ──> Playout buffer ──> NDI thread (fixed fps)
                                          │
                                          └─> latest preview (shown in ComfyUI)
"""
import os
import threading
import time
import traceback
from collections import deque

import cv2
import numpy as np

from .rt_capture import CameraCapture
from .rt_ndi import make_ndi_sender
from .rt_playout import Playout


class StreamEngine:
    def __init__(self, backend, camera_factory=None, ndi_factory=None):
        self.backend = backend
        self.camera_factory = camera_factory or CameraCapture
        self.ndi_factory = ndi_factory or make_ndi_sender
        self.io = None
        self.live = None
        self.capture = None
        self.ndi = None
        self.playout = Playout()
        self._stop = threading.Event()
        self._threads = []
        self.error = None
        # preview + stats
        self.preview = None
        self.preview_seq = 0
        self._out_times = deque(maxlen=90)
        self.pass_ms = 0.0
        self.last_n_new = 0
        self.passes = 0
        self.skipped = 0
        self.sent = 0
        self.underruns = 0
        self._sent_times = deque(maxlen=90)

    # ------------------------------------------------------------------------------- lifecycle
    def load(self):
        self.backend.load()

    def configure(self, io, live):
        self.live = live
        if io != self.io:
            self._stop_io()
            self.io = io
            self._start_io()

    def shutdown(self):
        self._stop_io()
        self.io = None
        try:
            self.backend.unload()
        except Exception:
            pass

    def _start_io(self):
        io = self.io
        self._stop = stop = threading.Event()
        self.error = None
        self.playout = Playout()
        self.preview = None
        cap = self.camera_factory(io)
        cap.start()                      # raises with a helpful message if the camera can't open
        self.capture = cap
        self.ndi = None
        if io.ndi_enabled:
            ow = io.output_width or io.width
            oh = io.output_height or io.height
            try:
                self.ndi = self.ndi_factory(io.ndi_name, ow, oh, io.output_fps)
            except Exception:
                cap.stop()
                self.capture = None
                raise
        self._threads = [threading.Thread(target=self._diffusion_loop, args=(stop, cap),
                                          name="rt-diffusion", daemon=True)]
        if self.ndi is not None:
            self._threads.append(threading.Thread(target=self._sender_loop, args=(stop, self.ndi, ow, oh),
                                                  name="rt-ndi", daemon=True))
        for t in self._threads:
            t.start()

    def _stop_io(self):
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5.0)
        self._threads = []
        if self.capture is not None:
            self.capture.stop()
            self.capture = None
        if self.ndi is not None:
            self.ndi.close()
            self.ndi = None

    # -------------------------------------------------------------------------- diffusion thread
    def _diffusion_loop(self, stop, cap):
        last_emit_ts = 0.0
        prev_small = None
        last_pass_end = 0.0
        failures = 0
        while not stop.is_set():
            live = self.live
            step = 1.0 / max(0.5, live.sample_fps)
            min_new = max(1, min(int(live.new_frames), int(live.window)))
            latest = cap.latest_ts()
            if latest is None:
                cap.wait_newer(0.0, 0.1)
                continue
            if latest - last_emit_ts < step * (min_new - 0.1):   # not enough new samples yet
                cap.wait_newer(latest, 0.05)
                continue
            window = cap.sample_window(int(live.window), live.sample_fps)
            first_new = next((i for i, f in enumerate(window) if f.ts > last_emit_ts), None)
            if first_new is None or len(window) - first_new < min_new:
                cap.wait_newer(latest, 0.05)
                continue
            n_new = len(window) - first_new

            if live.static_threshold > 0:
                small = cv2.resize(cv2.cvtColor(window[-1].rgb, cv2.COLOR_RGB2GRAY), (32, 32),
                                   interpolation=cv2.INTER_AREA).astype(np.float32)
                if (prev_small is not None and float(np.abs(small - prev_small).mean()) < live.static_threshold
                        and time.monotonic() - last_pass_end < 1.0):
                    last_emit_ts = window[-1].ts
                    self.skipped += 1
                    continue
                prev_small = small

            t0 = time.perf_counter()
            try:
                frames = self.backend.process(window, n_new, live)
                failures = 0
            except Exception as exc:                         # OOM, bad model files, ...
                failures += 1
                tb = traceback.extract_tb(exc.__traceback__)
                where = " <- ".join("%s:%d" % (os.path.basename(fr.filename), fr.lineno)
                                    for fr in reversed(tb[-3:]))
                self.error = "diffusion error at '%s' [%s]: %s" % (
                    getattr(self.backend, "stage", "?"), where, str(exc)[:240])
                traceback.print_exc()
                print("[RT-AnimateDiff] " + self.error)
                if failures >= 5:
                    self.error += " (stopped after 5 failures; toggle 'running' off/on to retry)"
                    return
                time.sleep(0.5)
                continue
            dt = time.perf_counter() - t0
            self.pass_ms = dt * 1000.0 if self.pass_ms == 0 else 0.8 * self.pass_ms + 0.2 * dt * 1000.0
            last_pass_end = time.monotonic()
            self.last_n_new = n_new
            self.passes += 1
            now = time.monotonic()
            for f, img in zip(window[first_new:], frames):
                self.playout.push(f.ts, img)
                self._out_times.append(now)
            self.preview = frames[-1]
            self.preview_seq += 1
            last_emit_ts = window[-1].ts

    # ----------------------------------------------------------------------------- NDI thread
    def _sender_loop(self, stop, ndi, ow, oh):
        period = 1.0 / max(1, self.io.output_fps)
        next_t = time.perf_counter()
        last = None
        black = np.zeros((oh, ow, 3), np.uint8)
        while not stop.is_set():
            live = self.live
            if live.latency_ms > 0:
                delay_s = live.latency_ms / 1000.0
            else:   # auto: time to collect one stride + time to compute it + margin
                delay_s = (max(1, live.new_frames) / max(0.5, live.sample_fps)
                           + 1.5 * self.pass_ms / 1000.0 + 0.12)
            frame, under = self.playout.get(time.monotonic() - delay_s, live.interpolate)
            if under:
                self.underruns += 1
            if frame is not None:
                if frame.shape[1] != ow or frame.shape[0] != oh:
                    frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_CUBIC)
                last = frame
            out = last if last is not None else black
            try:
                ndi.send(np.ascontiguousarray(out))
                self.sent += 1
                self._sent_times.append(time.monotonic())
            except Exception as exc:
                self.error = "NDI send error: %s" % (exc,)
                time.sleep(0.2)
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0.002:
                time.sleep(delay - 0.001)
            elif delay < -period:                           # fell far behind: don't burst to catch up
                next_t = time.perf_counter()

    # ---------------------------------------------------------------------------------- status
    @staticmethod
    def _rate(times):
        if len(times) < 2:
            return 0.0
        now = time.monotonic()
        recent = [t for t in times if now - t <= 2.0]
        if len(recent) < 2:
            return 0.0
        return (len(recent) - 1) / max(1e-6, recent[-1] - recent[0])

    def status(self):
        parts = []
        if self.error:
            parts.append("ERROR: " + self.error)
        cam = self.capture.measured_fps if self.capture else 0.0
        steps = getattr(self.backend, "last_steps", 0)
        parts.append("gen %.1f fps | pass %.0f ms (%d new, %d step%s) | cam %.0f fps"
                     % (self._rate(self._out_times), self.pass_ms, self.last_n_new, steps,
                        "" if steps == 1 else "s", cam))
        if self.io and self.io.ndi_enabled:
            total = max(1, self.sent)
            parts.append("NDI '%s' %.0f fps | hold %.0f%%" % (self.io.ndi_name, self._rate(self._sent_times),
                                                              100.0 * self.underruns / total))
        if self.skipped:
            parts.append("skipped %d static" % self.skipped)
        cn_err = getattr(self.backend, "cn_error", None)
        if cn_err:
            parts.append(cn_err)
        vram = getattr(self.backend, "vram_gb", None)
        if callable(vram):
            parts.append("VRAM %.1f GB" % vram())
        if self.capture is not None and self.capture.error:
            parts.append("CAMERA: " + self.capture.error)
        return " | ".join(parts)
