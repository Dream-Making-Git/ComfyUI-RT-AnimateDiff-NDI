"""Playout buffer: decouples the (bursty) diffusion output from the (steady) NDI output clock."""
import bisect
import threading

import cv2


class Playout:
    """Holds generated frames with their capture timestamps and serves the frame that belongs at
    an arbitrary playhead time, optionally cross-fading between the two neighbouring frames."""

    MAX_BLEND_GAP = 0.5  # seconds; across a bigger gap we hold instead of cross-fading

    def __init__(self, max_frames=240):
        self._lock = threading.Lock()
        self._ts = []
        self._fr = []
        self._max = max_frames

    def push(self, ts, frame):
        with self._lock:
            self._ts.append(ts)
            self._fr.append(frame)
            if len(self._ts) > self._max:
                drop = len(self._ts) - self._max
                del self._ts[:drop]
                del self._fr[:drop]

    def clear(self):
        with self._lock:
            self._ts.clear()
            self._fr.clear()

    def get(self, playhead, interpolate=True):
        """Return ``(frame_or_None, underrun)``. ``underrun`` is True when the playhead is past
        the newest generated frame (the generator is not keeping up and we are holding)."""
        with self._lock:
            ts, fr = self._ts, self._fr
            if not ts:
                return None, False
            i = bisect.bisect_right(ts, playhead) - 1
            if i < 0:
                return fr[0], False
            if i >= len(ts) - 1:
                res = (fr[i], True)
                a = b = None
            else:
                a, b = fr[i], fr[i + 1]
                t0, t1 = ts[i], ts[i + 1]
                res = None
            if i > 1:
                del ts[:i - 1]
                del fr[:i - 1]
        if res is not None:
            return res
        gap = t1 - t0
        if not interpolate or gap <= 1e-6 or gap > self.MAX_BLEND_GAP:
            return a, False
        alpha = (playhead - t0) / gap
        alpha = 0.0 if alpha < 0 else (1.0 if alpha > 1 else alpha)
        return cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0.0), False
