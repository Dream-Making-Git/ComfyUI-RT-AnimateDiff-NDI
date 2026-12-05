"""Cheap CPU ControlNet pre-processors (a few ms per frame, no extra GPU memory)."""
import cv2
import numpy as np

MODES = ["off", "canny", "lineart_approx", "passthrough"]


def make_condition(rgb, mode, canny_lo=100, canny_hi=200):
    """Return an HxWx3 uint8 control image for ``rgb`` (HxWx3 uint8).

    canny           white edges on black  -> use with a *canny* ControlNet
    lineart_approx  white lines on black, from an adaptive threshold -> *lineart* ControlNet (rough)
    passthrough     the camera frame itself -> *tile* ControlNet, or a depth/pose image you
                    already produce upstream (e.g. an OBS shader filter)
    """
    if mode == "passthrough":
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if mode == "canny":
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), int(canny_lo), int(canny_hi))
    elif mode == "lineart_approx":
        lines = cv2.adaptiveThreshold(cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 7)
        edges = 255 - lines
    else:
        raise ValueError("unknown controlnet mode %r" % (mode,))
    return cv2.cvtColor(np.ascontiguousarray(edges), cv2.COLOR_GRAY2RGB)
