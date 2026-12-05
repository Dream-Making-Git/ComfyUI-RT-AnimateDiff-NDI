"""NDI sender with two interchangeable Python backends.

1. ``cyndilib``  (recommended, actively maintained):  pip install cyndilib
2. ``ndi-python`` (module name NDIlib, fallback):      pip install ndi-python

Both need the NDI runtime from https://ndi.video/tools/ (install "NDI Tools" on Windows).
"""
from fractions import Fraction

import cv2


class _CyndiSender:
    name = "cyndilib"

    def __init__(self, ndi_name, width, height, fps):
        from cyndilib.wrapper.ndi_structs import FourCC
        from cyndilib.video_frame import VideoSendFrame
        from cyndilib.sender import Sender

        try:
            # we pace the output ourselves (see StreamEngine), so don't let NDI block on a clock
            self.sender = Sender(ndi_name, clock_video=False, clock_audio=False)
        except TypeError:
            self.sender = Sender(ndi_name)
        self.vf = VideoSendFrame()
        self.vf.set_resolution(width, height)
        self.vf.set_frame_rate(Fraction(int(fps), 1))
        self.vf.set_fourcc(FourCC.RGBA)
        self.sender.set_video_frame(self.vf)
        self.sender.open()
        self.width, self.height = width, height

    def send(self, rgb):
        rgba = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
        self.sender.write_video(rgba.reshape(-1))

    def close(self):
        try:
            self.sender.close()
        except Exception:
            pass


class _NdiPythonSender:
    name = "ndi-python"

    def __init__(self, ndi_name, width, height, fps):
        import NDIlib as ndi

        self.ndi = ndi
        if not ndi.initialize():
            raise RuntimeError("NDIlib.initialize() failed (is the NDI runtime installed?)")
        settings = ndi.SendCreate()
        settings.ndi_name = ndi_name
        self.handle = ndi.send_create(settings)
        if self.handle is None:
            raise RuntimeError("NDIlib.send_create() failed")
        self.vf = ndi.VideoFrameV2()
        self.vf.FourCC = ndi.FOURCC_VIDEO_TYPE_RGBA
        self.vf.frame_rate_N = int(fps) * 1000
        self.vf.frame_rate_D = 1000
        self.width, self.height = width, height

    def send(self, rgb):
        self.vf.data = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
        self.ndi.send_send_video_v2(self.handle, self.vf)

    def close(self):
        try:
            self.ndi.send_destroy(self.handle)
            self.ndi.destroy()
        except Exception:
            pass


def make_ndi_sender(ndi_name, width, height, fps):
    errors = []
    for cls in (_CyndiSender, _NdiPythonSender):
        try:
            return cls(ndi_name, width, height, fps)
        except Exception as exc:  # ImportError, runtime missing, ...
            errors.append("%s: %r" % (cls.name, exc))
    raise RuntimeError(
        "No working NDI backend. Install the NDI runtime (NDI Tools) and `pip install cyndilib`. "
        "Details: " + " | ".join(errors))
