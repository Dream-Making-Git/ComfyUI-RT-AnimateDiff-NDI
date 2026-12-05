"""Logic tests that need no GPU, camera or NDI runtime: fake backend, fake camera, fake NDI sender.

Run from the folder that contains ComfyUI-RT-AnimateDiff-NDI:
    python ComfyUI-RT-AnimateDiff-NDI/tests/test_logic.py
"""
import importlib.util
import os
import sys
import time
import types

import numpy as np

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- stubs for things that only exist inside ComfyUI / a CUDA environment -------------------------
fp = types.ModuleType("folder_paths")
fp.models_dir = "/tmp/fake_models"
fp.add_model_folder_path = lambda *a, **k: None
fp.get_filename_list = lambda name: ["sd15_test.safetensors"]
fp.get_full_path = lambda folder, name: None
sys.modules["folder_paths"] = fp

tt = types.ModuleType("torch")
tt.from_numpy = lambda a: a
sys.modules["torch"] = tt

spec = importlib.util.spec_from_file_location("rtpkg", os.path.join(PKG_DIR, "__init__.py"),
                                              submodule_search_locations=[PKG_DIR])
rtpkg = importlib.util.module_from_spec(spec)
sys.modules["rtpkg"] = rtpkg
spec.loader.exec_module(rtpkg)

from rtpkg import nodes  # noqa: E402

REAL_ENGINE = nodes.StreamEngine   # tests below monkeypatch nodes.StreamEngine; keep the original
from rtpkg.rt_capture import CameraCapture, fit_frame  # noqa: E402
from rtpkg.rt_playout import Playout  # noqa: E402
from rtpkg.rt_preprocess import make_condition  # noqa: E402
from rtpkg.rt_stream import StreamEngine  # noqa: E402
from rtpkg.rt_types import IOConfig, Live  # noqa: E402
from rtpkg import rt_backend  # noqa: E402
from rtpkg.rt_presets import PRESETS, PRESET_NAMES  # noqa: E402


def make_io(**kw):
    base = dict(width=128, height=128, camera_index=0, camera_backend="auto", camera_width=640,
                camera_height=360, camera_fps=30, mirror=False, ndi_enabled=True, ndi_name="t",
                output_fps=30, output_width=0, output_height=0)
    base.update(kw)
    return IOConfig(**base)


def make_live(**kw):
    base = dict(prompt="p", negative_prompt="n", steps=4, strength=0.5, guidance=1.0, seed=1, window=8,
                sample_fps=12.0, cn_mode="off", cn_model="x", cn_scale=0.8, canny_lo=100, canny_hi=200,
                static_threshold=0.0, latency_ms=300, interpolate=True, new_frames=3, cn_steps=1,
                eta=0.3)
    base.update(kw)
    return Live(**base)


class FakeDev:
    """Pretends to be cv2.VideoCapture at 30 fps; frame colour encodes the frame index."""
    def __init__(self):
        self.n = 0
        self.t_next = time.monotonic()

    def read(self):
        self.t_next += 1 / 30.0
        d = self.t_next - time.monotonic()
        if d > 0:
            time.sleep(d)
        self.n += 1
        img = np.full((360, 640, 3), self.n % 250, np.uint8)
        return True, img

    def release(self):
        pass


class FakeCamera(CameraCapture):
    def _open_device(self):
        return FakeDev()


class FakeBackend:
    def __init__(self, delay=0.05):
        self.delay = delay
        self.calls = []
        self.loaded = False
        self.cn_error = None
        self.stage = 'idle'
        self.last_steps = 2

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def process(self, window, n_new, live):
        time.sleep(self.delay)
        self.calls.append((len(window), n_new))
        h, w = window[0].rgb.shape[:2]
        return np.stack([f.rgb for f in window[-n_new:]])

    def vram_gb(self):
        return 1.5


class FakeNdi:
    def __init__(self, name, w, h, fps):
        self.frames = []
        self.size = (w, h)
        self.closed = False

    def send(self, rgb):
        self.frames.append(rgb.copy())

    def close(self):
        self.closed = True


def test_fit_frame():
    img = np.zeros((360, 640, 3), np.uint8)
    img[:, :320] = (0, 0, 255)       # BGR red on the left half
    out = fit_frame(img, 128, 128, mirror=False)
    assert out.shape == (128, 128, 3)
    assert out[64, 5].tolist() == [255, 0, 0], out[64, 5]       # converted to RGB
    mir = fit_frame(img, 128, 128, mirror=True)
    assert mir[64, 5].tolist() != out[64, 5].tolist()
    print("ok fit_frame")


def test_preprocess():
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[:, 32:] = 255
    for mode in ("canny", "lineart_approx"):
        c = make_condition(rgb, mode)
        assert c.shape == (64, 64, 3) and c.dtype == np.uint8 and c.max() > 0, mode
    assert make_condition(rgb, "passthrough") is rgb
    print("ok preprocess")


def test_playout():
    p = Playout()
    a = np.zeros((4, 4, 3), np.uint8)
    b = np.full((4, 4, 3), 200, np.uint8)
    assert p.get(1.0)[0] is None
    p.push(10.0, a)
    p.push(10.1, b)
    f, under = p.get(10.05)
    assert not under and 95 <= int(f[0, 0, 0]) <= 105, f[0, 0, 0]
    f, under = p.get(10.05, interpolate=False)
    assert int(f[0, 0, 0]) == 0
    f, under = p.get(11.0)
    assert under and int(f[0, 0, 0]) == 200
    f, under = p.get(5.0)                 # before the first frame -> first frame, no underrun
    assert not under and int(f[0, 0, 0]) == 0
    p2 = Playout()
    p2.push(0.0, a)
    p2.push(5.0, b)                        # big gap -> hold, don't cross-fade
    assert int(p2.get(2.5)[0][0, 0, 0]) == 0
    print("ok playout")


def test_window_sampling():
    cam = FakeCamera(make_io())
    cam.start()
    time.sleep(1.5)
    w = cam.sample_window(8, 12.0)
    cam.stop()
    assert len(w) == 8
    ts = [f.ts for f in w]
    assert ts == sorted(ts)
    gaps = np.diff(ts)
    assert 0.05 < gaps.mean() < 0.12, gaps       # ~1/12 s spacing
    assert 25 < cam.measured_fps < 35, cam.measured_fps
    print("ok window sampling (mean gap %.3fs, cam %.1f fps)" % (gaps.mean(), cam.measured_fps))


def test_engine_end_to_end():
    backend = FakeBackend(delay=0.05)
    ndi_holder = []

    def ndi_factory(name, w, h, fps):
        n = FakeNdi(name, w, h, fps)
        ndi_holder.append(n)
        return n

    eng = StreamEngine(backend, camera_factory=FakeCamera, ndi_factory=ndi_factory)
    eng.load()
    assert backend.loaded
    eng.configure(make_io(output_width=256, output_height=256), make_live())
    time.sleep(3.0)
    status = eng.status()
    print("   status:", status)
    n = ndi_holder[0]
    assert eng.passes > 5, eng.passes
    assert eng.preview is not None and eng.preview.shape == (128, 128, 3)
    assert 20 < len(n.frames) < 110, len(n.frames)                 # ~30 fps for ~3 s
    assert n.frames[-1].shape == (256, 256, 3)                      # upscaled to the NDI size
    assert eng.error is None, eng.error
    # live parameter change reaches the engine without restarting IO
    cam_before = eng.capture
    eng.configure(make_io(output_width=256, output_height=256), make_live(prompt="changed", window=6))
    assert eng.capture is cam_before and eng.live.prompt == "changed"
    time.sleep(0.7)                                   # let a few passes run with window=6
    # IO change restarts only the IO
    eng.configure(make_io(output_width=320, output_height=320), make_live())
    assert eng.capture is not cam_before and n.closed and len(ndi_holder) == 2
    time.sleep(1.0)
    assert ndi_holder[1].frames and ndi_holder[1].frames[-1].shape == (320, 320, 3)
    eng.shutdown()
    assert not backend.loaded and ndi_holder[1].closed
    sizes = {c[0] for c in backend.calls}
    assert 8 in sizes and 6 in sizes, sizes
    assert min(c[1] for c in backend.calls) >= 3, backend.calls   # new_frames=3 stride respected
    print("ok engine end-to-end (%d passes, %d NDI frames)" % (len(backend.calls), len(n.frames)))


def test_static_skip():
    backend = FakeBackend(delay=0.01)
    eng = StreamEngine(backend, camera_factory=FakeCamera, ndi_factory=FakeNdi)
    eng.load()
    # FakeDev frames change brightness every frame (mean diff ~12 between samples); a huge threshold skips
    eng.configure(make_io(ndi_enabled=False), make_live(static_threshold=200.0))
    time.sleep(2.5)
    eng.shutdown()
    assert eng.skipped > 3 and eng.passes >= 1, (eng.skipped, eng.passes)   # skips, but forces ~1 pass/s
    print("ok static skip (%d skipped, %d passes)" % (eng.skipped, eng.passes))


def test_node_wrapper():
    inp = nodes.RTAnimateDiffStream.INPUT_TYPES()
    assert "required" in inp and "prompt" in inp["required"]
    # every widget the run() signature needs must be declared
    import inspect
    sig = inspect.signature(nodes.RTAnimateDiffStream.run)
    declared = set(inp["required"]) | set(inp.get("optional", {}))
    missing = [p for p in sig.parameters if p != "self" and p not in declared]
    assert not missing, missing
    assert len(nodes.RTAnimateDiffStream.RETURN_TYPES) == len(nodes.RTAnimateDiffStream.RETURN_NAMES)

    holder = {}
    real_engine = REAL_ENGINE

    class TestEngine(real_engine):
        def __init__(self, backend):
            super().__init__(FakeBackend(0.03), camera_factory=FakeCamera, ndi_factory=FakeNdi)
            holder["e"] = self

    nodes.StreamEngine = TestEngine
    nodes._make_backend = lambda cfg: None
    kwargs = dict(
        running=True, checkpoint="sd15_test.safetensors", preset="custom", sampler="euler_trailing",
        motion_adapter="a.safetensors", prompt="p", new_frames_per_pass=3, controlnet_steps=1,
        negative_prompt="n", width=128, height=128, steps=4, strength=0.5, guidance=1.0, seed=1,
        window_frames=8, sample_fps=12.0, camera_index=0, camera_backend="auto", mirror=False,
        controlnet_mode="off", controlnet_model="x", controlnet_strength=0.8, canny_low=100,
        canny_high=200, ndi_enabled=True, ndi_name="n", output_fps=30, output_width=0, output_height=0,
        interpolate=True, latency_ms=300, static_threshold=0.0, use_taesd=True, preview_ms=300)
    node = nodes.RTAnimateDiffStream()
    img, status = node.run(**kwargs)
    img, status = node.run(**kwargs)                  # second queue item must reuse the engine
    first = holder["e"]
    assert img.shape == (1, 128, 128, 3) and img.dtype == np.float32
    assert "gen" in status, status
    node.run(**dict(kwargs, prompt="new prompt"))
    assert nodes.MANAGER.engine is first and first.live.prompt == "new prompt"
    node.run(**dict(kwargs, motion_adapter="b.safetensors"))   # model change -> new engine
    assert nodes.MANAGER.engine is not first
    img, status = node.run(**dict(kwargs, running=False))
    assert status == "stopped" and nodes.MANAGER.engine is None
    print("ok node wrapper")


class _Cfg:
    num_train_timesteps = 1000


class FakeSched:
    """Records set_timesteps calls like diffusers' schedulers do."""
    order = 1

    def __init__(self, custom_ok=True):
        self.config = _Cfg()
        self.custom_ok = custom_ok
        self.timesteps = []
        self.begin = None

    def set_timesteps(self, num_inference_steps=None, device=None, timesteps=None):
        if timesteps is not None:
            if not self.custom_ok:
                raise TypeError("no custom timesteps")
            self.timesteps = list(timesteps)
        else:
            n = num_inference_steps
            self.timesteps = [int(round(999 - i * 1000.0 / n)) for i in range(n)]   # trailing grid

    def set_begin_index(self, i):
        self.begin = i


def test_schedule():
    s = FakeSched()
    ts, begin = rt_backend.build_schedule(s, "lcm", 1, 0.5)
    assert list(ts) == [499] and begin is None, ts          # 1 step at noise level 0.5, snapped to the LCM grid
    ts, _ = rt_backend.build_schedule(s, "tcd", 2, 0.6)
    assert list(ts) == [599, 299], ts
    ts, _ = rt_backend.build_schedule(s, "lcm", 4, 1.0)
    assert list(ts) == [999, 759, 499, 259], ts              # exactly LCM's own 4-step grid
    assert all((int(x) + 1) % 20 == 0 for x in ts)
    ts, _ = rt_backend.build_schedule(s, "lcm", 3, 0.0)     # clamped to 0.05 noise level
    assert list(ts) == [59, 39, 19], ts
    # grid samplers keep the tail of the trained grid (img2img convention)
    ts, begin = rt_backend.build_schedule(s, "euler_trailing", 2, 0.5)
    assert list(ts) == [499] and begin == 1, (ts, begin)
    ts, begin = rt_backend.build_schedule(s, "euler_trailing", 2, 1.0)
    assert list(ts) == [999, 499] and begin == 0, (ts, begin)
    ts, begin = rt_backend.build_schedule(s, "euler_trailing", 1, 0.3)
    assert len(ts) == 1 and begin == 0                      # always at least one step
    # a scheduler without custom timesteps falls back to the grid instead of crashing
    ts, begin = rt_backend.build_schedule(FakeSched(custom_ok=False), "lcm", 2, 0.5)
    assert len(ts) == 1, ts
    print("ok schedule")


def test_shared_noise():
    mod = types.ModuleType("fake_sched_mod")
    calls = []

    def randn_tensor(shape, generator=None, device=None, dtype=None, **kw):
        calls.append(tuple(shape))
        return "fresh"

    mod.randn_tensor = randn_tensor
    sys.modules["fake_sched_mod"] = mod

    class Sched:
        pass

    Sched.__module__ = "fake_sched_mod"

    class Noise:
        shape = (1, 4, 8, 6, 6)
        device = "cpu"
        dtype = "f16"

        def to(self, device=None, dtype=None):
            return "shared"

    with rt_backend.shared_step_noise(Sched(), Noise()):
        assert mod.randn_tensor((1, 4, 8, 6, 6)) == "shared"
        assert mod.randn_tensor((2, 2)) == "fresh"           # other shapes pass through
    assert mod.randn_tensor is randn_tensor                    # restored
    with rt_backend.shared_step_noise(object(), Noise()):      # scheduler module without randn_tensor
        pass
    print("ok shared noise")


def test_presets():
    assert set(PRESET_NAMES) - {"custom"} == set(PRESETS)
    for name, p in PRESETS.items():
        assert p["sampler"] in rt_backend.SAMPLERS, name
        assert p["adapter"] and p["steps"] in (1, 2), name
        assert p["evidence"] in ("documented", "experimental"), name
        assert not p["lora"] or p["lora"].count("::") == 1, name
    print("ok presets")


def test_node_presets_and_loras():
    holder = {}
    real_engine = REAL_ENGINE

    class Capture(real_engine):
        def __init__(self, backend):
            super().__init__(FakeBackend(0.02), camera_factory=FakeCamera, ndi_factory=FakeNdi)
            holder["e"] = self

    seen = []
    nodes.StreamEngine = Capture
    nodes._make_backend = lambda cfg: seen.append(cfg)
    kw = dict(
        running=True, checkpoint="c.safetensors", preset="animatelcm", sampler="euler_trailing",
        motion_adapter="ignored", prompt="p", negative_prompt="n", width=128, height=128, steps=9,
        strength=0.5, guidance=3.0, seed=1, window_frames=8, new_frames_per_pass=3, sample_fps=12.0,
        camera_index=0, camera_backend="auto", mirror=False, controlnet_mode="off", controlnet_model="x",
        controlnet_strength=0.8, controlnet_steps=1, canny_low=100, canny_high=200, ndi_enabled=False,
        ndi_name="n", output_fps=30, output_width=0, output_height=0, interpolate=True, latency_ms=0,
        static_threshold=0.0, use_taesd=True, preview_ms=100, lora_1="style.safetensors",
        lora_1_weight=0.6, lora_2="none")
    node = nodes.RTAnimateDiffStream()
    node.run(**kw)
    cfg = nodes.MANAGER.model_cfg
    assert cfg.sampler == "lcm" and cfg.motion_adapter == "wangfuyun/AnimateLCM", cfg
    assert cfg.loras == (("wangfuyun/AnimateLCM::AnimateLCM_sd15_t2v_lora.safetensors", 0.8),
                         ("style.safetensors", 0.6)), cfg.loras      # speed LoRA first, 'none' dropped
    live = nodes.MANAGER.engine.live
    assert live.steps == 2 and live.guidance == 1.0, live                 # preset overrides widgets
    assert live.new_frames == 3 and live.latency_ms == 0
    node.run(**dict(kw, lora_1_weight=0.9))                               # LoRA change -> reload
    assert nodes.MANAGER.model_cfg.loras[1][1] == 0.9
    node.run(**dict(kw, running=False))
    assert nodes.MANAGER.engine is None
    print("ok node presets + loras")


if __name__ == "__main__":
    test_fit_frame()
    test_preprocess()
    test_playout()
    test_window_sampling()
    test_engine_end_to_end()
    test_static_skip()
    test_node_wrapper()
    test_schedule()
    test_shared_noise()
    test_presets()
    test_node_presets_and_loras()
    print("ALL OK")
