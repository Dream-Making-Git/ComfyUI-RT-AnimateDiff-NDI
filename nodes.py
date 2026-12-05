"""ComfyUI node: OBS / webcam  ->  AnimateDiff (SD1.5) + ControlNet  ->  NDI, in real time.

The node does not push every video frame through ComfyUI's graph executor (which re-runs the graph
per queue item and can't keep temporal state). Instead the first execution starts a background
engine (camera thread, diffusion thread, NDI thread). Later executions - e.g. with Auto Queue
enabled - just push the current widget values to the running engine and return the latest preview.
"""
import gc
import os
import threading
import time

import numpy as np

import folder_paths

from .rt_backend import SAMPLERS
from .rt_preprocess import MODES as CN_MODES
from .rt_presets import PRESET_NAMES, PRESETS, tooltip as preset_tooltip
from .rt_stream import StreamEngine
from .rt_types import IOConfig, Live, ModelConfig

# ---------------------------------------------------------------- model folders / resolver
_ADAPTER_DIR = os.path.join(folder_paths.models_dir, "animatediff_models")
try:
    folder_paths.add_model_folder_path("animatediff_models", _ADAPTER_DIR)
except Exception:
    pass


def _resolve(kind, spec):
    spec = (spec or "").strip()
    if not spec or os.path.exists(spec):
        return spec
    folder = {"checkpoint": "checkpoints", "adapter": "animatediff_models",
              "controlnet": "controlnet", "lora": "loras"}.get(kind)
    try:
        path = folder_paths.get_full_path(folder, spec) if folder else None
    except Exception:
        path = None
    return path or spec


def _make_backend(model_cfg):
    from .rt_backend import DiffusersBackend
    return DiffusersBackend(model_cfg, _resolve)


# ---------------------------------------------------------------------------- engine manager
class _Manager:
    def __init__(self):
        self.lock = threading.Lock()
        self.engine = None
        self.model_cfg = None

    def stop(self):
        with self.lock:
            self._stop_locked()

    def _stop_locked(self):
        if self.engine is not None:
            self.engine.shutdown()
            self.engine = None
            self.model_cfg = None
            gc.collect()

    def ensure(self, model_cfg, io_cfg, live):
        with self.lock:
            if self.engine is not None and self.model_cfg != model_cfg:
                self._stop_locked()
            if self.engine is None:
                engine = StreamEngine(_make_backend(model_cfg))
                engine.load()                       # slow the first time; raises on bad paths/files
                self.engine, self.model_cfg = engine, model_cfg
            self.engine.configure(io_cfg, live)
            return self.engine


MANAGER = _Manager()


def _atexit():
    try:
        MANAGER.stop()
    except Exception:
        pass


import atexit  # noqa: E402
atexit.register(_atexit)


def _check_interrupt():
    try:
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


# ------------------------------------------------------------------------------------- node
class RTAnimateDiffStream:
    @classmethod
    def INPUT_TYPES(cls):
        ckpts = folder_paths.get_filename_list("checkpoints") or ["(none found)"]
        T = "tooltip"
        return {
            "required": {
                "running": ("BOOLEAN", {"default": True, T: "Off = stop the stream and free the GPU."}),
                "checkpoint": (ckpts, {T: "SD1.5 checkpoint. Stylised models work best with Lightning."}),
                "preset": (PRESET_NAMES, {"default": "lightning_2step", T: preset_tooltip()}),
                "sampler": (SAMPLERS, {T: "Only used with preset=custom. euler_trailing = AnimateDiff-Lightning; "
                                          "lcm / tcd = consistency models (any step count, strength = noise level); "
                                          "ddim_trailing = Hyper-SD 2-step."}),
                "motion_adapter": ("STRING", {
                    "default": "animatediff_lightning_2step_diffusers.safetensors",
                    T: "Diffusers-format AnimateDiff motion adapter. A filename in models/animatediff_models, "
                       "or a filename from the ByteDance/AnimateDiff-Lightning repo (auto-downloaded)."}),
                "prompt": ("STRING", {"multiline": True, "default": "a neon cyberpunk portrait, vivid colors, detailed"}),
                "negative_prompt": ("STRING", {"multiline": True, "default": "blurry, low quality, deformed"}),
                "width": ("INT", {"default": 384, "min": 256, "max": 768, "step": 64,
                                  T: "Processing width. 384 is a good start on a 6 GB laptop 3060."}),
                "height": ("INT", {"default": 384, "min": 256, "max": 768, "step": 64}),
                "steps": ("INT", {"default": 2, "min": 1, "max": 8,
                                  T: "Match the distilled model (2 for the 2-step file). With lcm/tcd this is the "
                                     "number of steps actually run."}),
                "strength": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05,
                                       T: "How far the result may drift from the camera image. lcm/tcd: starting "
                                          "noise level (1 step: 0.3-0.7 keeps the camera structure). "
                                          "Lightning/DDIM: steps actually run = int(steps*strength)."}),
                "guidance": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 4.0, "step": 0.1,
                                       T: "1.0 = no CFG (fastest). Above 1.0 doubles the GPU cost."}),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 2**32 - 1}),
                "window_frames": ("INT", {"default": 8, "min": 4, "max": 16,
                                          T: "Frames AnimateDiff sees at once. More = smoother, slower."}),
                "new_frames_per_pass": ("INT", {"default": 3, "min": 1, "max": 16,
                                                T: "A pass starts once this many new frames exist; the rest of the "
                                                   "window is temporal context. Higher = fewer wasted UNet evals "
                                                   "per output frame (faster) but more latency."}),
                "sample_fps": ("FLOAT", {"default": 12.0, "min": 4.0, "max": 30.0, "step": 1.0,
                                         T: "Temporal spacing of the window and the max generation rate."}),
                "camera_index": ("INT", {"default": 0, "min": 0, "max": 16,
                                         T: "OBS Virtual Camera index (run tools/list_cameras.py)."}),
                "camera_backend": (["auto", "dshow", "msmf", "v4l2", "avfoundation"], {}),
                "mirror": ("BOOLEAN", {"default": False}),
                "controlnet_mode": (CN_MODES, {T: "off | canny | lineart_approx | passthrough (see README)."}),
                "controlnet_model": ("STRING", {
                    "default": "lllyasviel/control_v11p_sd15_canny",
                    T: "HF repo id, diffusers folder, or a file in models/controlnet. Loaded on first use."}),
                "controlnet_strength": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05}),
                "controlnet_steps": ("INT", {"default": 1, "min": 1, "max": 8,
                                             T: "ControlNet runs on the first N steps; later steps reuse its output. "
                                                "1 = cheapest."}),
                "canny_low": ("INT", {"default": 100, "min": 0, "max": 255}),
                "canny_high": ("INT", {"default": 200, "min": 0, "max": 255}),
                "ndi_enabled": ("BOOLEAN", {"default": True}),
                "ndi_name": ("STRING", {"default": "ComfyUI-RT"}),
                "output_fps": ("INT", {"default": 30, "min": 5, "max": 60}),
                "output_width": ("INT", {"default": 0, "min": 0, "max": 3840,
                                         T: "NDI output width. 0 = same as processing width."}),
                "output_height": ("INT", {"default": 0, "min": 0, "max": 2160}),
                "interpolate": ("BOOLEAN", {"default": True,
                                            T: "Cross-fade between generated frames to hit output_fps smoothly."}),
                "latency_ms": ("INT", {"default": 0, "min": 0, "max": 3000,
                                       T: "Playout delay. 0 = automatic (stride + 1.5x pass time + margin). "
                                          "Raise manually if 'hold %' in the status stays high."}),
                "static_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                               T: "Skip diffusion while the camera image is static "
                                                  "(0 = off). Saves heat/power on a laptop."}),
                "use_taesd": ("BOOLEAN", {"default": True,
                                          T: "Tiny VAE (madebyollin/taesd). Much faster. Reloads models when changed."}),
                "preview_ms": ("INT", {"default": 500, "min": 50, "max": 5000,
                                       T: "How often the ComfyUI preview refreshes when Auto Queue is on."}),
            },
            "optional": {
                "lora_1": ("STRING", {"default": "", T: "Style LoRA: filename in models/loras, or repo_id::file.safetensors. "
                                                        "With preset=custom this is also where a speed LoRA goes. "
                                                        "Fused at load: changing it reloads the models. Needs `peft`."}),
                "lora_1_weight": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "lora_2": ("STRING", {"default": "", T: "Second LoRA, same format."}),
                "lora_2_weight": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "tcd_eta": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05,
                                      T: "TCD only: 0 = deterministic (steadier video), 1 = most stochastic."}),
                "base_model_override": ("STRING", {
                    "default": "", T: "HF repo id or diffusers folder to use instead of 'checkpoint'."}),
                "camera_width": ("INT", {"default": 1280, "min": 0, "max": 3840}),
                "camera_height": ("INT", {"default": 720, "min": 0, "max": 2160}),
                "camera_fps": ("INT", {"default": 30, "min": 0, "max": 120}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("preview", "status")
    FUNCTION = "run"
    CATEGORY = "realtime/animatediff"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")      # always re-run so the live widget values reach the engine

    def run(self, running, checkpoint, preset, sampler, motion_adapter, prompt, negative_prompt, width,
            height, steps, strength, guidance, seed, window_frames, new_frames_per_pass, sample_fps,
            camera_index, camera_backend, mirror, controlnet_mode, controlnet_model, controlnet_strength,
            controlnet_steps, canny_low, canny_high, ndi_enabled, ndi_name, output_fps, output_width,
            output_height, interpolate, latency_ms, static_threshold, use_taesd, preview_ms,
            lora_1="", lora_1_weight=1.0, lora_2="", lora_2_weight=1.0, tcd_eta=0.3,
            base_model_override="", camera_width=1280, camera_height=720, camera_fps=30):
        import torch

        if not running:
            MANAGER.stop()
            blank = np.zeros((1, int(height), int(width), 3), np.float32)
            return (torch.from_numpy(blank), "stopped")

        base = (base_model_override or "").strip() or checkpoint
        if preset != "custom":
            p = PRESETS[preset]
            motion_adapter, sampler = p["adapter"], p["sampler"]
            steps, guidance = p["steps"], p["guidance"]
            tcd_eta = p.get("eta", tcd_eta)
            speed_lora = (p["lora"], p["lora_weight"])
        else:
            speed_lora = ("", 1.0)
        loras = tuple((spec.strip(), float(w)) for spec, w in
                      (speed_lora, (lora_1, lora_1_weight), (lora_2, lora_2_weight))
                      if spec and spec.strip() and spec.strip().lower() != "none" and abs(float(w)) > 1e-6)
        model_cfg = ModelConfig(base_model=base, motion_adapter=motion_adapter.strip(),
                                use_taesd=bool(use_taesd), sampler=sampler, loras=loras)
        io_cfg = IOConfig(
            width=int(width), height=int(height), camera_index=int(camera_index),
            camera_backend=camera_backend, camera_width=int(camera_width), camera_height=int(camera_height),
            camera_fps=int(camera_fps), mirror=bool(mirror), ndi_enabled=bool(ndi_enabled),
            ndi_name=ndi_name.strip() or "ComfyUI-RT", output_fps=int(output_fps),
            output_width=int(output_width), output_height=int(output_height))
        live = Live(
            prompt=prompt, negative_prompt=negative_prompt, steps=int(steps), strength=float(strength),
            guidance=float(guidance), seed=int(seed), window=int(window_frames),
            sample_fps=float(sample_fps), cn_mode=controlnet_mode, cn_model=controlnet_model.strip(),
            cn_scale=float(controlnet_strength), canny_lo=int(canny_low), canny_hi=int(canny_high),
            static_threshold=float(static_threshold), latency_ms=int(latency_ms),
            interpolate=bool(interpolate), new_frames=int(new_frames_per_pass),
            cn_steps=int(controlnet_steps), eta=float(tcd_eta))

        engine = MANAGER.ensure(model_cfg, io_cfg, live)

        # throttle: wait for fresh output (or the preview interval) so Auto Queue doesn't spin
        deadline = time.monotonic() + preview_ms / 1000.0
        while time.monotonic() < deadline:
            _check_interrupt()
            time.sleep(0.01)

        frame = engine.preview
        if frame is None:
            frame = np.zeros((int(height), int(width), 3), np.uint8)
        img = torch.from_numpy(frame.astype(np.float32) / 255.0)[None]
        return (img, engine.status())


NODE_CLASS_MAPPINGS = {"RTAnimateDiffStream": RTAnimateDiffStream}
NODE_DISPLAY_NAME_MAPPINGS = {"RTAnimateDiffStream": "RT AnimateDiff Stream (Camera → NDI)"}
