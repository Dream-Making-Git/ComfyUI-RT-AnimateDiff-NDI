"""Plain config containers shared by the engine, the capture thread and the ComfyUI node.

Three tiers, by how expensive a change is:

* ModelConfig - changing it reloads the diffusion models (slow, tens of seconds).
* IOConfig    - changing it restarts the camera / NDI sender only (fast, models stay in VRAM).
* Live        - changing it takes effect on the very next diffusion pass (instant).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    base_model: str          # absolute path to a .safetensors/.ckpt, a diffusers folder, or an HF repo id
    motion_adapter: str      # AnimateDiff motion adapter (diffusers format): file, folder, HF repo id, or
                             # a filename from the ByteDance/AnimateDiff-Lightning repo
    use_taesd: bool = True   # tiny VAE: much faster encode/decode, slightly softer
    sampler: str = "euler_trailing"   # euler_trailing | lcm | tcd | ddim_trailing
    loras: tuple = ()        # ((spec, weight), ...) fused into the UNet at load time


@dataclass(frozen=True)
class IOConfig:
    width: int
    height: int
    camera_index: int
    camera_backend: str
    camera_width: int
    camera_height: int
    camera_fps: int
    mirror: bool
    ndi_enabled: bool
    ndi_name: str
    output_fps: int
    output_width: int        # 0 = same as processing width
    output_height: int       # 0 = same as processing height


@dataclass(frozen=True)
class Live:
    prompt: str
    negative_prompt: str
    steps: int
    strength: float
    guidance: float
    seed: int
    window: int
    sample_fps: float
    cn_mode: str             # off | canny | lineart_approx | passthrough
    cn_model: str
    cn_scale: float
    canny_lo: int
    canny_hi: int
    static_threshold: float  # 0 = never skip
    latency_ms: int          # 0 = automatic
    interpolate: bool
    new_frames: int = 3      # a pass starts once this many new frames are available (the rest of the
                             # window is temporal context)
    cn_steps: int = 1        # ControlNet is evaluated on the first N steps; later steps reuse its output
    eta: float = 0.3         # TCD stochasticity (0 = deterministic)
