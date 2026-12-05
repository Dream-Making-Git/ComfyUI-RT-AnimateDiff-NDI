# ComfyUI-RT-AnimateDiff-NDI

One ComfyUI node: **OBS Virtual Camera (or any webcam) → SD 1.5 + AnimateDiff (Lightning / LCM / Hyper-SD recipes, optional ControlNet) → NDI**, running continuously in the background so Resolume Arena can pick it up as an NDI source.

> **Status: not yet verified on a GPU.** The threading, windowing, scheduling math, playout and NDI-output logic is covered by `tests/test_logic.py` (fake camera / backend / NDI sender; all passing). The diffusers/GPU code in `rt_backend.py` follows the diffusers AnimateDiff + ControlNet API but has never run on real hardware by its author. If something fails, the node's `status` output names the **stage and source line** of the failure, and `tools/selftest.py` reproduces it without OBS (see Troubleshooting).

## How it works

ComfyUI's graph executor re-runs a prompt per queue item and keeps no temporal state, so it is a poor fit for 30 fps video. The first run starts a background engine:

```
camera thread → sliding window → diffusion thread → playout buffer → NDI thread (fixed fps)
```

Speed measures, in order of impact:

1. **1–2 step models** (presets below): AnimateDiff-Lightning, LCM, TCD / Hyper-SD recipes.
2. **Stride (`new_frames_per_pass`)**: a pass costs `window_frames × steps` UNet evaluations but yields only `new_frames_per_pass` frames; the rest of the window is temporal context. The old behaviour (as few as 1 new frame per pass) wasted most of the work. Default 3 of 8.
3. **ControlNet residual reuse (`controlnet_steps`)**: ControlNet runs on the first N steps only, later steps reuse its output (default 1).
4. **LoRAs are fused at load**, so they cost nothing per frame.
5. **Cached work**: each camera frame is VAE-encoded once, ControlNet maps once, text embeddings once; **TAESD** tiny VAE for encode/decode; **per-frame noise tied to the frame** (stable across passes, independent between frames; with LCM/TCD the noise injected between steps is the same).
6. **Static-scene skip** (optional) pauses diffusion while the image isn't changing.
7. **Playout buffer + cross-fade** turns bursty generation into a steady `output_fps` NDI stream; latency is automatic (stride + 1.5× pass time + margin) unless you set `latency_ms`.

## Presets (`preset` widget)

A preset fixes the model-side recipe: motion adapter, sampler, speed LoRA, steps, guidance. Prompt, strength, ControlNet and your own style LoRAs stay yours. `custom` uses the widgets directly.

| preset | recipe | evidence |
|---|---|---|
| `lightning_2step` (default) | AnimateDiff-Lightning 2-step, Euler trailing | documented by ByteDance; they report good quality, and that 3 steps on the 2-step model is better still |
| `lightning_1step` | AnimateDiff-Lightning 1-step | documented, but ByteDance calls it "research purposes only"; starts at t=999, so the camera image barely steers it, use ControlNet |
| `lcm_lora` | AnimateDiff v1.5-2 adapter + LCM-LoRA (SD1.5) + LCM scheduler | **experimental** combination |
| `animatelcm` | AnimateLCM adapter + its LoRA (0.8) + LCM scheduler | **experimental** at 1–2 steps; the model card shows 4–6 steps with guidance 2.0 |
| `hyper_sd_1step` | Hyper-SD SD1.5 1-step LoRA + TCD (eta 1.0) on the plain adapter | **experimental**; Hyper-SD documents it for stills, not AnimateDiff |
| `hyper_sd_2step` | Hyper-SD SD1.5 2-step LoRA + DDIM trailing on the plain adapter | **experimental**, same caveat |

"Experimental" means I assembled it from the parts' own documentation; nobody has verified the result looks good. Expect some to be soft, noisy or flickery, and compare them on your own footage.

**What `strength` means:** with `lcm`/`tcd` it is the *starting noise level* (0.3–0.7 keeps the camera's structure; `steps` = steps actually run). With `euler_trailing`/`ddim_trailing` those models were distilled on a fixed timestep grid, so `steps × strength` steps are run from the tail of that grid (2 steps × 0.5 = one step starting at t≈499).

**Your own LoRA / experimental adapter:** set `preset=custom`, pick `sampler`, put an adapter in `motion_adapter` (filename in `models/animatediff_models`, a `*_diffusers.safetensors` Lightning filename, a HF repo id, or a folder) and LoRAs in `lora_1`/`lora_2` (filename in `models/loras`, or `repo_id::file.safetensors` to auto-download). LoRAs are fused when models load, so changing one reloads the models. Needs `peft`.

## What to expect on a laptop RTX 3060 (6 GB)

Estimates, not measurements. Cost per pass ≈ `window_frames × steps run` UNet evaluations (+~30–40 % with ControlNet on the steps it runs), producing `new_frames_per_pass` frames. Use `tools/selftest.py` to measure your real number per preset.

| Goal | Settings |
|---|---|
| Fastest | `lightning_2step`, 320–384 px, `strength 0.5` (one step runs), `window_frames 6`, `new_frames_per_pass 4`, ControlNet off |
| Balanced | 384 px, `window_frames 8`, `new_frames_per_pass 3` |
| ControlNet | `controlnet_steps 1`, canny, 320–384 px |

Watch the `status` output: `gen` = real generated fps, `pass` = ms per pass (and steps run), `hold %` = how often the NDI sender repeated a frame. High hold → lower the load or raise `new_frames_per_pass` (more efficient) or `latency_ms`. For genuinely 20–30 fps of generation you would use StreamDiffusion img2img + TensorRT instead of AnimateDiff.

## Install (Windows, ComfyUI portable)

1. Copy this folder to `ComfyUI\custom_nodes\`.
2. `ComfyUI_windows_portable\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-RT-AnimateDiff-NDI\requirements.txt` (this update adds `peft`, needed for LoRAs). ComfyUI's CUDA PyTorch is used; don't reinstall torch.
3. Install the **NDI runtime**: "NDI Tools" from <https://ndi.video/tools/>. If `cyndilib` fails to import, `ndi-python` is used as a fallback.
4. Models: an SD 1.5 checkpoint in `models/checkpoints`. Everything else (Lightning adapters, LCM/Hyper-SD LoRAs, AnimateLCM, TAESD, the ControlNet) is auto-downloaded on first use, so the first run needs internet. Lightning files must be the `*_diffusers.safetensors` ones, not `*_comfyui.safetensors`.
5. Restart ComfyUI. The node is **RT AnimateDiff Stream (Camera → NDI)** under `realtime/animatediff`. If you used the previous version, delete the old node from your workflow and add it fresh (widgets changed).

## Use

1. OBS: **Start Virtual Camera**.
2. Find the camera index with `tools\list_cameras.py` (ComfyUI's Python), set `camera_index`.
3. Add the node, connect `preview` to a **Preview Image** node, queue once. The first run loads models.
4. It keeps running in the background. Enable **Auto Queue** to push widget changes (prompt, strength, ControlNet, seed...) live; model-side changes (preset, adapter, sampler, LoRAs, checkpoint, TAESD) reload the models.
5. Resolume Arena: Sources → NDI → `<YOUR-PC> (ComfyUI-RT)`.
6. `running` off + queue once stops everything and frees the GPU.

## ControlNet modes

| `controlnet_mode` | Control image | Pair with |
|---|---|---|
| `canny` | white edges (tune `canny_low/high`) | canny ControlNet |
| `lineart_approx` | adaptive-threshold lines | lineart ControlNet (rough) |
| `passthrough` | the camera frame itself | tile ControlNet, or a depth/pose image you already produce upstream |

With 1-step presets the camera image is weak input; ControlNet canny is what keeps the output tied to the camera.

## Troubleshooting

* **An error in the status line** now reads like `diffusion error at 'unet' [file.py:123 <- ...]: message`. The quoted stage is the step that failed; the full traceback is in the ComfyUI console. A `shape check '...'` message means a tensor had an unexpected shape and tells you which one.
* **`size of tensor a (18432) must match tensor b (2304)`** (fixed in this version): newer diffusers expect the text embeddings repeated once per frame, older ones repeat them inside the UNet. The node now tries the newer convention first, falls back to the older one, and logs which it found (`UNet takes per-frame text embeddings`).
* **Overcooked / blocky output:** fixed in this version. Earlier builds fed identical noise to every frame, which AnimateDiff was not trained on; each frame now has its own noise (kept for as long as the frame stays in the window). `tools\selftest.py --roundtrip` tests the VAE alone, `--debug` prints latent statistics per pass (natural SD latents have std about 0.8-1.2), `--shared-noise` restores the old behaviour for comparison (also `RT_DEBUG=1` / `RT_SHARED_NOISE=1` as environment variables). Keep the seed's 'control after generate' on **fixed**: a new seed regenerates all noise and flickers.
* **Reproduce without OBS/ComfyUI UI:** run `tools\selftest.py` with ComfyUI's Python, e.g. `python selftest.py --base C:\path\model.safetensors --preset lightning_2step`. It loads the real models, runs timed passes on synthetic frames, prints the failing stage with a full traceback, and writes `selftest_out.png`. If you report a bug, include its output and your `diffusers`/`torch` versions.
* **"Could not open camera"**: start the OBS Virtual Camera first, close other apps using it, try another index/backend.
* **"No working NDI backend"**: install NDI Tools and `pip install cyndilib`.
* **Motion adapter layout error**: use the `*_diffusers.safetensors` file.
* **"LoRA support needs the 'peft' package"**: `pip install peft` with ComfyUI's Python.
* **CUDA out of memory**: 384 px, `window_frames 4–6`, ControlNet off, `use_taesd` on, close other GPU apps.
* **NDI source not visible in Resolume**: allow Python/ComfyUI through the Windows firewall; same-network rules apply.

## Not included

NDI *input*, depth/pose preprocessors, TensorRT / `torch.compile` acceleration, audio.

Logic tests (no GPU): from this folder's parent directory, `python ComfyUI-RT-AnimateDiff-NDI/tests/test_logic.py`.
