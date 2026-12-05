"""Run the real diffusion backend on synthetic (or still-image) frames - no OBS, camera, NDI or
ComfyUI UI needed. Use it to (a) reproduce an error with a full traceback and the failing stage,
(b) time a preset on your GPU.

Run with ComfyUI's Python, e.g. on Windows portable:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI-RT-AnimateDiff-NDI\\tools\\selftest.py ^
        --base ComfyUI\\models\\checkpoints\\yourmodel.safetensors --preset lightning_2step

Options: --size 384  --window 8  --new 3  --steps 2  --strength 0.5  --controlnet canny
         --image some.jpg   (use a still instead of the moving test pattern)
         --adapter/--sampler/--lora overrides when --preset custom
It writes selftest_out.png next to where you run it.
"""
import argparse
import importlib
import os
import sys
import time
import traceback
import types

import cv2
import numpy as np

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pkg = types.ModuleType("rtpkg")
pkg.__path__ = [PKG_DIR]
sys.modules["rtpkg"] = pkg
backend_mod = importlib.import_module("rtpkg.rt_backend")
presets_mod = importlib.import_module("rtpkg.rt_presets")
types_mod = importlib.import_module("rtpkg.rt_types")
capture_mod = importlib.import_module("rtpkg.rt_capture")


def make_frames(n, size, image=None):
    frames = []
    for i in range(n):
        if image is not None:
            rgb = cv2.cvtColor(cv2.resize(image, (size, size)), cv2.COLOR_BGR2RGB)
        else:
            yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
            rgb = np.stack([xx, yy, 0.5 + 0.5 * np.sin(6.28 * (xx + yy + i / 24.0))], -1)
            rgb = (rgb * 255).astype(np.uint8)
            cx = int(size * (0.3 + 0.4 * (i % 24) / 24.0))
            cv2.circle(rgb, (cx, size // 2), size // 6, (255, 220, 180), -1)
        frames.append(capture_mod.Frame(i / 12.0, rgb, i + 1))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="checkpoint file, diffusers folder or HF repo id")
    ap.add_argument("--preset", default="lightning_2step", choices=presets_mod.PRESET_NAMES)
    ap.add_argument("--adapter", default="animatediff_lightning_2step_diffusers.safetensors")
    ap.add_argument("--sampler", default="euler_trailing", choices=backend_mod.SAMPLERS)
    ap.add_argument("--lora", action="append", default=[], help="spec[:weight], repeatable")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--new", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--prompt", default="a neon cyberpunk portrait, vivid colors, detailed")
    ap.add_argument("--controlnet", default="off", choices=["off", "canny", "lineart_approx", "passthrough"])
    ap.add_argument("--controlnet-model", default="lllyasviel/control_v11p_sd15_canny")
    ap.add_argument("--no-taesd", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--roundtrip", action="store_true",
                    help="only test the VAE: encode the frames and decode them again (no diffusion)")
    ap.add_argument("--debug", action="store_true", help="print latent statistics for every pass")
    ap.add_argument("--shared-noise", action="store_true",
                    help="old behaviour: identical noise in every frame (for comparison)")
    a = ap.parse_args()
    if a.debug:
        os.environ["RT_DEBUG"] = "1"
    if a.shared_noise:
        os.environ["RT_SHARED_NOISE"] = "1"

    adapter, sampler, steps, guidance, eta = a.adapter, a.sampler, a.steps, a.guidance, 0.3
    loras = []
    for spec in a.lora:
        name, _, w = spec.rpartition(":") if spec.rpartition(":")[2].replace(".", "", 1).isdigit() else ("", "", "")
        loras.append((name, float(w)) if name else (spec, 1.0))
    if a.preset != "custom":
        p = presets_mod.PRESETS[a.preset]
        adapter, sampler, steps, guidance = p["adapter"], p["sampler"], p["steps"], p["guidance"]
        eta = p.get("eta", eta)
        if p["lora"]:
            loras.insert(0, (p["lora"], p["lora_weight"]))
    print("preset=%s adapter=%s sampler=%s steps=%d loras=%s" % (a.preset, adapter, sampler, steps, loras))

    cfg = types_mod.ModelConfig(base_model=a.base, motion_adapter=adapter, use_taesd=not a.no_taesd,
                                sampler=sampler, loras=tuple(loras))
    be = backend_mod.DiffusersBackend(cfg, lambda kind, spec: spec)
    live = types_mod.Live(
        prompt=a.prompt, negative_prompt="blurry, low quality", steps=steps, strength=a.strength,
        guidance=guidance, seed=1234, window=a.window, sample_fps=12.0, cn_mode=a.controlnet,
        cn_model=a.controlnet_model, cn_scale=0.8, canny_lo=100, canny_hi=200, static_threshold=0.0,
        latency_ms=0, interpolate=True, new_frames=a.new, cn_steps=1, eta=eta)
    image = cv2.imread(a.image) if a.image else None

    try:
        t0 = time.perf_counter()
        be.load()
        print("models loaded in %.1fs, VRAM %.2f GB" % (time.perf_counter() - t0, be.vram_gb()))
        frames = make_frames(a.window + a.passes * a.new, a.size, image)
        if a.roundtrip:
            torch = be.torch
            with torch.inference_mode():
                win = frames[:a.window]
                be._encode_missing(win)
                lat = torch.stack([f.lat for f in win])
                print("latents: std %.2f mean %.2f min %.1f max %.1f  (natural SD latents: std ~0.8-1.2)"
                      % (float(lat.float().std()), float(lat.float().mean()),
                         float(lat.float().min()), float(lat.float().max())))
                dec = be.vae.decode(lat / be.vae.config.scaling_factor).sample
                dec = ((dec.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
                dec = dec.permute(0, 2, 3, 1).cpu().numpy()
            orig = np.stack([f.rgb for f in win])
            print("roundtrip mean abs error: %.1f / 255  (good: < ~15)"
                  % float(np.abs(dec.astype(np.float32) - orig.astype(np.float32)).mean()))
            both = np.concatenate([np.concatenate(list(orig[:4]), 1), np.concatenate(list(dec[:4]), 1)], 0)
            cv2.imwrite("selftest_roundtrip.png", cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
            print("wrote selftest_roundtrip.png (top: input, bottom: after VAE round trip)")
            return
        times, out = [], None
        for k in range(a.passes):
            window = frames[k * a.new: k * a.new + a.window]
            t0 = time.perf_counter()
            out = be.process(window, a.new, live)
            be.torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000
            times.append(dt)
            print("pass %d: %.0f ms  (%d new frames, %d steps)  out %s mean=%.1f std=%.1f"
                  % (k, dt, a.new, be.last_steps, out.shape, out.mean(), out.std()))
        steady = times[2:] or times
        ms = sum(steady) / len(steady)
        print("steady pass %.0f ms -> %.1f generated fps | peak VRAM %.2f GB"
              % (ms, a.new * 1000.0 / ms, be.torch.cuda.max_memory_allocated() / 1024 ** 3))
        grid = np.concatenate(list(out), axis=1)
        cv2.imwrite("selftest_out.png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print("wrote selftest_out.png")
    except Exception as exc:
        traceback.print_exc()
        print("\nFAILED at stage '%s': %s" % (be.stage, exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
