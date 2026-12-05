"""Diffusion backend: SD1.5 + AnimateDiff + optional speed LoRAs + optional ControlNet, driven by a
sliding window of camera frames.

A hand-rolled loop instead of calling a diffusers pipeline per frame: text embeddings, noise, VAE
latents and ControlNet maps stay cached between passes, the tiny VAE can be used, and per-call
pipeline overhead disappears. The calls into diffusers mirror what AnimateDiffVideoToVideoPipeline /
AnimateDiffControlNetPipeline do internally.

``self.stage`` always names the step being executed, so an error message says where it happened.
"""
import contextlib
import os
import sys

import numpy as np

from .rt_preprocess import make_condition

LIGHTNING_REPO = "ByteDance/AnimateDiff-Lightning"
TAESD_REPO = "madebyollin/taesd"

SAMPLERS = ["euler_trailing", "lcm", "tcd", "ddim_trailing"]
# Consistency-style samplers accept any starting timestep, so `strength` becomes a continuous
# noise level. The others (Lightning / Hyper-SD 2-step) were distilled on a fixed timestep grid, so
# they keep the img2img convention of running the tail of that grid.
CONTINUOUS = ("lcm", "tcd")


# ------------------------------------------------------------------------------ pure helpers
def build_schedule(sch, sampler, steps, strength, device=None):
    """Configure ``sch`` for one pass. Returns ``(timesteps, begin_index_or_None)``."""
    steps = max(1, int(steps))
    strength = float(strength)
    if sampler in CONTINUOUS:
        top = int(getattr(sch.config, "num_train_timesteps", 1000)) - 1
        t0 = max(1, min(top, int(round(max(0.05, min(1.0, strength)) * top))))
        # LCM/TCD were distilled on timesteps k*j-1 (k = train_steps / original_inference_steps,
        # i.e. ..., 259, 499, 759, 999); stay on that grid or the scheduler warns and quality drops
        orig = int(getattr(sch.config, "original_inference_steps", None) or 50)
        k = max(1, (top + 1) // orig)
        ts = []
        for i in range(steps):
            t = int(round(t0 * (steps - i) / float(steps)))
            t = max(k - 1, int(round((t + 1) / float(k))) * k - 1)
            if not ts or t < ts[-1]:
                ts.append(t)
        try:
            sch.set_timesteps(num_inference_steps=None, device=device, timesteps=ts)
            return sch.timesteps, None
        except (TypeError, ValueError):
            pass  # scheduler build without custom timesteps: use the grid below
    sch.set_timesteps(steps, device=device)
    n_run = max(1, min(int(steps * strength + 1e-6), steps))
    order = getattr(sch, "order", 1)
    begin = (steps - n_run) * order
    return sch.timesteps[begin:], (begin if hasattr(sch, "set_begin_index") else None)


@contextlib.contextmanager
def shared_step_noise(sch, noise):
    """LCM/TCD inject fresh random noise on every intermediate step, per frame, which flickers in
    video. While active, the scheduler's ``randn_tensor`` returns ``noise`` (one noise map shared by
    all frames and all passes) whenever the requested shape matches."""
    mod = sys.modules.get(type(sch).__module__)
    orig = getattr(mod, "randn_tensor", None) if mod is not None else None
    if orig is None:
        yield
        return
    shape = tuple(noise.shape)

    def patched(s, generator=None, device=None, dtype=None, **kw):
        if tuple(s) == shape:
            return noise.to(device=device or noise.device, dtype=dtype or noise.dtype)
        return orig(s, generator=generator, device=device, dtype=dtype, **kw)

    setattr(mod, "randn_tensor", patched)
    try:
        yield
    finally:
        setattr(mod, "randn_tensor", orig)


def _check(name, tensor, expected):
    if tuple(tensor.shape) != tuple(expected):
        raise RuntimeError("shape check '%s': got %s, expected %s"
                           % (name, tuple(tensor.shape), tuple(expected)))


# --------------------------------------------------------------------------------- backend
class DiffusersBackend:
    def __init__(self, model_cfg, resolver):
        """``resolver(kind, spec) -> str`` maps a user string to an absolute file path when it names
        a file in ComfyUI's model folders (kind: checkpoint | adapter | controlnet | lora)."""
        self.cfg = model_cfg
        self.resolve = resolver
        self.loaded = False
        self.stage = "init"
        self.controlnet = None
        self._cn_tried = None
        self.cn_error = None
        self.last_steps = 0
        # diagnostics (env vars so they work from ComfyUI's launcher too)
        self.debug = bool(os.environ.get("RT_DEBUG"))                       # print latent statistics every pass
        self.shared_noise = bool(os.environ.get("RT_SHARED_NOISE"))  # old behaviour: one noise map for all frames
        self._embed_per_frame = None   # does this diffusers version want text embeds repeated per frame?
        self._prompt_key = None
        self._embeds = None
        self._noise_key = None
        self._noise = None

    # ------------------------------------------------------------------------------------ load
    def load(self):
        import torch
        from diffusers import StableDiffusionPipeline, UNetMotionModel

        self.stage = "load"
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available to PyTorch - this node needs an NVIDIA GPU.")
        self.torch = torch
        self.device = torch.device("cuda")
        self.dtype = torch.float16
        torch.set_grad_enabled(False)

        base = self.resolve("checkpoint", self.cfg.base_model)
        if os.path.isfile(base):
            try:
                pipe = StableDiffusionPipeline.from_single_file(
                    base, torch_dtype=self.dtype, load_safety_checker=False)
            except TypeError:
                pipe = StableDiffusionPipeline.from_single_file(base, torch_dtype=self.dtype)
        else:
            pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=self.dtype,
                                                           safety_checker=None)

        adapter = self._load_adapter(self.cfg.motion_adapter)
        unet = UNetMotionModel.from_unet2d(pipe.unet, adapter)
        self.unet = unet.to(self.device, self.dtype).eval()
        self.text_encoder = pipe.text_encoder.to(self.device, self.dtype).eval()
        self.tokenizer = pipe.tokenizer
        self.scheduler = self._make_scheduler(pipe.scheduler.config)

        if self.cfg.loras:
            self._fuse_loras(pipe, adapter)

        self.vae = pipe.vae
        if self.cfg.use_taesd:
            try:
                from diffusers import AutoencoderTiny
                self.vae = AutoencoderTiny.from_pretrained(TAESD_REPO, torch_dtype=self.dtype)
            except Exception as exc:  # offline first run etc.
                print("[RT-AnimateDiff] TAESD unavailable (%r); using the full VAE." % (exc,))
        self.vae = self.vae.to(self.device, self.dtype).eval()

        del pipe
        torch.cuda.empty_cache()
        self.loaded = True
        self.stage = "idle"

    def _make_scheduler(self, base_cfg):
        from diffusers import DDIMScheduler, EulerDiscreteScheduler, LCMScheduler, TCDScheduler
        s = self.cfg.sampler
        if s == "lcm":
            return LCMScheduler.from_config(base_cfg, beta_schedule="linear")
        if s == "tcd":
            return TCDScheduler.from_config(base_cfg)
        if s == "ddim_trailing":
            return DDIMScheduler.from_config(base_cfg, timestep_spacing="trailing", clip_sample=False,
                                             set_alpha_to_one=False)
        # Lightning is distilled for Euler with trailing timestep spacing
        return EulerDiscreteScheduler.from_config(base_cfg, timestep_spacing="trailing",
                                                  beta_schedule="linear")

    def _load_adapter(self, spec):
        from diffusers import MotionAdapter
        torch = self.torch
        spec = self.resolve("adapter", spec)
        if os.path.isdir(spec) or ("/" in spec and not os.path.isfile(spec)
                                   and not spec.endswith((".safetensors", ".ckpt", ".pth"))):
            return MotionAdapter.from_pretrained(spec, torch_dtype=self.dtype)
        path = spec
        if not os.path.isfile(path):
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(LIGHTNING_REPO, spec)
        adapter = MotionAdapter()
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(path)
        else:
            state = torch.load(path, map_location="cpu")
        try:
            adapter.load_state_dict(state)
        except RuntimeError as exc:
            raise RuntimeError(
                "Motion adapter %r does not match the diffusers MotionAdapter layout. Use the "
                "'..._diffusers.safetensors' files (e.g. animatediff_lightning_2step_diffusers"
                ".safetensors), not the '..._comfyui.safetensors' ones. (%s)" % (spec, str(exc)[:200]))
        return adapter

    def _lora_state(self, spec):
        torch = self.torch
        if "::" in spec:
            from huggingface_hub import hf_hub_download
            repo, fname = spec.split("::", 1)
            path = hf_hub_download(repo.strip(), fname.strip())
        else:
            path = self.resolve("lora", spec)
        if not os.path.isfile(path):
            raise RuntimeError("LoRA %r not found. Use a filename in models/loras or 'repo_id::file.safetensors'."
                               % (spec,))
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            return load_file(path)
        return torch.load(path, map_location="cpu")

    def _fuse_loras(self, pipe, adapter):
        """Fuse LoRAs into the weights once, so they cost nothing per frame. A throw-away
        AnimateDiffPipeline is used purely as the documented LoRA loader (needs `peft`)."""
        self.stage = "fuse loras"
        try:
            from diffusers import AnimateDiffPipeline
            holder = AnimateDiffPipeline(
                vae=pipe.vae, text_encoder=self.text_encoder, tokenizer=self.tokenizer, unet=self.unet,
                motion_adapter=adapter, scheduler=self.scheduler, feature_extractor=None,
                image_encoder=None)
            names, weights = [], []
            for i, (spec, weight) in enumerate(self.cfg.loras):
                name = "rt%d" % i
                holder.load_lora_weights(self._lora_state(spec), adapter_name=name)
                names.append(name)
                weights.append(float(weight))
            holder.set_adapters(names, weights)
            holder.fuse_lora(adapter_names=names)
            holder.unload_lora_weights()
            del holder
        except ImportError as exc:
            raise RuntimeError("LoRA support needs the 'peft' package: pip install peft (%s)" % (exc,))
        self.torch.cuda.empty_cache()

    def unload(self):
        for name in ("unet", "text_encoder", "vae", "controlnet", "scheduler"):
            if hasattr(self, name):
                setattr(self, name, None)
        self.loaded = False
        try:
            import gc
            gc.collect()
            self.torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------------------- controlnet
    def _ensure_controlnet(self, spec):
        """Lazy-load the ControlNet the first time it is needed (or when the model string changes)."""
        if self._cn_tried == spec:
            return
        self._cn_tried = spec
        self.cn_error = None
        self.controlnet = None
        try:
            from diffusers import ControlNetModel
            path = self.resolve("controlnet", spec)
            if os.path.isfile(path):
                cn = ControlNetModel.from_single_file(path, torch_dtype=self.dtype)
            else:
                cn = ControlNetModel.from_pretrained(path, torch_dtype=self.dtype)
            self.controlnet = cn.to(self.device, self.dtype).eval()
            self.torch.cuda.empty_cache()
        except Exception as exc:
            self.cn_error = "ControlNet load failed: %s" % (str(exc)[:200],)
            print("[RT-AnimateDiff] " + self.cn_error)

    # ----------------------------------------------------------------------------------- helpers
    def _text(self, prompt, negative):
        key = (prompt, negative)
        if key == self._prompt_key:
            return self._embeds
        self.stage = "text encode"
        outs = []
        for text in (negative, prompt):
            ids = self.tokenizer(text, padding="max_length", max_length=self.tokenizer.model_max_length,
                                 truncation=True, return_tensors="pt").input_ids.to(self.device)
            outs.append(self.text_encoder(ids)[0].to(self.dtype))
        self._embeds = (outs[1], outs[0])  # (positive, negative)
        self._prompt_key = key
        return self._embeds

    def _noise_for(self, window, hw, seed):
        """Noise for the window, shape [1,4,W,h,w]. AnimateDiff was trained on independent noise per
        frame, so each camera frame gets its own noise, generated once from (seed, frame id) and kept
        for as long as the frame stays in the window: a frame sees the same noise on every pass, which
        keeps flicker low without feeding the temporal layers identical noise."""
        torch = self.torch
        W = len(window)
        if self.shared_noise:   # diagnostic: the earlier behaviour (identical noise in every frame)
            key = (hw, seed)
            if key != self._noise_key:
                gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFF)
                n = torch.randn((1, 4, 1) + tuple(hw), generator=gen, dtype=torch.float32)
                self._noise = n.to(self.device, self.dtype)
                self._noise_key = key
            return self._noise.expand(-1, -1, W, -1, -1)
        arrs = []
        for f in window:
            if f.noise is None or f.noise_key != (hw, seed):
                gen = torch.Generator(device="cpu").manual_seed((int(seed) * 1000003 + f.fid) & 0xFFFFFFFFFFFF)
                n = torch.randn((4,) + tuple(hw), generator=gen, dtype=torch.float32)
                f.noise = n.to(self.device, self.dtype)
                f.noise_key = (hw, seed)
            arrs.append(f.noise)
        return torch.stack(arrs, dim=1).unsqueeze(0)

    def _encode_missing(self, window):
        torch = self.torch
        seen, need = set(), []
        for f in window:
            if f.lat is None and f.fid not in seen:
                seen.add(f.fid)
                need.append(f)
        if not need:
            return
        x = torch.from_numpy(np.stack([f.rgb for f in need])).to(self.device)
        x = x.permute(0, 3, 1, 2).to(self.dtype).div_(127.5).sub_(1.0)
        enc = self.vae.encode(x)
        lat = enc.latents if hasattr(enc, "latents") else enc.latent_dist.mean
        lat = lat * self.vae.config.scaling_factor
        for f, l in zip(need, lat):
            f.lat = l.clone()

    def _cond_tensor(self, window, live):
        torch = self.torch
        sig = (live.cn_mode, live.canny_lo, live.canny_hi)
        arrs = []
        for f in window:
            if f.cond_sig != sig:
                f.cond = make_condition(f.rgb, live.cn_mode, live.canny_lo, live.canny_hi)
                f.cond_sig = sig
            arrs.append(f.cond)
        x = torch.from_numpy(np.stack(arrs)).to(self.device)
        return x.permute(0, 3, 1, 2).to(self.dtype).div_(255.0)

    def _call_unet(self, x, t, embeds, frames, extra):
        """Call the motion UNet. Newer diffusers expect ``encoder_hidden_states`` already repeated
        once per frame (as AnimateDiffPipeline does); older ones repeat it inside the UNet. The first
        call tries the newer convention and falls back, then remembers which one works."""
        order = [self._embed_per_frame] if self._embed_per_frame is not None else [True, False]
        errors = []
        for per_frame in order:
            e = embeds.repeat_interleave(frames, dim=0) if per_frame else embeds
            try:
                out = self.unet(x, t, encoder_hidden_states=e, **extra).sample
            except RuntimeError as exc:
                errors.append("%s embeds: %s" % ("per-frame" if per_frame else "shared", str(exc)[:120]))
                continue
            if self._embed_per_frame is None:
                self._embed_per_frame = per_frame
                print("[RT-AnimateDiff] UNet takes %s text embeddings." % ("per-frame" if per_frame else "shared"))
            return out
        raise RuntimeError("UNet call failed: " + " | ".join(errors))

    # ------------------------------------------------------------------------------------ pass
    def process(self, window, n_new, live):
        """Run one diffusion pass over ``window`` (list of Frame, oldest first) and return the
        decoded images of its last ``n_new`` frames as uint8 [n_new, H, W, 3]."""
        torch = self.torch
        sampler = self.cfg.sampler
        with torch.inference_mode():
            W = len(window)
            self.stage = "vae encode"
            self._encode_missing(window)
            lat = torch.stack([f.lat for f in window], dim=0)           # [W,4,h,w]
            lat = lat.permute(1, 0, 2, 3).unsqueeze(0).contiguous()     # [1,4,W,h,w]
            h, w = lat.shape[-2:]
            _check("latents", lat, (1, 4, W, h, w))

            self.stage = "schedule"
            sch = self.scheduler
            timesteps, begin = build_schedule(sch, sampler, live.steps, live.strength, self.device)
            if begin is not None:
                sch.set_begin_index(begin)
            self.last_steps = len(timesteps)
            noise = self._noise_for(window, (h, w), live.seed)
            latents = sch.add_noise(lat, noise, timesteps[:1])
            _check("noisy latents", latents, (1, 4, W, h, w))
            if self.debug:
                print("[RT-AnimateDiff] steps %s | input latents std %.2f mean %.2f | noisy std %.2f"
                      % ([int(x) for x in timesteps], float(lat.float().std()), float(lat.float().mean()),
                         float(latents.float().std())))

            pos, neg = self._text(live.prompt, live.negative_prompt)
            use_cfg = live.guidance > 1.001
            embeds = torch.cat([neg, pos]) if use_cfg else pos

            cond = cn_embeds = None
            if live.cn_mode != "off":
                self.stage = "controlnet prep"
                self._ensure_controlnet(live.cn_model)
                if self.controlnet is not None:
                    cond = self._cond_tensor(window, live)
                    if use_cfg:
                        cond = torch.cat([cond, cond])
                    cn_embeds = embeds.repeat_interleave(W, dim=0)

            extra = {"eta": float(live.eta)} if sampler == "tcd" else {}
            cn_res = None
            with shared_step_noise(sch, noise):
                for i, t in enumerate(timesteps):
                    x = sch.scale_model_input(latents, t)
                    if use_cfg:
                        x = torch.cat([x, x])
                    if cond is not None:
                        if cn_res is None or i < max(1, int(live.cn_steps)):
                            self.stage = "controlnet"
                            cn_res = self.controlnet(
                                x.transpose(1, 2).reshape(-1, 4, h, w), t,
                                encoder_hidden_states=cn_embeds, controlnet_cond=cond,
                                conditioning_scale=float(live.cn_scale), return_dict=False)
                        self.stage = "unet+controlnet"
                        eps = self._call_unet(
                            x, t, embeds, W, dict(down_block_additional_residuals=cn_res[0],
                                                  mid_block_additional_residual=cn_res[1]))
                    else:
                        self.stage = "unet"
                        eps = self._call_unet(x, t, embeds, W, {})
                    if use_cfg:
                        e_u, e_c = eps.chunk(2)
                        eps = e_u + live.guidance * (e_c - e_u)
                    _check("unet output", eps, tuple(latents.shape))
                    if self.debug:
                        print("[RT-AnimateDiff]   step %d t=%s: eps std %.2f" % (i, float(t), float(eps.float().std())))
                    self.stage = "scheduler step"
                    latents = sch.step(eps, t, latents, **extra).prev_sample

            self.stage = "vae decode"
            if self.debug:
                lf = latents.float()
                print("[RT-AnimateDiff] output latents std %.2f mean %.2f min %.1f max %.1f "
                      "(natural SD latents: std ~0.8-1.2, |max| < ~5)"
                      % (float(lf.std()), float(lf.mean()), float(lf.min()), float(lf.max())))
            z = latents[0, :, W - n_new:].permute(1, 0, 2, 3)           # [n,4,h,w]
            img = self.vae.decode(z / self.vae.config.scaling_factor).sample
            img = ((img.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
            out = img.permute(0, 2, 3, 1).contiguous().cpu().numpy()
            self.stage = "idle"
            return out

    def vram_gb(self):
        try:
            return self.torch.cuda.memory_allocated() / 1024 ** 3
        except Exception:
            return 0.0
