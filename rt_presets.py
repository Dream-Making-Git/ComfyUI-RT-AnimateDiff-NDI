"""Speed presets. A preset fixes the model-side recipe (motion adapter, sampler, speed LoRA, step
count, guidance). Prompt, strength, ControlNet and the optional style LoRA stay under your control.

``evidence`` says how far each recipe is backed by its authors' documentation for AnimateDiff:
  documented    - the model authors publish an AnimateDiff/diffusers recipe for it
  experimental  - assembled from the parts' own docs; not documented for AnimateDiff, may look soft/noisy
"""

PRESET_NAMES = [
    "custom",
    "lightning_2step",
    "lightning_1step",
    "lcm_lora",
    "animatelcm",
    "hyper_sd_1step",
    "hyper_sd_2step",
]

PRESETS = {
    "lightning_2step": dict(
        adapter="animatediff_lightning_2step_diffusers.safetensors", sampler="euler_trailing",
        lora="", lora_weight=1.0, steps=2, guidance=1.0, evidence="documented",
        note="AnimateDiff-Lightning 2-step. Authors: 2-step quality is great; 3 steps on it is even better."),
    "lightning_1step": dict(
        adapter="animatediff_lightning_1step_diffusers.safetensors", sampler="euler_trailing",
        lora="", lora_weight=1.0, steps=1, guidance=1.0, evidence="documented",
        note="AnimateDiff-Lightning 1-step. Authors: 'only provided for research purposes'. It starts "
             "from t=999, so the camera image barely influences it - use ControlNet for structure."),
    "lcm_lora": dict(
        adapter="guoyww/animatediff-motion-adapter-v1-5-2", sampler="lcm",
        lora="latent-consistency/lcm-lora-sdv1-5::pytorch_lora_weights.safetensors", lora_weight=1.0,
        steps=2, guidance=1.0, evidence="experimental",
        note="Plain AnimateDiff v1.5-2 adapter + LCM-LoRA (SD1.5) + LCM scheduler."),
    "animatelcm": dict(
        adapter="wangfuyun/AnimateLCM", sampler="lcm",
        lora="wangfuyun/AnimateLCM::AnimateLCM_sd15_t2v_lora.safetensors", lora_weight=0.8,
        steps=2, guidance=1.0, evidence="experimental",
        note="AnimateLCM adapter + its LoRA (weight 0.8) + LCM scheduler. Its model card shows 4-6 steps "
             "(guidance 2.0); 1-2 steps is outside what the authors document."),
    "hyper_sd_1step": dict(
        adapter="guoyww/animatediff-motion-adapter-v1-5-2", sampler="tcd",
        lora="ByteDance/Hyper-SD::Hyper-SD15-1step-lora.safetensors", lora_weight=1.0,
        steps=1, guidance=1.0, eta=1.0, evidence="experimental",
        note="Hyper-SD SD1.5 1-step LoRA + TCD scheduler (eta 1.0) on the plain AnimateDiff adapter. "
             "Hyper-SD documents this for still images, not AnimateDiff."),
    "hyper_sd_2step": dict(
        adapter="guoyww/animatediff-motion-adapter-v1-5-2", sampler="ddim_trailing",
        lora="ByteDance/Hyper-SD::Hyper-SD15-2steps-lora.safetensors", lora_weight=1.0,
        steps=2, guidance=1.0, evidence="experimental",
        note="Hyper-SD SD1.5 2-step LoRA + DDIM trailing on the plain AnimateDiff adapter. "
             "Hyper-SD documents this for still images, not AnimateDiff."),
}


def tooltip():
    lines = ["Model-side speed recipe (overrides motion_adapter, sampler, lora_1, steps, guidance). 'custom' = use the widgets."]
    for name in PRESET_NAMES[1:]:
        p = PRESETS[name]
        lines.append("%s [%s]: %s" % (name, p["evidence"], p["note"]))
    return "\n".join(lines)
