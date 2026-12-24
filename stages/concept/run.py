"""Concept stage: a description -> a picture (FLUX.2 klein 4B or MOSS-Image, or Qwen-Image 2.1 on the project's ComfyUI).

The splat models take only a picture. A job started from words gets its picture here,
and every later stage treats it like a photo.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(STAGE_DIR.parent))
import kleinlib  # noqa: E402
import mosslib  # noqa: E402
from comfylib import Comfy, newest  # noqa: E402
from modelfiles import find_model, need_model  # noqa: E402
from stagelib import Stage  # noqa: E402

TURBO_UNET = "qwen_image_2.1_turbo_int8_convrot.safetensors"
BASE_UNET = "qwen_image_2.1_int8_convrot.safetensors"
TURBO_LORA = "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"
TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
VAE = "qwen_image_2.1_vae_bf16.safetensors"
SOURCE = "Comfy-Org/Qwen-Image-2.1"
# The eight-step Turbo schedule.
TURBO_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"
# What the splat models do best with.
FRAMING = ("Shown as one whole object, centred and fully in frame, seen from the front, on a plain white "
           "background, in soft even light with no cast shadows. No text, no other objects.")
POSE = ("The character stands upright in a neutral pose, legs straight and slightly apart, feet flat on the "
        "ground, both arms held out to the sides, well away from the body. Anything it carries is in its hand, clear of the body.")
# Those that need no ComfyUI, and how much of the time passes before they draw.
NATIVE = {"flux-klein-4b": (kleinlib, "Klein", 0.7), "moss-image": (mosslib, "Moss", 0.2)}
LABELS = {
    "unet": "Loading the drawing model",
    "clip": "Loading the text encoder",
    "encode": "Reading the description",
    "sample": "Drawing the picture",
    "decode": "Decoding the picture",
    "save": "Saving the picture",
}
WEIGHTS = {"UNETLoader": 4.0, "CLIPLoader": 4.0, "TextEncodeQwenImage21": 3.0, "CLIPTextEncode": 2.0, "VAEDecode": 1.0}


def full_prompt(p: dict) -> str:
    text = " ".join(str(p.get("prompt") or "").split())
    if not text:
        raise SystemExit("concept: the description is empty")
    added = [POSE] * (p["pose"] == "neutral") + [FRAMING] * bool(p["framing"])
    return f"{text.rstrip('.')}. {' '.join(added)}" if added else text


def build_workflow(p: dict, prompt: str, models: dict[str, str]) -> dict:
    g: dict[str, dict] = {}

    def node(node_id: str, class_type: str, **inputs) -> list:
        g[node_id] = {"class_type": class_type, "inputs": inputs}
        return [node_id, 0]

    model = node("unet", "UNETLoader", unet_name=models["unet"], weight_dtype="default")
    if models.get("lora"):
        # The base model wearing the Turbo LoRA stands in for the Turbo checkpoint.
        model = node("lora", "LoraLoaderModelOnly", model=model, lora_name=models["lora"], strength_model=1.0)
    model = node("cache", "QwenImage21Cache", model=model, device="auto", dtype="default")
    clip = node("clip", "CLIPLoader", clip_name=models["clip"], type="qwen_image", device="default")
    vae = node("vae", "VAELoader", vae_name=models["vae"])
    # No reference image: the latent comes back empty, resolution x resolution.
    node("encode", "TextEncodeQwenImage21", clip=clip, prompt=prompt, negative_prompt="", vae=vae,
         resolution=int(p["resolution"]))
    guider = node("guider", "CFGGuider", model=model, positive=["encode", 0], negative=["encode", 1], cfg=1.0)
    sigmas = node("sigmas", "ManualSigmas", sigmas=TURBO_SIGMAS)
    sampler = node("sampler", "KSamplerSelect", sampler_name="euler")
    noise = node("noise", "RandomNoise", noise_seed=int(p["seed"]))
    sampled = node("sample", "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas,
                   latent_image=["encode", 2])
    decoded = node("decode", "VAEDecode", samples=sampled, vae=vae)
    node("save", "SaveImageAdvanced", images=decoded, filename_prefix="concept",
         **{"format": "png", "format.bit_depth": "8-bit", "format.input_color_space": "sRGB", "format.channels": "auto"})
    return g


def without_comfyui(stage: Stage, choice: str, prompt: str, out_path: Path) -> dict[str, str]:
    """Draws the picture with a model that Selenarie runs itself. Returns the names of the model's files."""
    p = stage.params
    lib, painter, before = NATIVE[choice]
    files = lib.files("concept")
    stage.require_free_gpu("start", lib.needs(int(p["resolution"])))
    end = time.monotonic() + 60 * int(p["timeout_minutes"])

    def report(word: str, share: float) -> None:
        if time.monotonic() > end:
            raise SystemExit(f"concept: gave up after {p['timeout_minutes']} minutes")
        stage.progress("work", round(share, 3), word)

    draw = getattr(lib, painter)("concept", [prompt], files, lambda word, share: report(word, before * share))
    draw(prompt, int(p["seed"]), int(p["resolution"]), last=True, report=lambda word, share: report(
        f"Drawing the picture{word and ': ' + word}", before + (1 - before) * share)).save(out_path)
    return {key: path.name for key, path in files.items()}


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.log("not enabled; the job has a photo")
        stage.finish({}, {"skipped": True})
        return

    from PIL import Image

    prompt = full_prompt(p)
    choice = stage.model_choice("model")
    out_path = stage.out_dir / "image.png"
    if choice in NATIVE:
        stage.log(f"prompt: {prompt}")
        models = without_comfyui(stage, choice, prompt, out_path)
        stage.finish({"image": stage.relative(out_path)}, {"prompt": prompt, "seed": int(p["seed"]), "model": choice, "models": models})
        return
    models = {"clip": need_model("concept", "text_encoders", TEXT_ENCODER, SOURCE),
              "vae": need_model("concept", "vae", VAE, SOURCE)}
    turbo = find_model("diffusion_models", TURBO_UNET)
    if turbo:
        models["unet"] = turbo
    else:
        models["unet"] = need_model("concept", "diffusion_models", BASE_UNET, SOURCE)
        models["lora"] = need_model("concept", "loras", TURBO_LORA, SOURCE)
    workflow = build_workflow(p, prompt, models)
    stage.log(f"models: {models}")
    stage.log(f"prompt: {prompt}")
    stage.require_free_gpu("start")

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    stage.progress("start", 0.0, "Starting ComfyUI")
    comfy = Comfy(stage, work, stage.out_dir / "comfy.log")
    try:
        comfy.wait_ready()
        (stage.out_dir / "workflow.json").write_text(json.dumps(workflow, indent=2))
        stage.progress("queue", 0.03, "Submitting workflow")
        comfy.run(workflow, LABELS, WEIGHTS, int(p["timeout_minutes"]), expected_seconds=60.0)

        stage.progress("collect", 0.96, "Collecting the picture")
        source = newest(comfy.dirs["output"], "concept", ".png")
        if source is None:
            raise SystemExit("concept: ComfyUI finished but wrote no picture")
        # Qwen-Image's decoder adds an alpha channel of noise around solid; later stages would
        # take it for a background that is already transparent.
        with Image.open(source) as opened:
            opened.convert("RGB").save(out_path)
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    stage.finish({"image": stage.relative(out_path)}, {"prompt": prompt, "seed": int(p["seed"]), "model": choice, "models": models})


if __name__ == "__main__":
    main()
