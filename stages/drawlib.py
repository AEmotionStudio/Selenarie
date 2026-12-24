"""ComfyUI graphs for the openly licensed picture models. Shared by the stages that draw.

FLUX.2 klein 4B is not here: Selenarie runs it itself (kleinlib.py).
MOSS-Image (Apache-2.0) draws from words only: its edit add-on was tried for
turnarounds and normal maps and did not keep to the picture.

The graphs follow ComfyUI's own templates and save one PNG named after ``prefix``.
"""

from __future__ import annotations

from modelfiles import find_model, need_model

MOSS = {"unet": ("diffusion_models", "moss_image_sft_int8_convrot.safetensors"),
        "clip": ("text_encoders", "qwen3.5_9b_int8_convrot.safetensors"),
        "vae": ("vae", "flux2-vae.safetensors")}
QWEN_SOURCE = "Comfy-Org/Qwen-Image-2.1"
QWEN = {"clip": ("text_encoders", "qwen3vl_8b_int8_convrot.safetensors"), "vae": ("vae", "qwen_image_2.1_vae_bf16.safetensors")}
QWEN_TURBO, QWEN_BASE = "qwen_image_2.1_turbo_int8_convrot.safetensors", "qwen_image_2.1_int8_convrot.safetensors"
QWEN_LORA = "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"
QWEN_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"  # the eight-step Turbo schedule
MOSS_NEGATIVE = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"
PNG = {"format": "png", "format.bit_depth": "8-bit", "format.input_color_space": "sRGB", "format.channels": "auto"}


def find(stage_name: str, files: dict[str, tuple[str, str]], source: str) -> dict[str, str]:
    return {key: need_model(stage_name, folder, name, source) for key, (folder, name) in files.items()}


def moss_models(stage_name: str) -> dict[str, str]:
    return find(stage_name, MOSS, "MOSS-Image")


def _builder():
    graph: dict[str, dict] = {}

    def node(node_id: str, class_type: str, **inputs) -> list:
        graph[node_id] = {"class_type": class_type, "inputs": inputs}
        return [node_id, 0]

    return graph, node


def qwen_models(stage_name: str) -> dict[str, str]:
    """Qwen-Image 2.1 Turbo, or the base model wearing the Turbo LoRA."""
    models = {key: need_model(stage_name, folder, name, QWEN_SOURCE) for key, (folder, name) in QWEN.items()}
    turbo = find_model("diffusion_models", QWEN_TURBO)
    if turbo:
        return {**models, "unet": turbo}
    return {**models, "unet": need_model(stage_name, "diffusion_models", QWEN_BASE, QWEN_SOURCE),
            "lora": need_model(stage_name, "loras", QWEN_LORA, QWEN_SOURCE)}


def qwen_workflow(models: dict[str, str], prompt: str, seed: int, size: int, prefix: str, images: list[str]) -> dict:
    """``images`` (files in ComfyUI's input folder) redrawn as ``prompt`` asks, in the shape of the first."""
    graph, node = _builder()
    model = node("unet", "UNETLoader", unet_name=models["unet"], weight_dtype="default")
    if models.get("lora"):
        model = node("lora", "LoraLoaderModelOnly", model=model, lora_name=models["lora"], strength_model=1.0)
    model = node("cache", "QwenImage21Cache", model=model, device="auto", dtype="default")
    clip = node("clip", "CLIPLoader", clip_name=models["clip"], type="qwen_image", device="default")
    vae = node("vae", "VAELoader", vae_name=models["vae"])
    node("encode", "TextEncodeQwenImage21", clip=clip, prompt=prompt, negative_prompt="", vae=vae, resolution=size,
         **{f"images.image_{i}": node(f"image_{i}", "LoadImage", image=name) for i, name in enumerate(images, 1)})
    sampled = node("sample", "SamplerCustomAdvanced", noise=node("noise", "RandomNoise", noise_seed=seed),
                   guider=node("guider", "CFGGuider", model=model, positive=["encode", 0], negative=["encode", 1], cfg=1.0),
                   sampler=node("sampler", "KSamplerSelect", sampler_name="euler"),
                   sigmas=node("sigmas", "ManualSigmas", sigmas=QWEN_SIGMAS), latent_image=["encode", 2])
    node("save", "SaveImageAdvanced", images=node("decode", "VAEDecode", samples=sampled, vae=vae), filename_prefix=prefix, **PNG)
    return graph


def moss_workflow(models: dict[str, str], prompt: str, seed: int, size: int, prefix: str) -> dict:
    """A square picture from words."""
    graph, node = _builder()
    size = size // 16 * 16
    model = node("unet", "UNETLoader", unet_name=models["unet"], weight_dtype="default")
    model = node("guide", "SkipLayerGuidanceDiTSimple", model=model, double_layers="", single_layers="22",
                 start_percent=0.0, end_percent=0.5)
    clip = node("clip", "CLIPLoader", clip_name=models["clip"], type="moss_image", device="default")
    vae = node("vae", "VAELoader", vae_name=models["vae"])
    sampled = node("sample", "KSampler", model=model, seed=seed, steps=25, cfg=2.5, sampler_name="er_sde", scheduler="simple",
                   positive=node("encode", "CLIPTextEncode", clip=clip, text=prompt),
                   negative=node("avoid", "CLIPTextEncode", clip=clip, text=MOSS_NEGATIVE),
                   latent_image=node("empty", "EmptyFlux2LatentImage", width=size, height=size, batch_size=1), denoise=1.0)
    node("save", "SaveImageAdvanced", images=node("decode", "VAEDecode", samples=sampled, vae=vae), filename_prefix=prefix, **PNG)
    return graph
