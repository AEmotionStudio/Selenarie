"""Splat stage: a cut-out object -> a Gaussian splat (Idol or TripoSplat on the project's ComfyUI).

Both models share one design and ComfyUI's own TripoSplat nodes. The picture is framed
here and not by ComfyUI's node, which always frames closely: Idol wants more room.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
from comfylib import Comfy, need_model, newest  # noqa: E402
from splatlib import decode_camera, read_ply  # noqa: E402
from stagelib import Stage  # noqa: E402

SIZE = 1024
MARGINS = {"close": 1.2, "roomy": 1.7}  # width of the picture as a share of the object's, as in Idol's own code
# Roomy is the default for both. Framed closely, Idol cut the feet and head of a robot and a dog off in a fog (its authors
# advise close framing for such drawn pictures), and TripoSplat bent the robot's glass dome backwards with both seeds tried.
CLEAR_SHARE = 0.01  # a picture with less see-through area than this was not cut out
SPACE = 0.55  # the models work in a cube from -0.5 to 0.5; what reaches further was cut off
MODELS = {"idol": ("Idol", "idol_fp16.safetensors", "idol_decoder_fp16.safetensors"),
          "triposplat": ("TripoSplat", "triposplat_fp16.safetensors", "triposplat_vae_decoder_fp16.safetensors")}
NOT_CUT_OUT = "splat: the picture has no transparent background; switch the cut-out on"
LABELS = {"unet": "Loading the splat model", "vision": "Loading the picture reader", "look": "Reading the picture", "sample": "Shaping the splat",
          "decode": "Making the splats", "save": "Saving the splat"}
WEIGHTS = {"UNETLoader": 4.0, "CLIPVisionLoader": 3.0, "TripoSplatConditioning": 6.0, "VAEDecodeTripoSplat": 8.0}


def framed(cutout, margin: float):
    """The object on black in the middle of a square picture, ``margin`` times as wide as the object."""
    import numpy as np
    from PIL import Image, ImageFilter

    scale = SIZE / min(cutout.size)
    picture = cutout.resize([max(1, round(v * scale)) for v in cutout.size], Image.Resampling.LANCZOS)
    picture.putalpha(picture.getchannel("A").filter(ImageFilter.MinFilter(3)))  # drops the rim of background colour
    ys, xs = np.nonzero(np.asarray(picture.getchannel("A")))
    if not len(xs):
        raise SystemExit("splat: the cut-out is empty; there is nothing to make a splat of")
    left, right, top, bottom = xs.min(), xs.max(), ys.min(), ys.max()
    x, y, half = (left + right) / 2, (top + bottom) / 2, max(right - left, bottom - top, 1) / 2 * margin
    picture = picture.crop((int(x - half), int(y - half), int(x + half), int(y + half))).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (SIZE, SIZE))
    out.paste(picture, mask=picture.getchannel("A"))
    return out


def find_cutout(stage: Stage) -> Path:
    result = stage.job_dir / "cutout" / "result.json"
    made = json.loads(result.read_text())["outputs"].get("cutout") if result.is_file() else None
    given = made or stage.params["image"]
    if not given:
        raise SystemExit("splat: there is no picture; switch the cut-out on")
    path = stage.job_path(given)
    if not path.is_file():
        raise SystemExit(f"splat: picture not found: {path}")
    return path


def build_workflow(p: dict, names: dict[str, str]) -> dict:
    def node(kind: str, **inputs) -> dict:
        return {"class_type": kind, "inputs": inputs}

    return {
        "unet": node("UNETLoader", unet_name=names["unet"], weight_dtype="default"),
        "vision": node("CLIPVisionLoader", clip_name=names["vision"]),
        "picture_vae": node("VAELoader", vae_name=names["vae"]),
        "splat_vae": node("VAELoader", vae_name=names["decoder"]),
        "image": node("LoadImage", image="seen.png"),
        "look": node("TripoSplatConditioning", clip_vision=["vision", 0], vae=["picture_vae", 0], image=["image", 0]),
        # The authors count guidance from 0, ComfyUI from 1.
        "sample": node("KSampler", model=["unet", 0], positive=["look", 0], negative=["look", 1], latent_image=["look", 2], seed=int(p["seed"]),
                       steps=int(p["steps"]), cfg=float(p["guidance"]) + 1.0, sampler_name="euler", scheduler="simple", denoise=1.0),
        "camera": node("SaveSplatCamera", samples=["sample", 0], filename="camera.json"),
        "decode": node("VAEDecodeTripoSplat", samples=["sample", 0], vae=["splat_vae", 0], num_gaussians=int(p["gaussians"]), seed=int(p["seed"])),
        "file": node("SplatToFile3D", splat=["decode", 0], format="ply"),
        "save": node("SaveGLB", mesh=["file", 0], filename_prefix="splat"),
    }


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    from PIL import Image

    choice = stage.model_choice("model")
    title, unet, decoder = MODELS[choice]
    with Image.open(find_cutout(stage)) as opened:
        if opened.mode not in ("RGBA", "LA") and "transparency" not in opened.info:
            raise SystemExit(NOT_CUT_OUT)
        cutout = opened.convert("RGBA")
    if sum(cutout.getchannel("A").histogram()[:128]) < CLEAR_SHARE * cutout.width * cutout.height:
        raise SystemExit(NOT_CUT_OUT)
    framing = p["framing"]
    seen = framed(cutout, MARGINS[framing])
    seen.save(stage.out_dir / "seen.png")
    names = {
        "unet": need_model("splat", "diffusion_models", unet, title),
        "decoder": need_model("splat", "vae", decoder, title),
        "vae": need_model("splat", "vae", "flux2-vae.safetensors", title),
        "vision": need_model("splat", "clip_vision", "dino_v3_vit_h.safetensors", title),
    }
    workflow = build_workflow(p, names)
    stage.require_free_gpu("start", needed_mib=7000)

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    stage.progress("start", 0.0, "Starting ComfyUI")
    comfy = Comfy(stage, work, stage.out_dir / "comfy.log")
    try:
        comfy.wait_ready()
        shutil.copyfile(stage.out_dir / "seen.png", comfy.dirs["input"] / "seen.png")
        (stage.out_dir / "workflow.json").write_text(json.dumps(workflow, indent=2))
        comfy.run(workflow, LABELS, WEIGHTS, int(p["timeout_minutes"]), expected_seconds=60.0)
        stage.progress("collect", 0.96, "Collecting the splat")
        made = newest(comfy.dirs["output"], "splat", ".ply")
        camera_file = comfy.dirs["output"] / "camera.json"
        if made is None or not camera_file.is_file():
            raise SystemExit("splat: ComfyUI finished but wrote no splat")
        camera = decode_camera(json.loads(camera_file.read_text())["camera"])
        out = stage.out_dir / "raw.ply"
        made.replace(out)
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    splat = read_ply(out)
    warning = None
    if float(abs(splat.points()).max()) > SPACE:
        warning = "The splat did not fit the space the model works in, so its ends may be cut off or foggy. " + (
            "Set Room around the object to roomy, or try another seed." if framing == "close" else "Try another seed.")
        stage.log(warning)
    stage.finish({"splat": stage.relative(out), "seen": stage.relative(stage.out_dir / "seen.png")},
                 {"model": choice, "splats": len(splat), "camera": {k: round(v, 4) for k, v in camera.items()}, "framing": framing, "warning": warning})


if __name__ == "__main__":
    main()
