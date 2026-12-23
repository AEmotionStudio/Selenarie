"""Splat stage: a cut-out object -> a Gaussian splat (Idol or TripoSplat on the project's ComfyUI, LHM++ for people,
UIKA for heads that can talk, ReconViaGen for objects in several photos, or SAM 3D Objects for real things).

The first two share one design and ComfyUI's own TripoSplat nodes. The picture is framed
here and not by ComfyUI's node, which always frames closely: Idol wants more room.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
import facelib  # noqa: E402
import headlib  # noqa: E402
import peoplelib  # noqa: E402
import reconlib  # noqa: E402
import samlib  # noqa: E402
from comfylib import Comfy, need_model, newest  # noqa: E402
from splatlib import Splat, decode_camera, read_ply, write_ply  # noqa: E402
from stagelib import Stage  # noqa: E402

SIZE = 1024
MARGINS = {"close": 1.2, "roomy": 1.7}  # width of the picture as a share of the object's, as in Idol's own code
# Roomy is the default for both. Framed closely, Idol cut the feet and head of a robot and a dog off in a fog (its authors
# advise close framing for such drawn pictures), and TripoSplat bent the robot's glass dome backwards with both seeds tried.
CLEAR_SHARE = 0.01  # a picture with less see-through area than this was not cut out
SPACE = 0.55  # the models work in a cube from -0.5 to 0.5; what reaches further was cut off
MODELS = {"idol": ("Idol", "idol_fp16.safetensors", "idol_decoder_fp16.safetensors"),
          "triposplat": ("TripoSplat", "triposplat_fp16.safetensors", "triposplat_vae_decoder_fp16.safetensors")}
HEAD_SPLATS = 262144  # more make the head denser, not sharper
NOT_CUT_OUT = "splat: the picture has no transparent background; switch the cut-out on"
ONE_PHOTO = "Only your first photo was used: this model takes one. For several photos choose reconviagen, or lhmpp for a person."
LABELS = {"unet": "Loading the splat model", "vision": "Loading the picture reader", "look": "Reading the picture", "sample": "Shaping the splat",
          "decode": "Making the splats", "save": "Saving the splat"}
HEAD_LABELS = {**LABELS, "look": "Reading the head", "sample": "Shaping the head", "decode": "Making the head's splats", "save": "Saving the head"}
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


def build_workflow(p: dict, names: dict[str, str], picture: str = "seen") -> dict:
    def node(kind: str, **inputs) -> dict:
        return {"class_type": kind, "inputs": inputs}

    return {
        "unet": node("UNETLoader", unet_name=names["unet"], weight_dtype="default"),
        "vision": node("CLIPVisionLoader", clip_name=names["vision"]),
        "picture_vae": node("VAELoader", vae_name=names["vae"]),
        "splat_vae": node("VAELoader", vae_name=names["decoder"]),
        "image": node("LoadImage", image=f"{picture}.png"),
        "look": node("TripoSplatConditioning", clip_vision=["vision", 0], vae=["picture_vae", 0], image=["image", 0]),
        # The authors count guidance from 0, ComfyUI from 1.
        "sample": node("KSampler", model=["unet", 0], positive=["look", 0], negative=["look", 1], latent_image=["look", 2], seed=int(p["seed"]),
                       steps=int(p["steps"]), cfg=float(p["guidance"]) + 1.0, sampler_name="euler", scheduler="simple", denoise=1.0),
        "camera": node("SaveSplatCamera", samples=["sample", 0], filename=f"{picture}.json"),
        "decode": node("VAEDecodeTripoSplat", samples=["sample", 0], vae=["splat_vae", 0], num_gaussians=int(p["gaussians"]), seed=int(p["seed"])),
        "file": node("SplatToFile3D", splat=["decode", 0], format="ply"),
        "save": node("SaveGLB", mesh=["file", 0], filename_prefix=picture),
    }


def make(stage: Stage, comfy: Comfy, p: dict, names: dict[str, str], picture: str, out: Path, labels: dict[str, str], part: tuple[float, float]) -> dict[str, float]:
    """One picture -> one splat at ``out``. Returns where the model says the picture was taken from."""
    shutil.copyfile(stage.out_dir / f"{picture}.png", comfy.dirs["input"] / f"{picture}.png")
    workflow = build_workflow(p, names, picture)
    (stage.out_dir / ("workflow.json" if picture == "seen" else f"workflow-{picture}.json")).write_text(json.dumps(workflow, indent=2))
    comfy.run(workflow, labels, WEIGHTS, int(p["timeout_minutes"]), expected_seconds=60.0, part=part)
    made, camera = newest(comfy.dirs["output"], picture, ".ply"), comfy.dirs["output"] / f"{picture}.json"
    if made is None or not camera.is_file():
        raise SystemExit("splat: ComfyUI finished but wrote no splat")
    made.replace(out)
    return decode_camera(json.loads(camera.read_text())["camera"])


def look_for_head(stage: Stage, cutout) -> tuple[tuple, tuple] | None:
    """The face and the head around it, when the head is worth making on its own."""
    try:
        face = headlib.find_face(cutout)
    except ImportError:
        stage.log("The face finder is not installed; run scripts/setup-comfy.sh again")
        return None
    subject = headlib.subject_box(cutout)
    box = headlib.head_box(face, subject) if face else None
    reason = headlib.why_not(face, box, subject)
    stage.log(f"Head: not made separately, {reason}" if reason else f"Head: made separately from {box}")
    return None if reason else (face, box)


def put_on(stage: Stage, body: Splat, camera: dict, head_file: Path, head_camera: dict, cutout, face, box) -> tuple[Splat | None, dict[str, float]]:
    """The body with the new head. A head that does not fit, or cannot be fitted, must not cost the body."""
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        whole, fit = headlib.sharpened(body, camera, read_ply(head_file), head_camera, cutout, face, box)
    except (ArithmeticError, IndexError, RuntimeError, ValueError) as error:
        stage.log(f"Head: could not be fitted: {error}")
        return None, {}
    stage.log(f"Head: {'put on' if whole else 'does not fit'}, {fit}")
    return whole, fit


def views_of(stage: Stage) -> list[Path]:
    """The cut-outs of the further photos, or of the sides drawn from the only one."""
    results = filter(None, (stage.optional_result(name) for name in ("cutout", "turnaround")))
    return [stage.job_path(view) for result in results for view in result["metrics"].get("views") or []]


def all_shown(stage: Stage, cutout, shown, most: int, plain=None) -> tuple[list, list]:
    """The cut-outs of the one subject, and each framed for the model; these are also saved side by side, made ``plain`` if they need it."""
    from PIL import Image

    given = [cutout]
    for path in views_of(stage)[:most - 1]:
        with Image.open(path) as opened:
            given.append(opened.convert("RGBA"))
    pairs = [(cut, picture) for cut in given if (picture := shown(cut))]
    if not pairs:
        raise SystemExit("splat: the cut-out is empty; there is nothing to make a splat of")
    given, pictures = map(list, zip(*pairs))
    peoplelib.side_by_side([plain(p) for p in pictures] if plain else pictures).save(stage.out_dir / "seen.png")
    return given, pictures


def one_object(stage: Stage, cutout) -> None:
    """ReconViaGen: every photo shows another side of the same object."""
    p = stage.params
    cutouts, pictures = all_shown(stage, cutout, reconlib.shown, reconlib.MOST)
    stage.require_free_gpu("load", needed_mib=reconlib.NEEDS)
    out = stage.out_dir / "raw.ply"
    facts = reconlib.make(stage, pictures, cutouts, int(p["seed"]), out, int(p["timeout_minutes"]))
    warning = "Only one photo was given. This model is made for several; Idol does better with one." if len(pictures) == 1 else None
    stage.finish({"splat": stage.relative(out), "seen": stage.relative(stage.out_dir / "seen.png")},
                 {"model": "reconviagen", **facts, "camera": {k: round(v, 4) for k, v in facts["camera"].items()}, "photos": len(pictures), "warning": warning})


def real_thing(stage: Stage, cutout) -> None:
    """SAM 3D Objects: it looks at the whole photo, not only at what was cut out."""
    p = stage.params
    cut = stage.optional_result("cutout")
    picture = samlib.shown(cutout, own_transparency=not cut or bool(cut["metrics"].get("own_transparency", True)))
    if picture is None:
        raise SystemExit("splat: the cut-out is empty; there is nothing to make a splat of")
    samlib.faded(picture).save(stage.out_dir / "seen.png")
    stage.require_free_gpu("load", needed_mib=samlib.NEEDS)
    out = stage.out_dir / "raw.ply"
    facts = samlib.make(stage, picture, cutout, int(p["seed"]), p["photo_colours"], out, int(p["timeout_minutes"]))
    stage.finish({"splat": stage.relative(out), "seen": stage.relative(stage.out_dir / "seen.png")},
                 {"model": "sam3d", **facts, "camera": {k: round(v, 4) for k, v in facts["camera"].items()}, "warning": ONE_PHOTO if views_of(stage) else None})


def person(stage: Stage, cutout) -> None:
    """LHM++: every photo is one more look at the same person."""
    p = stage.params
    _, pictures = all_shown(stage, cutout, peoplelib.shown, peoplelib.MOST)
    stage.require_free_gpu("load", needed_mib=peoplelib.NEEDS)
    out = stage.out_dir / "raw.ply"
    facts = peoplelib.make(stage, pictures, p["stance"], out, int(p["timeout_minutes"]))
    stage.finish({"splat": stage.relative(out), "seen": stage.relative(stage.out_dir / "seen.png"), "skeleton": stage.relative(out.with_name("skeleton.npz"))},
                 {"model": "lhmpp", "splats": len(read_ply(out)), "camera": {"yaw": 0.0, "pitch": 0.0}, "photos": len(pictures), **facts, "warning": None})


def head(stage: Stage, cutout) -> None:
    """UIKA: every photo is one more look at the same head."""
    if facelib.shown(cutout) is None:
        raise SystemExit(facelib.NO_FACE)
    given = 1 + len(views_of(stage)[:facelib.MOST - 1])
    _, pictures = all_shown(stage, cutout, facelib.shown, facelib.MOST, facelib.on_white)
    stage.require_free_gpu("load", needed_mib=facelib.needs(len(pictures)))
    out, missed = stage.out_dir / "raw.ply", given - len(pictures)
    made, facts = facelib.make(stage, pictures, out, int(stage.params["timeout_minutes"]))
    write_ply(out, made)
    warning = missed and (f"No face was found in {missed} of the {given} photos, so {'it was' if missed == 1 else 'they were'} not used. "
                          "Photos from the front to half from the side work.")
    stage.finish({"splat": stage.relative(out), "seen": stage.relative(stage.out_dir / "seen.png"), "face": stage.relative(out.with_name("face.npz"))},
                 {"model": "uika", "splats": len(made), "camera": {"yaw": 0.0, "pitch": 0.0}, "photos": len(pictures), **facts, "warning": warning or None})


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    from PIL import Image

    choice = stage.model_choice("model")
    with Image.open(find_cutout(stage)) as opened:
        if opened.mode not in ("RGBA", "LA") and "transparency" not in opened.info:
            raise SystemExit(NOT_CUT_OUT)
        cutout = opened.convert("RGBA")
    if sum(cutout.getchannel("A").histogram()[:128]) < CLEAR_SHARE * cutout.width * cutout.height:
        raise SystemExit(NOT_CUT_OUT)
    if choice == "lhmpp":
        return person(stage, cutout)
    if choice == "uika":
        return head(stage, cutout)
    if choice == "reconviagen":
        return one_object(stage, cutout)
    if choice == "sam3d":
        return real_thing(stage, cutout)
    title, unet, decoder = MODELS[choice]
    framing = p["framing"]
    seen = framed(cutout, MARGINS[framing])
    seen.save(stage.out_dir / "seen.png")
    names = {
        "unet": need_model("splat", "diffusion_models", unet, title),
        "decoder": need_model("splat", "vae", decoder, title),
        "vae": need_model("splat", "vae", "flux2-vae.safetensors", title),
        "vision": need_model("splat", "clip_vision", "dino_v3_vit_h.safetensors", title),
    }
    found = look_for_head(stage, cutout) if p["sharper_face"] else None
    if found:
        framed(cutout.crop(found[1]), MARGINS["roomy"]).save(stage.out_dir / "head.png")
    stage.require_free_gpu("start", needed_mib=7000)

    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    stage.progress("start", 0.0, "Starting ComfyUI")
    comfy = Comfy(stage, work, stage.out_dir / "comfy.log")
    try:
        comfy.wait_ready()
        out, head_file = stage.out_dir / "raw.ply", work / "head.ply"
        camera = make(stage, comfy, p, names, "seen", out, LABELS, (0.0, 0.5 if found else 1.0))
        if found:
            alone = {**p, "gaussians": min(int(p["gaussians"]), HEAD_SPLATS)}
            head_camera = make(stage, comfy, alone, names, "head", head_file, HEAD_LABELS, (0.5, 0.95))
    finally:
        comfy.stop()
    splat = read_ply(out)
    warning, fit = None, None
    ignored = len(views_of(stage))
    if found:
        stage.progress("join", 0.95, "Putting the head on")
        whole, fit = put_on(stage, splat, camera, head_file, head_camera, cutout, *found)
        if whole:
            splat = whole
            write_ply(out, splat)
        else:
            warning = "The separately made head did not fit the body, so the face is as the model first made it. Another seed may work."
    shutil.rmtree(work, ignore_errors=True)
    if float(abs(splat.points()).max()) > SPACE:
        warning = (warning + " " if warning else "") + "The splat did not fit the space the model works in, so its ends may be cut off or foggy. " + (
            "Set Room around the object to roomy, or try another seed." if framing == "close" else "Try another seed.")
        stage.log(warning)
    if ignored:
        warning = (warning + " " if warning else "") + ONE_PHOTO
    stage.finish({"splat": stage.relative(out), "seen": stage.relative(stage.out_dir / "seen.png")},
                 {"model": choice, "splats": len(splat), "camera": {k: round(v, 4) for k, v in camera.items()}, "framing": framing, "head": fit, "warning": warning})


if __name__ == "__main__":
    main()
