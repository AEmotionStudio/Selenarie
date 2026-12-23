"""Cut-out stage: photo -> object on a transparent background (BEN3 or BiRefNet).

Doing this first lets the user see the cut-out before a splat is made of it, and lets a
photo that already has a transparent background be used as it is.

Runs in ComfyUI's environment (`.venv` is a link to it). The models are in stages/cutlib.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

sys.path.insert(0, str(STAGE_DIR.parent))
from cutlib import FAINT, Cutter, cut_off, own_transparency  # noqa: E402
from stagelib import Stage  # noqa: E402
from videolib import frames, is_video  # noqa: E402


def find_image(stage: Stage) -> Path:
    if stage.params.get("image"):
        path = stage.job_path(stage.params["image"])
        if not path.is_file():
            raise SystemExit(f"cutout: image not found: {path}")
        if is_video(path):
            stage.progress("photo", 0.02, "Taking the photo from the video")
            return frames(path, stage.out_dir / "photo", "cutout", float(stage.params["start"]))[0].replace(stage.out_dir / "photo.png")
        return path
    found = sorted(p for p in (stage.job_dir / "input").glob("image.*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise SystemExit(f"cutout: no photo in {stage.job_dir / 'input'}")
    return found[0]


def main() -> None:
    stage = Stage(STAGE_DIR)
    if not stage.params["enabled"]:
        stage.log("not enabled; the photo has to have a transparent background")
        stage.finish({}, {"skipped": True})
        return
    import numpy as np
    from PIL import Image, ImageOps

    source = find_image(stage)
    with Image.open(source) as opened:
        photo = ImageOps.exif_transpose(opened)
        has_alpha = photo.mode in ("RGBA", "LA") or "transparency" in photo.info
        photo = photo.convert("RGBA")
    model = None
    own = has_alpha and own_transparency(photo)
    if own:
        stage.progress("cutout", 0.5, "The photo already has a transparent background; using it")
        cutout = photo
    else:
        model = stage.model_choice("model")
        stage.require_free_gpu("cutout", needed_mib=Cutter.NEEDS[model])
        stage.progress("cutout", 0.1, "Loading the background remover")
        cutter = Cutter(model, "cutout")
        stage.progress("cutout", 0.6, "Cutting the object out")
        cutout = cutter(photo.convert("RGB"))

    rgba = np.array(cutout)
    rgba[rgba[:, :, 3] <= FAINT, 3] = 0
    cutout = Image.fromarray(rgba)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    coverage = float((alpha > 0.5).mean())
    warning = None
    if coverage < 0.01:
        warning = "Almost nothing was kept. The object may be too small in the photo or blend into the background."
    elif coverage > 0.9:
        warning = "Almost the whole photo was kept. The background may not have been removed."
    elif sides := cut_off(alpha):
        warning = (f"The object touches the {' and '.join(sides)} edge of the picture, so a part of it may be missing, such as the feet. "
                   "The splat ends where the picture ends; a picture that shows it whole works better.")
    if warning:
        stage.log(warning)
    out = stage.out_dir / "cutout.png"
    cutout.save(out)
    # The drive stage begins at the same moment of the same video.
    given = stage.params["image"] or ""
    taken = {"video": given, "start": float(stage.params["start"])} if is_video(Path(given)) else None
    stage.finish({"cutout": stage.relative(out), **({"photo": stage.relative(source)} if taken else {})},
                 {"taken_from": taken, "coverage": round(coverage, 4), "own_transparency": own, "model": model, "warning": warning, "size": list(cutout.size)})


if __name__ == "__main__":
    main()
