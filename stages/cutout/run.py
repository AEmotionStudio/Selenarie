"""Cut-out stage: photo -> object on a transparent background (BEN3 or BiRefNet).

Doing this first lets the user see the cut-out before a splat is made of it, and lets a
photo that already has a transparent background be used as it is.

Runs in the shared environment (`.venv` is a link to stages/core/.venv). The models are in stages/cutlib.py.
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


def find_views(stage: Stage) -> list[Path]:
    """The further photos of the same subject, in the order they were given."""
    if not stage.params["views"]:
        return []
    folder = stage.job_path(stage.params["views"])
    return sorted((p for p in folder.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES), key=lambda p: (len(p.stem), p.stem))


def opened(path: Path):
    """The photo upright and with alpha, and whether its background is transparent already."""
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        photo = ImageOps.exif_transpose(image)
        has_alpha = photo.mode in ("RGBA", "LA") or "transparency" in photo.info
        photo = photo.convert("RGBA")
    return photo, has_alpha and own_transparency(photo)


def side_by_side(cutouts: list, height: int = 720):
    """All of them in one picture, to look at."""
    from PIL import Image

    small = [c.convert("RGBA").resize((max(1, round(c.width * height / c.height)), height), Image.Resampling.LANCZOS) for c in cutouts]
    out = Image.new("RGBA", (sum(c.width for c in small), height))
    left = 0
    for c in small:
        out.paste(c, (left, 0))
        left += c.width
    return out


def without_faint(cutout):
    """The cut-out as numbers, without what is too thin to be seen."""
    import numpy as np

    rgba = np.array(cutout)
    rgba[rgba[:, :, 3] <= FAINT, 3] = 0
    return rgba


def main() -> None:
    stage = Stage(STAGE_DIR)
    if not stage.params["enabled"]:
        stage.log("not enabled; the photo has to have a transparent background")
        stage.finish({}, {"skipped": True})
        return
    import numpy as np
    from PIL import Image

    source, others = find_image(stage), find_views(stage)
    photo, own = opened(source)
    views = [opened(path) for path in others]
    model = cutter = None
    if not own or not all(clear for _, clear in views):
        model = stage.model_choice("model")
        stage.require_free_gpu("cutout", needed_mib=Cutter.NEEDS[model])
        stage.progress("cutout", 0.1, "Loading the background remover")
        cutter = Cutter(model, "cutout")
    if own:
        stage.progress("cutout", 0.5, "The photo already has a transparent background; using it")
        cutout = photo
    else:
        stage.progress("cutout", 0.6, "Cutting the object out")
        cutout = cutter(photo.convert("RGB"))

    rgba = without_faint(cutout)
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
                   "The splat ends where the picture ends; a picture that shows it whole works better. For a head that can talk this does not matter.")
    if warning:
        stage.log(warning)
    out = stage.out_dir / "cutout.png"
    cutout.save(out)
    made, empty = [], []
    for i, (view, clear) in enumerate(views, 2):
        stage.progress("cutout", round(0.6 + 0.4 * (i - 1) / (len(views) + 1), 2), f"Cutting out photo {i} of {len(views) + 1}")
        cut = without_faint(view if clear else cutter(view.convert("RGB")))
        if float((cut[:, :, 3] > 127).mean()) < 0.01:
            empty.append(i)
            continue
        made.append(stage.out_dir / f"view-{i}.png")
        Image.fromarray(cut).save(made[-1])
    if empty:
        warning = (warning + " " if warning else "") + f"Nothing was found to cut out in photo {', '.join(map(str, empty))}, so it is left out."
        stage.log(warning)
    if made:
        side_by_side([cutout, *(Image.open(path) for path in made)]).save(stage.out_dir / "all.png")
    # The drive stage begins at the same moment of the same video.
    given = stage.params["image"] or ""
    taken = {"video": given, "start": float(stage.params["start"])} if is_video(Path(given)) else None
    stage.finish({"cutout": stage.relative(out), **({"photo": stage.relative(source)} if taken else {}), **({"all": stage.relative(stage.out_dir / "all.png")} if made else {})},
                 {"taken_from": taken, "coverage": round(coverage, 4), "own_transparency": own, "model": model, "warning": warning, "size": list(cutout.size), "views": [stage.relative(path) for path in made]})


if __name__ == "__main__":
    main()
