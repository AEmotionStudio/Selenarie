"""Place stage: many photos of a room or a garden, or a video of walking through it -> a Gaussian splat of it.

COLMAP finds where each picture was taken from, on the processor. gsplat then fits splats to the pictures.
From a single photo SHARP makes the splats at once, good for a small camera move.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(STAGE_DIR), str(STAGE_DIR.parent)]
import headlib  # noqa: E402
from splatlib import Splat, write_ply  # noqa: E402
from stagelib import Stage  # noqa: E402

STEPS = {"draft": 3000, "standard": 10000, "fine": 25000}
NEEDS = 6000  # MiB on the graphics card
NAMES = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
FAINT = 0.005
MISSING = {False: "If a part of the place is missing, add photos that lead over to it.",
           True: "A video has to be one take, without cuts or fades, and without quick turns. If a part of the place is missing, film it again more slowly."}


def as_splat(made: dict[str, np.ndarray], matrix: np.ndarray) -> Splat:
    """The fitted splats as a splat file, with ``matrix`` applied, which leads to world axes."""
    rows = np.column_stack([made["means"], np.zeros_like(made["means"]), made["sh0"][:, 0], made["opacities"], made["scales"],
                            made["quats"] / np.linalg.norm(made["quats"], axis=1, keepdims=True)]).astype(np.float32)
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 9] > np.log(FAINT / (1 - FAINT)))]
    scale = float(np.linalg.norm(matrix[0, :3]))
    # The library takes the numbers of a file, whose y points down; these have no such habit.
    flip = np.diag([-1.0, -1.0, 1.0])
    return headlib.moved(Splat(list(NAMES), rows), scale, matrix[:3, :3] / scale @ flip, matrix[:3, 3])


def finish(stage: Stage, splat: Splat, way: list[dict], first, metrics: dict) -> None:
    write_ply(stage.out_dir / "raw.ply", splat)
    (stage.out_dir / "path.json").write_text(json.dumps(way))
    first.save(stage.out_dir / "first.jpg", quality=92)
    outputs = {"splat": "raw.ply", "path": "path.json", "first": "first.jpg"}
    stage.finish({key: stage.relative(stage.out_dir / name) for key, name in outputs.items()}, {"splats": len(splat), "camera": None, **metrics})


def from_one(stage: Stage) -> None:
    import one

    stage.require_free_gpu("look", needed_mib=NEEDS)
    stage.progress("look", 0.1, "Looking at the photo")
    picture, lens = one.read(stage.job_path(stage.params["photos"]))
    made, facts = one.look(picture, lens)
    stage.progress("place", 0.8, "Setting it upright")
    matrix = one.upright(made["means"], made["opacities"])
    if stage.params["one_photo"] == "as it is":
        finish(stage, as_splat(made, matrix), one.path(made["means"], lens, picture.size, matrix), picture, {"model": "sharp", "photos": 1, **facts, "warning": None})
        return
    import around
    import torch

    torch.cuda.empty_cache()
    stage.progress("make", 0.2, "Loading the model that makes up the rest")
    camera = matrix[:3, :3] @ np.diag([1.0, -1.0, -1.0])  # from a camera with y up
    # Its size is any; the photo's middle distance is known in metres.
    edges = np.array([min(1.0, around.WIDE / around.HIGH * picture.height / picture.width), min(1.0, around.HIGH / around.WIDE * picture.width / picture.height)])
    spots = np.abs(made["means"][:, :2] / made["means"][:, 2:].clip(1e-6)) * lens
    far = float(np.median(made["means"][(spots < edges * [picture.width / 2, picture.height / 2]).all(axis=1), 2]))
    new, track, facts = around.make(picture, lens, stage.params["one_photo"], camera, int(stage.params["seed"]), stage.progress)
    stage.progress("place", 0.92, "Setting it upright")
    size = far / max(facts.pop("depth"), 1e-6)
    whole = np.eye(4)
    whole[:3, :3], whole[1, 3] = size * camera, matrix[1, 3]
    way = around.path(track, size, float(matrix[1, 3]), facts.pop("fov"))
    finish(stage, as_splat(new, whole), way, around.cut(picture, lens)[0], {"model": "flashworld", "photos": 1, **facts, "warning": None})


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if p["from"] == "one":
        from_one(stage)
        return
    import cameras
    import photos

    if not p["photos"] and not p["walk"]:
        raise SystemExit("place: there are no photos and no video to make a place from")
    work = stage.out_dir / "_work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    pictures, warnings = work / "pictures", []
    stage.require_free_gpu("read", needed_mib=NEEDS)
    stage.progress("read", 0.01, "Reading the pictures")
    if p["walk"]:
        given, late = photos.from_video(stage.job_path(p["walk"]), work / "frames", pictures, int(p["frames"]))
        shutil.rmtree(work / "frames")
        warnings += [late] if late else []
    else:
        given = photos.prepare(stage.job_path(p["photos"]), pictures)
    if given < cameras.FEWEST:
        raise SystemExit(f"place: {given} pictures are too few for a place; take at least 20, better 50 to 150, that overlap")
    found = cameras.find(pictures, work, bool(p["walk"]), stage.progress)
    left_out = given - len(found.files)
    stage.log(f"{len(found.files)} of {given} pictures placed, {len(found.points)} points")
    if left_out > 0.1 * given:
        warnings.append(f"{left_out} of {given} pictures could not be fitted to the others and were left out. {MISSING[bool(p['walk'])]}")

    import fit
    from PIL import Image

    stage.require_free_gpu("fit", needed_mib=NEEDS)
    stage.progress("fit", 0.41, "Fitting splats to the pictures")
    seen = []
    for file in found.files:
        with Image.open(file) as opened:
            seen.append(np.array(opened.convert("RGB")))
    made, facts = fit.fit(seen, found.views, found.lenses, found.points, found.colours, found.seen, STEPS[p["quality"]], int(p["most_splats"]), int(p["seed"]), bool(p["check"]), stage.progress)

    stage.progress("place", 0.96, "Setting it upright")
    matrix = cameras.upright(found.views, found.points)
    splat = as_splat(made, matrix)
    way = cameras.path(found.views, found.lenses, [s.shape[0] for s in seen], found.points, matrix)
    shutil.rmtree(work)
    finish(stage, splat, way, Image.fromarray(seen[0]), {"model": None, "photos": given, "placed": len(found.files), **facts, "warning": " ".join(warnings) or None})


if __name__ == "__main__":
    main()
