"""Place stage: many photos of a room or a garden, or a video of walking through it -> a Gaussian splat of it.

COLMAP finds where each picture was taken from, on the processor. gsplat then fits splats to the pictures.
From a few photos ZipSplat makes them at once (few.py). From a single photo SHARP makes the splats at once, good for a small camera move. A short video in which something moves
becomes a scene that moves (clip.py), or a person who moves and can be seen from all sides (filmed.py).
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
from splatlib import Splat, write_ply, write_points  # noqa: E402
from stagelib import Stage  # noqa: E402

STEPS = {"draft": 3000, "standard": 10000, "fine": 25000}
NEEDS = 6000  # MiB on the graphics card
CLIP_NEEDS, CLIP_MEMORY = 9500, 9000  # the same for a scene that moves, and MiB of the computer's memory
NAMES = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
FAINT = 0.005
MISSING = {False: "If a part of the place is missing, add photos that lead over to it.",
           True: "A video has to be one take, without cuts or fades, and without quick turns. If a part of the place is missing, film it again more slowly."}


def as_splat(made: dict[str, np.ndarray], matrix: np.ndarray) -> Splat:
    """The fitted splats as a splat file, with ``matrix`` applied, which leads to world axes."""
    scale = float(np.linalg.norm(matrix[0, :3]))
    # The library takes the numbers of a file, whose y points down; these have no such habit.
    flip, names, tilts = np.diag([-1.0, -1.0, 1.0]), list(NAMES), []
    if "shN" in made:  # colours that change with the angle, which the library does not turn
        import few

        tilts = [few.turned(made["shN"], flip @ matrix[:3, :3] / scale).transpose(0, 2, 1).reshape(-1, 9)]
        names += [f"f_rest_{i}" for i in range(9)]
    rows = np.column_stack([made["means"], np.zeros_like(made["means"]), made["sh0"][:, 0], made["opacities"], made["scales"],
                            made["quats"] / np.linalg.norm(made["quats"], axis=1, keepdims=True), *tilts]).astype(np.float32)
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 9] > np.log(FAINT / (1 - FAINT)))]
    return headlib.moved(Splat(names, rows), scale, matrix[:3, :3] / scale @ flip, matrix[:3, 3])


def finish(stage: Stage, splat: Splat, way: list[dict], first, metrics: dict, more: dict | None = None) -> None:
    write_ply(stage.out_dir / "raw.ply", splat)
    (stage.out_dir / "path.json").unlink(missing_ok=True)
    if way:
        (stage.out_dir / "path.json").write_text(json.dumps(way))
    first.save(stage.out_dir / "first.jpg", quality=92)
    outputs = {"splat": "raw.ply", **({"path": "path.json"} if way else {}), "first": "first.jpg", **(more or {})}
    stage.finish({key: stage.relative(stage.out_dir / name) for key, name in outputs.items()}, {"splats": len(splat), "camera": None, **metrics})


def cloud_of(stage: Stage, made: dict, views: np.ndarray, lenses: np.ndarray, pictures: list, sizes: list[tuple[int, int]], matrix: np.ndarray) -> dict[str, str]:
    """The surfaces as coloured points. Returns the output, or none when there are hardly any."""
    import cloud
    import torch

    torch.cuda.empty_cache()
    stage.progress("points", 0.94, "Working out the points")
    points, colours = cloud.make(made, views, lenses, pictures, sizes)
    stage.log(f"{len(points)} points")
    if len(points) < 1000:
        return {}
    write_points(stage.out_dir / "points.ply", points @ matrix[:3, :3].T + matrix[:3, 3], colours)
    return {"points": "points.ply"}


def from_one(stage: Stage) -> None:
    import one

    stage.require_free_gpu("look", needed_mib=NEEDS)
    stage.progress("look", 0.1, "Looking at the photo")
    picture, lens = one.read(stage.job_path(stage.params["photos"]))
    made, facts = one.look(picture, lens)
    stage.progress("place", 0.8, "Setting it upright")
    matrix = one.upright(made["means"], made["opacities"])
    if stage.params["one_photo"] == "as it is":
        more = cloud_of(stage, made, np.eye(4)[None], np.array([[[lens, 0, picture.width / 2], [0, lens, picture.height / 2], [0, 0, 1]]]), [picture], [picture.size], matrix)
        finish(stage, as_splat(made, matrix), one.path(made["means"], lens, picture.size, matrix), picture, {"model": "sharp", "photos": 1, **facts, "warning": None}, more)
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
    # No points: what was made up looks right from the way, but its distances do not fit together.
    finish(stage, as_splat(new, whole), way, around.cut(picture, lens)[0], {"model": "flashworld", "photos": 1, **facts, "warning": None})


def from_few(stage: Stage, pictures: Path, given: int, warnings: list[str]) -> None:
    """Up to 48 photos at once."""
    import cameras
    import few
    from PIL import Image

    files = few.chosen(sorted(pictures.rglob("*.jpg"), key=lambda p: p.name))
    if len(files) < given:
        warnings.append(f"{len(files)} of {given} photos were used: more do not fit on the graphics card together.")
    stage.require_free_gpu("look", needed_mib=few.needs(len(files)))
    seen = []
    for file in files:
        with Image.open(file) as opened:
            seen.append(opened.convert("RGB"))
    made, views, lenses, facts = few.make(seen, stage.progress)
    stage.progress("place", 0.92, "Setting it upright")
    points = made["means"][made["opacities"] > np.log(few.SOLID / (1 - few.SOLID))].astype(np.float64)
    matrix = cameras.upright(views, points)
    way = cameras.path(views, lenses, [p.height for p in seen], points, matrix)
    more = cloud_of(stage, made, views, lenses, seen, [p.size for p in seen], matrix)
    finish(stage, as_splat(made, matrix), way, seen[0], {"model": "zipsplat", "photos": given, "placed": len(files), **facts, "warning": " ".join(warnings) or None}, more)


def from_clip(stage: Stage) -> None:
    """A short video in which something moves."""
    import clip
    import videolib
    from PIL import Image

    p, warnings = stage.params, []
    if not p["walk"]:
        raise SystemExit("place: a scene that moves is made from a video, and there is none")
    stage.require_free_memory("look", CLIP_MEMORY)
    stage.require_free_gpu("look", needed_mib=CLIP_NEEDS)
    stage.progress("read", 0.01, "Reading the video")
    fps, work = int(p["clip_fps"]), stage.out_dir / "_work"
    shutil.rmtree(work, ignore_errors=True)
    files = videolib.frames(stage.job_path(p["walk"]), work, "place", float(p["clip_start"]), fps, max(clip.FEWEST, round(float(p["clip_seconds"]) * fps)))
    if len(files) < clip.FEWEST:
        raise SystemExit(f"place: from second {float(p['clip_start']):g} on the video has only {len(files)} frames left, and {clip.FEWEST} are needed")
    with Image.open(files[0]) as opened:
        picture = opened.convert("RGB")
    side = clip.side_for(*picture.size, clip.SIDES[p["quality"]], len(files))
    frames = clip.read(files, side)
    shutil.rmtree(work)
    if len(frames) < len(files):
        warnings.append(f"Only the first {len(frames) / fps:.1f} seconds were used: more does not fit on the graphics card at {fps} frames per second.")
    elif side < clip.SIDES[p["quality"]]:
        warnings.append("The clip is too long for this quality, so it was made in a lower one. A shorter clip, or fewer moments per second, comes out sharper.")
    made, frame, views, lenses, facts = clip.make(frames, fps, int(p["most_splats"]), int(p["seed"]), stage.progress)

    stage.progress("place", 0.9, "Setting it upright")
    depth, whole = facts.pop("depth"), clip.upright(made["means"], made["opacities"])
    splat = as_splat(made, whole)
    if len(splat) != len(frame):
        raise SystemExit("place: the splats and their moments do not fit together")
    np.savez_compressed(stage.out_dir / "moments.npz", frame=frame, frames=len(frames), fps=float(fps))
    if facts.pop("thinned"):
        warnings.append("So much moves that its splats were made fewer and larger. For more detail raise Most splats, or take a shorter clip.")
    way = clip.path(views, lenses, frames.shape[1:3], depth, whole, picture.width / picture.height)
    finish(stage, splat, way, picture, {"model": "neoverse", "photos": len(frames), "frames": len(frames), "fps": fps, **facts, "warning": " ".join(warnings) or None},
           {"moments": "moments.npz"})


def from_person(stage: Stage) -> None:
    """A short video of one person."""
    import filmed

    if not stage.params["walk"]:
        raise SystemExit("place: a person who moves is made from a video, and there is none")
    made, frame, matrix, moments, facts, warnings = filmed.make(stage)
    stage.progress("place", 0.97, "Setting them upright")
    splat = as_splat(made, matrix)
    if len(splat) != len(frame):
        raise SystemExit("place: the splats and their moments do not fit together")
    np.savez_compressed(stage.out_dir / "moments.npz", frame=frame, frames=moments, fps=float(filmed.FPS))
    # They are looked at from around them, so there is no way for a camera.
    finish(stage, splat, [], picture_of(stage, filmed.FPS), {"model": "4danyone", "photos": moments, "frames": moments, "fps": filmed.FPS, **facts, "warning": " ".join(warnings) or None},
           {"moments": "moments.npz", "views": "views.zip"})


def picture_of(stage: Stage, fps: int):
    """The first frame of the part of the video that is used."""
    import videolib
    from PIL import Image

    folder = stage.out_dir / "_first"
    try:
        with Image.open(videolib.frames(stage.job_path(stage.params["walk"]), folder, "place", float(stage.params["clip_start"]), fps)[0]) as opened:
            return opened.convert("RGB")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    for name in ("moments.npz", "points.ply"):
        (stage.out_dir / name).unlink(missing_ok=True)
    if not (p["moving"] and p["filmed"] == "person"):
        stage.forget("views.zip")
        (stage.out_dir / "views.zip").unlink(missing_ok=True)
    if p["moving"]:
        (from_person if p["filmed"] == "person" else from_clip)(stage)
        return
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
    at_once = p["method"] == "at once"
    if not at_once:
        stage.require_free_gpu("read", needed_mib=NEEDS)
    stage.progress("read", 0.01, "Reading the pictures")
    if p["walk"]:
        import few

        given, late = photos.from_video(stage.job_path(p["walk"]), work / "frames", pictures, few.MOST if at_once else int(p["frames"]))
        shutil.rmtree(work / "frames")
        warnings += [late] if late else []
    else:
        given = photos.prepare(stage.job_path(p["photos"]), pictures)
    if at_once:
        if given < 2:
            raise SystemExit("place: a place made at once needs at least two photos")
        from_few(stage, pictures, given, warnings)
        shutil.rmtree(work)
        return
    if given < cameras.FEWEST:
        raise SystemExit(f"place: {given} pictures are too few to be fitted. Choose \"at once\" as the way to make it, or take at least 20, better 50 to 150, that overlap")
    found = cameras.find(pictures, work, bool(p["walk"]), int(p["seed"]), stage.progress)
    left_out = given - len(found.files)
    stage.log(f"{len(found.files)} of {given} pictures placed, {len(found.points)} points")
    if left_out > 0.1 * given:
        other = " Made at once, it can use all of them." if given <= 48 else ""
        warnings.append(f"{left_out} of {given} pictures could not be fitted to the others and were left out. {MISSING[bool(p['walk'])]}{other}")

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
    more = cloud_of(stage, made, found.views, found.lenses, seen, [s.shape[1::-1] for s in seen], matrix)
    finish(stage, splat, way, Image.fromarray(seen[0]), {"model": None, "photos": given, "placed": len(found.files), **facts, "warning": " ".join(warnings) or None}, more)


if __name__ == "__main__":
    main()
