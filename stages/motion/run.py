"""Motion stage: makes the finished splat follow the driving video.

ActionMeshV2 finds how 128 places on the splat move; stages/motion/rig.py ties every splat to them. The places
are kept in the axes of the unfinished splat, so that a splat turned, sized or cut later follows the same
movement without the long part being done again.

A person made with LHM++ can follow a skeleton instead (skeleton.py): the drive stage then gives the turns of the joints.
A head made with UIKA moves its face (face.py): the drive stage gives the expressions and the turn of the head.
A scene made from a video moves by itself: only which splat belongs to which moment is written down.
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(STAGE_DIR.parent), str(STAGE_DIR)]
import face  # noqa: E402
import rig as rigs  # noqa: E402
import skeleton  # noqa: E402
import tracked  # noqa: E402
from splatlib import SOLID, TO_WORLD, bounds, convert, not_as_spz, read_ply  # noqa: E402
from stagelib import Stage  # noqa: E402

GPU_MIB, MEMORY_MIB = 9500, 9000
FACE_MIB = 2500
SAME = 1e-4  # of the splat's size: two splats this close are the same one
FEWEST_NODES = 64
CODE = "faa3d3c0 1"  # of ActionMeshV2, and a number to raise when what is kept from a run changes


def carried(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def turn_of(matrix: np.ndarray) -> np.ndarray:
    """The turn in a matrix that turns, sizes and moves."""
    return matrix[:3, :3] / np.linalg.norm(matrix[:3, 0])


def turned(rotations: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Turns as they look after everything was turned by the matrix."""
    turn = turn_of(matrix)
    return turn @ rotations @ turn.T


def still_there(kept: dict[str, np.ndarray], today: np.ndarray, whole: bool) -> np.ndarray | None:
    """Which nodes of an earlier run serve the splat of today, or None when it has to be done again.

    ``today``: its centres in unfinished axes. It may have lost splats since, but not gained any, and with
    ``whole`` not lost any either: a splat re-made from what was read then would show them.
    """
    from scipy.spatial import cKDTree

    then, nodes = kept["made_from"], kept["positions"][0]
    # The nodes sit on the shape itself, whereas a stray splat can be thousands of times as far away. The numbers in
    # a file are exact to about a millionth of the distance.
    size = float(np.ptp(nodes, axis=0).max())

    def near(points: np.ndarray) -> np.ndarray:
        return SAME * size + 2e-6 * np.linalg.norm(points, axis=1)

    if whole and len(then) != len(today) or (cKDTree(then).query(today, workers=-1)[0] > near(today)).any():
        return None
    left = cKDTree(today).query(nodes)[0] <= near(nodes)
    return left if left.sum() >= FEWEST_NODES else None


def smoothed(positions: np.ndarray, amount: float) -> np.ndarray:
    """The ways of the nodes without trembling; the first pose is the splat's own and stays."""
    from scipy.ndimage import gaussian_filter1d

    if amount <= 0 or len(positions) < 2:
        return positions
    out = gaussian_filter1d(positions, (2 * amount) ** 0.5, axis=0, mode="nearest")
    out[0] = positions[0]
    return out


def box_of(rig: rigs.Rig, points: np.ndarray, opacity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Size and middle of the box around the whole movement, in upright axes. ``points`` are in the axes of the file."""
    some = np.flatnonzero(opacity >= SOLID)
    some = some if len(some) >= 100 else np.arange(len(points))
    some = some[::max(1, len(some) // 50_000)]
    part = rigs.Rig(rig.turns, rig.shifts, rig.joints[some], rig.weights[some])
    frames = range(0, len(rig.turns), max(1, len(rig.turns) // 300))
    boxes = np.array([bounds(rigs.posed(part, points[some], t)[0] * TO_WORLD, opacity[some]) for t in frames])
    low, high = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
    return high - low, (low + high) / 2


def spoilt(about: dict, size, middle) -> str | None:
    """Why the re-made frames cannot be written, or None. They are SPZ files, which are coarse and do not reach far."""
    why = not_as_spz(about) or not_as_spz({"size": list(size), "middle": list(middle)})
    return why and why.replace("No SPZ was written: that format", "No new splats were made: their format, SPZ,")


def packed(files: list[Path], out: Path) -> None:
    part = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as pack:
        for i, file in enumerate(files, 1):
            pack.writestr(zipfile.ZipInfo(f"frame_{i:04d}.spz"), file.read_bytes())
    part.replace(out)


def by_moves(stage: Stage, drive: dict) -> None:
    """A person or a head, whose joints or expressions the drive stage gave."""
    follow = drive["metrics"]["follow"]
    finish, made = stage.previous_result("finish"), stage.previous_result("splat")
    known = made["outputs"].get(follow)
    if not known:
        raise SystemExit(f"motion: this splat has no {follow} to move; choose under How it moves what it follows, and run the job again from there")
    about = json.loads(stage.job_path(finish["outputs"]["about"]).read_text())
    stage.progress("tie", 0.1, "Hanging the splat on the skeleton" if follow == "skeleton" else "Tying the splat to the face")
    splat, whole = read_ply(stage.job_path(finish["outputs"]["splat"])), read_ply(stage.job_path(made["outputs"]["splat"]))
    in_file, opacity = np.stack([splat.column(c) for c in "xyz"], axis=1).astype(np.float64), splat.opacity()
    to_today, fps = np.array(about["matrix"], dtype=np.float64).reshape(4, 4).T, float(drive["metrics"]["fps"])
    with np.load(stage.job_path(known)) as file:
        known = {**file, "points": np.stack([whole.column(c) for c in "xyz"], axis=1) * TO_WORLD}
    with np.load(stage.job_path(drive["outputs"]["moves"])) as file:
        clip = dict(file)
    points = carried(in_file * TO_WORLD, np.linalg.inv(to_today))
    if follow == "skeleton":
        rig = skeleton.rig_for(known, clip, points, opacity, to_today, stage.params["place"] == "travels", fps)
    else:
        rig = face.rig_for(known, clip, points, to_today, device_with(FACE_MIB))
    stage.progress("write", 0.7, "Writing the movement")
    size, middle = box_of(rig, in_file, opacity)
    out = stage.out_dir / "tracked.motion"
    tracked.save(out, rig, fps, size, middle)
    frames = len(rig.turns)
    stage.finish({"tracked": stage.relative(out)}, {
        "frames": frames, "fps": fps, "seconds": round((frames - 1) / fps, 2), "nodes": rig.turns.shape[1], "splats": len(splat),
        "follow": follow, "warning": None, "size": [round(float(v), 5) for v in size]})


def by_moments(stage: Stage, place: dict) -> None:
    """A scene made from a video: the place stage wrote down in which frame each splat is there."""
    finish = stage.previous_result("finish")
    about = json.loads(stage.job_path(finish["outputs"]["about"]).read_text())
    stage.progress("tie", 0.1, "Sorting the splats by moment")
    splat = read_ply(stage.job_path(finish["outputs"]["splat"]))
    in_file = np.stack([splat.column(c) for c in "xyz"], axis=1).astype(np.float64)
    with np.load(stage.job_path(place["outputs"]["moments"])) as file:
        frame, frames, fps = file["frame"], int(file["frames"]), float(file["fps"])
    if len(frame) != len(splat):  # some were cut away since
        from scipy.spatial import cKDTree

        whole = read_ply(stage.job_path(place["outputs"]["splat"]))
        to_today = np.array(about["matrix"], dtype=np.float64).reshape(4, 4).T
        before = np.stack([whole.column(c) for c in "xyz"], axis=1) * TO_WORLD
        frame = frame[cKDTree(before).query(carried(in_file * TO_WORLD, np.linalg.inv(to_today)), workers=-1)[1]]
    low, high = bounds(in_file * TO_WORLD, splat.opacity())
    size, middle = high - low, (low + high) / 2
    out = stage.out_dir / "tracked.motion"
    tracked.save_moments(out, rigs.Moments(frame, frames), fps, size, middle)
    stage.finish({"tracked": stage.relative(out)}, {
        "frames": frames, "fps": fps, "seconds": round(frames / fps, 2), "nodes": 0, "splats": len(splat), "follow": "moments", "warning": None,
        "size": [round(float(v), 5) for v in size]})


def device_with(mib: int) -> str:
    """The graphics card when so much of its memory is free; otherwise the work is done without it, which takes longer."""
    import torch

    return "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= mib * 2**20 else "cpu"


def main() -> None:
    stage = Stage(STAGE_DIR)
    place = stage.optional_result("place")
    if place and "moments" in place["outputs"]:
        return by_moments(stage, place)
    drive = stage.optional_result("drive")
    if drive is None:
        stage.finish({}, {"skipped": True})
        return
    if "moves" in drive["outputs"]:
        return by_moves(stage, drive)
    finish = stage.previous_result("finish")
    about = json.loads(stage.job_path(finish["outputs"]["about"]).read_text())
    source, frames, seed = stage.job_path(finish["outputs"]["splat"]), stage.job_path(drive["outputs"]["frames"]), int(stage.params["seed"])
    warning = spoilt(about, about["size"], about["middle"]) if stage.params["remade"] else None
    remade, fps = bool(stage.params["remade"]) and not warning, float(drive["metrics"]["fps"])
    to_today = np.array(about["matrix"], dtype=np.float64).reshape(4, 4).T
    to_unfinished = np.linalg.inv(to_today)

    stage.progress("read", 0.01, "Reading the splat")
    splat = read_ply(source)
    in_file = np.stack([splat.column(c) for c in "xyz"], axis=1).astype(np.float64)
    opacity = splat.opacity()
    unfinished = carried(in_file * TO_WORLD, to_unfinished)

    work = stage.out_dir / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    until = 0.7 if remade else 0.9  # how far the stage is once the movement is known
    peak = None
    runner = None

    def ready(begin: float, end: float):
        """ActionMeshV2, which is loaded only when there is work for it."""
        nonlocal runner
        if runner is None:
            stage.require_free_memory("motion", MEMORY_MIB)
            stage.require_free_gpu("motion", GPU_MIB)
            from runner import Runner

            runner = Runner(lambda *_: None)
        runner.tell = lambda share, message: stage.progress("motion", round(begin + (end - begin) * share, 3), message)
        return runner

    try:
        key = stage.key_of(frames, seed, CODE)
        kept, left = stage.earlier("nodes.npz", key), None
        if kept:
            with np.load(kept) as file:
                nodes = dict(file)
            left = still_there(nodes, unfinished, remade)
        reused = left is not None
        if not reused:
            with zipfile.ZipFile(frames) as pack:
                pack.extractall(work / "frames")
            convert("--ply-logit-opacity", source, "-r", "0,0,180", work / "upright.ply")
            found = ready(0.02, until).follow(work / "upright.ply", work / "frames", seed)
            nodes = {
                "positions": carried(found["positions"], to_unfinished),
                "rotations": turned(found["rotations"], to_unfinished),
                "identity": found["identity"],
                "model_from_unfinished": found["model_from_asset"] @ to_today,
                "made_from": unfinished.astype(np.float32),
            }
            stage.forget("nodes.npz")
            np.savez(stage.out_dir / "nodes.npz", **nodes)
            stage.keep("nodes.npz", key)
            left = np.ones(nodes["positions"].shape[1], dtype=bool)

        stage.progress("tie", until, "Tying the splat to the movement")
        positions = smoothed(nodes["positions"], float(stage.params["smoothing"]))
        places, turns = carried(positions[:, left], to_today), turned(nodes["rotations"][:, left], to_today)
        flip = np.diag(TO_WORLD.astype(np.float64))
        rig = rigs.bind(in_file, opacity, places @ flip, flip @ turns @ flip)
        size, middle = box_of(rig, in_file, opacity)

        outputs, checksum = {}, None
        zipped = stage.out_dir / "remade.zip"
        if remade and (warning := spoilt(about, size, middle)):
            remade = False
        if remade:
            # The nodes tell which splat they were read from, before or after a cut.
            again = stage.key_of(stage.out_dir / "nodes.npz", about["matrix"], stage.params["smoothing"])
            if not reused or stage.earlier("remade.zip", again) is None:
                made = []
                for file in ready(until + 0.03, 0.98).remake(nodes["identity"], nodes["model_from_unfinished"] @ to_unfinished,
                                                        carried(positions, to_today), turned(nodes["rotations"], to_today), work / "remade"):
                    made.append(file.with_suffix(".spz"))
                    convert("--spz-version", "3", file, "-r", "0,0,180", made[-1])
                    file.unlink()
                stage.forget("remade.zip")
                packed(made, zipped)
                stage.keep("remade.zip", again)
            checksum = stage.key_of(zipped)
            outputs["remade"] = stage.relative(zipped)
        else:
            stage.forget(zipped.name)
            zipped.unlink(missing_ok=True)
        out = stage.out_dir / "tracked.motion"
        tracked.save(out, rig, fps, size, middle, checksum)
        peak = runner and runner.peak_mib()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    stage.finish({"tracked": stage.relative(out), **outputs}, {
        "frames": len(positions), "fps": fps, "seconds": round((len(positions) - 1) / fps, 2), "nodes": int(left.sum()), "splats": len(splat),
        "nodes_reused": reused, "warning": warning, "gpu_peak_mib": peak, "size": [round(float(v), 5) for v in size]})


if __name__ == "__main__":
    main()
