"""Finish stage: clean, turn, size and place a splat. Works on the processor alone.

Parts removed by hand arrive as a list of steps (the ``edits`` setting), not as a list of
splats, so they can be applied again to a new version. Every step is stated in the axes
of the unfinished splat; ``splat.json`` holds the matrix from there to the finished one.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
from splatlib import SOLID, SPZ_TURN, bounds, camera_at, convert, read_ply, read_points, seen_from, triple, write_ply, write_points  # noqa: E402
from stagelib import Stage  # noqa: E402

CELLS = 96  # the finest grid on which parts are told apart, along the longest side
SPECK = 0.002  # a loose part smaller than this share of the splats is a speck
MOST_EDITS, MOST_CORNERS = 500, 2000


def parts(points: np.ndarray, opacity: np.ndarray, faint: bool = False) -> np.ndarray:
    """For each splat, how large the connected part it belongs to is, as a share of all solid splats.

    Faint splats on their own are no part, unless ``faint`` is set. They may be glass, a veil or smoke: they are
    then judged the same way, as a share of all splats. The top of a robot's glass dome was lost without it.
    """
    from scipy import ndimage

    low, high = bounds(points, opacity)
    # Few splats lie far apart: on a fine grid they would all look loose.
    cell = max(float((high - low).max()) / min(CELLS, 1.2 * len(points) ** (1 / 3)), 1e-9)
    # Strays far outside end up in the outermost cells, with a gap before them.
    place = np.clip(np.floor((points - low) / cell), -4, np.ceil((high - low) / cell) + 4).astype(np.int64) + 4

    def shares(which: np.ndarray, total: int) -> np.ndarray:
        grid = np.zeros(place.max(axis=0) + 1, dtype=np.int64)
        np.add.at(grid, tuple(place[which].T), 1)
        labels, count = ndimage.label(ndimage.binary_dilation(grid > 0, np.ones((3, 3, 3))), np.ones((3, 3, 3)))
        share = np.bincount(labels.ravel(), weights=grid.ravel(), minlength=count + 1) / max(total, 1)
        share[0] = 0.0
        return share[labels[tuple(place.T)]]

    solid = opacity >= SOLID
    share = shares(solid, int(solid.sum()))
    alone = share == 0
    if faint and alone.any():
        share[alone] = shares(alone, len(points))[alone]
    return share


def inside(polygon: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Which points lie inside a closed outline (even-odd rule)."""
    result = np.zeros(len(x), dtype=bool)
    for (x1, y1), (x2, y2) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if y1 != y2:
            result ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return result


def read_edits(text: str) -> list[dict]:
    if not text.strip():
        return []
    try:
        edits = json.loads(text)
        assert isinstance(edits, list) and len(edits) <= MOST_EDITS
        for edit in edits:
            matrix = np.array(edit["matrix"], dtype=np.float64)
            assert matrix.shape == (16,) and np.isfinite(matrix).all() and edit["op"] in ("lasso", "box")
            if edit["op"] == "lasso":
                outline = np.array(edit["outline"], dtype=np.float64)
                assert outline.ndim == 2 and outline.shape[1] == 2 and 3 <= len(outline) <= MOST_CORNERS and np.isfinite(outline).all()
    except (ValueError, KeyError, TypeError, AssertionError):
        raise SystemExit("finish: the list of removed parts cannot be read") from None
    return edits


def after_edits(points: np.ndarray, edits: list[dict]) -> np.ndarray:
    """Which splats are left. A lasso removes what its outline covers on the screen it was drawn on;
    a box keeps what lies inside it. Matrices are column by column, as in three.js."""
    keep = np.ones(len(points), dtype=bool)
    for edit in edits:
        matrix = np.array(edit["matrix"], dtype=np.float64).reshape(4, 4).T
        at = points @ matrix[:3, :3].T + matrix[:3, 3]
        if edit["op"] == "box":
            keep &= (np.abs(at) <= 1.0).all(axis=1)
        else:
            depth = points @ matrix[3, :3] + matrix[3, 3]
            ahead = depth > 1e-9
            at = at[:, :2] / np.where(ahead, depth, 1.0)[:, None]
            keep &= ~(ahead & inside(np.array(edit["outline"], dtype=np.float64), at[:, 0], at[:, 1]))
    return keep


def turned(axis: int, degrees: float) -> np.ndarray:
    a, b, c = math.radians(degrees), (axis + 1) % 3, (axis + 2) % 3
    m = np.eye(3)
    m[b, b] = m[c, c] = math.cos(a)
    m[c, b], m[b, c] = math.sin(a), -math.sin(a)
    return m


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    camera = model = None
    way, cloud = [], None
    if p["splat"]:
        source = stage.job_path(p["splat"])
    else:
        place = stage.optional_result("place")
        result = place or stage.previous_result("splat")
        way = json.loads(stage.job_path(place["outputs"]["path"]).read_text()) if place and "path" in place["outputs"] else []
        cloud = place["outputs"].get("points") if place else None
        source, camera, model = stage.job_path(result["outputs"]["splat"]), result["metrics"]["camera"], result["metrics"]["model"]
    if not source.is_file():
        raise SystemExit(f"finish: splat not found: {source}")

    stage.progress("read", 0.05, "Reading the splat")
    work = stage.out_dir / "work.ply"
    convert(source, *(SPZ_TURN if source.suffix.lower() == ".spz" else []), work, "--filter-nan")
    splat = read_ply(work)
    if not splat.is_whole():
        raise SystemExit("finish: this file holds a point cloud or a mesh, not a Gaussian splat")
    before = len(splat)
    edits = read_edits(p["edits"] or "")
    if edits:
        splat = splat.kept(after_edits(splat.points().astype(np.float64), edits))
    by_hand = before - len(splat)
    # In a place, what stands on its own is a lamp or the house across the street.
    clean = "off" if way else p["clean"]
    if len(splat) and clean != "off":
        stage.progress("clean", 0.3, "Looking for loose bits")
        share = parts(splat.points(), splat.opacity(), faint=clean == "specks")
        limit = SPECK if clean == "specks" else share.max()
        splat = splat.kept(share >= min(limit, share.max()))
    if not len(splat):
        raise SystemExit("finish: nothing is left of the splat; undo the last cuts")
    loose = before - by_hand - len(splat)
    write_ply(work, splat)

    stage.progress("place", 0.6, "Turning and placing it")
    # The side the photo shows was found by the model; turn it to the front.
    turns = [(1, float(p["turn"]) - (camera["yaw"] if camera else 0.0)), (0, float(p["tilt"])), (2, float(p["roll"]))]
    rotation, actions = np.eye(3), []
    for axis, degrees in turns:
        if abs(degrees) > 1e-4:
            rotation = turned(axis, degrees) @ rotation
            actions += ["-r", triple(degrees if i == axis else 0.0 for i in range(3))]
    opacity = splat.opacity()
    points = splat.points() @ rotation.T.astype(np.float32)
    low, high = bounds(points, opacity)
    place = p["place"] if p["place"] != "auto" else "stand" if camera else "keep"
    scale, move = 1.0, np.zeros(3)
    if place != "keep":
        scale = float(p["size"]) / max(float((high - low).max()), 1e-9)
        move = -scale * (low + high) / 2
        if place == "stand":
            move[1] = -scale * low[1]
        actions += ["-s", f"{scale:.9f}", "-t", triple(move)]
    out = stage.out_dir / "splat.ply"
    convert(work, *actions, out)
    work.unlink()
    size, middle = (high - low) * scale, (low + high) / 2 * scale + move
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation * scale, move
    about = {
        "splats": len(splat),
        "model": model,
        "axes": "The PLY follows the 3DGS habit of y pointing down: half a turn around z puts it upright. Everything below is in the upright axes: x right, y up, z towards the viewer, in metres.",
        "size": [round(float(v), 5) for v in size],
        "middle": [round(float(v), 5) for v in middle],
        # Where the photo was taken from, in the finished splat.
        "camera": camera and {k: round(v, 4) for k, v in seen_from(rotation @ camera_at(camera["yaw"], camera["pitch"], 1.0)).items()},
        # The way through a place: camera positions along which its pictures were taken.
        **({"path": [{**key, **{k: [round(float(v), 4) for v in matrix[:3, :3] @ key[k] + matrix[:3, 3]] for k in ("position", "target")}} for key in way]} if way else {}),
        "matrix": [float(v) for v in matrix.T.ravel()],
    }
    (stage.out_dir / "splat.json").write_text(json.dumps(about, indent=2))
    outputs = {"splat": out, "about": stage.out_dir / "splat.json"}
    (stage.out_dir / "points.ply").unlink(missing_ok=True)
    if cloud:
        points, colours = read_points(stage.job_path(cloud))
        keep = after_edits(points.astype(np.float64), edits)
        if keep.any():
            outputs["points"] = stage.out_dir / "points.ply"
            write_points(outputs["points"], points[keep] @ matrix[:3, :3].T + matrix[:3, 3], colours[keep])
    warning = None
    if clean != "off" and loose > 0.05 * before:
        warning = f"The clean-up removed {100 * loose / before:.0f} % of the splats. If a part is missing, switch the clean-up off."
    stage.log(f"{before} splats, {by_hand} removed by hand, {loose} loose, {len(splat)} left")
    stage.finish({key: stage.relative(path) for key, path in outputs.items()},
                 {"splats": len(splat), "removed_by_hand": by_hand, "removed_loose": loose, "size": about["size"], "warning": warning})


if __name__ == "__main__":
    main()
