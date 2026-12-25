"""Where the pictures were taken from, found with COLMAP on the processor; and the place set upright on its floor."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from splatlib import film_shape

FEWEST = 8  # pictures that must fit together to make a place
ATTEMPTS = 5  # at fitting them together,
ENOUGH = 3  # and as soon as there is something to go on
GOOD_FIT = 0.8  # pixels: how far the points may lie from where the pictures show them, on average
EYES = 1.5  # metres: how high above the floor a camera is held. Photos do not say how large a place is.
FEATURES = 4096
LEVEL = 0.5  # how much of a photo's tilt is left on the way through the place
EDGE = 0.95  # of what a photo shows is surely there, a little shaking left out
SHOWN = 0.9  # of the edge of the view has to be in some picture
WIDE = 50  # degrees: what is seen at once there, where the pictures cover that much


@dataclass
class Found:
    files: list[Path]  # without the lens's distortion
    views: np.ndarray  # from the world to each camera: x right, y down, z forward
    lenses: np.ndarray  # 3 by 3
    points: np.ndarray
    colours: np.ndarray  # 0 to 1
    seen: list[tuple[np.ndarray, np.ndarray]]  # for each picture: pixels, and the points they show


def find(pictures: Path, work: Path, in_order: bool, seed: int, tell) -> Found:
    import pycolmap

    pycolmap.logging.minloglevel = 2
    threads = max(1, (os.cpu_count() or 4) - 2)
    total = sum(1 for _ in pictures.rglob("*.jpg"))
    database = work / "colmap.db"
    tell("look", 0.05, f"Looking for details in {total} pictures")
    reading = pycolmap.FeatureExtractionOptions()
    reading.num_threads, reading.use_gpu, reading.sift.max_num_features = threads, False, FEATURES
    pycolmap.extract_features(database, pictures, camera_mode=pycolmap.CameraMode.PER_FOLDER, extraction_options=reading)
    tell("match", 0.12, "Comparing the pictures with each other")
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads, matching.use_gpu = threads, False
    if in_order and total > 80:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap, pairing.quadratic_overlap = 15, True
        pycolmap.match_sequential(database, matching_options=matching, pairing_options=pairing)
    else:
        pycolmap.match_exhaustive(database, matching_options=matching)
    sparse = work / "sparse"

    def fit_together(attempt: int):
        placed = [0]

        def one_more() -> None:
            placed[0] += 1
            again = "" if attempt == 0 else f", attempt {attempt + 1}"
            tell("place", 0.3 + 0.1 * min(1.0, placed[0] / total), f"Finding where they were taken: {min(placed[0], total)} of {total}{again}")

        shutil.rmtree(sparse, ignore_errors=True)
        sparse.mkdir()
        options = pycolmap.IncrementalPipelineOptions()
        options.random_seed = (seed * ATTEMPTS + attempt) % 2**31
        models = pycolmap.incremental_mapping(database, pictures, sparse, options=options, next_image_callback=one_more)
        return max(models.values(), key=lambda m: m.num_reg_images(), default=None)

    best = best_fit(fit_together, total)
    if best is None or best.num_reg_images() < FEWEST:
        raise SystemExit("place: the pictures could not be fitted together. Take more of them, each showing at least half of what the one before shows, "
                         "while moving sideways and not only turning on the spot. Bare walls, mirrors and blur make it harder. Or have the place made at once, "
                         "which works from few photos too.")
    shutil.rmtree(sparse)
    sparse.mkdir()
    best.write(sparse)
    pycolmap.undistort_images(work / "even", sparse, pictures)
    return read(work / "even")


def best_fit(fit_together, total: int):
    """COLMAP begins with two pictures picked partly by chance. From an unlucky pair it gets no further, or it takes the
    lens for a much wider one and bends the whole place; for someone who walks straight ahead that was every second time.
    So it begins again when few pictures found their place or they fit badly, and the best attempt counts."""
    best, placed, error = None, 0, 0.0
    for attempt in range(ATTEMPTS):
        found = fit_together(attempt)
        if found is not None:
            count, off = found.num_reg_images(), found.compute_mean_reprojection_error()
            if count >= FEWEST and 2 * count >= total and off <= GOOD_FIT:
                return found
            if count > 1.1 * placed or (count >= 0.9 * placed and off < error):
                best, placed, error = found, count, off
        if placed >= FEWEST and attempt + 1 >= ENOUGH:
            break
    return best


def read(folder: Path) -> Found:
    import pycolmap

    model = pycolmap.Reconstruction(folder / "sparse")
    images = sorted((i for i in model.images.values() if i.has_pose), key=lambda i: Path(i.name).name)
    points = {k: p for k, p in model.points3D.items() if p.track.length() > 2}
    seen = []
    for image in images:
        there = [(p.xy, points[p.point3D_id].xyz) for p in image.points2D if p.has_point3D() and p.point3D_id in points]
        seen.append((np.array([a for a, _ in there]).reshape(-1, 2), np.array([b for _, b in there]).reshape(-1, 3)))
    return Found([folder / "images" / i.name for i in images], np.stack([np.vstack([i.cam_from_world().matrix(), [0, 0, 0, 1]]) for i in images]),
                 np.stack([model.cameras[i.camera_id].calibration_matrix() for i in images]),
                 np.array([p.xyz for p in points.values()]), np.array([p.color for p in points.values()]) / 255, seen)


def eyes(views: np.ndarray) -> np.ndarray:
    """Where the cameras stand."""
    return -np.einsum("nji,nj->ni", views[:, :3, :3], views[:, :3, 3])


def upright(views: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The 4 by 4 matrix into world axes in metres: x right, y up, the floor at 0, the first picture looking away from us (-z)."""
    right, down, ahead = views[:, 0, :3], views[:, 1, :3], views[:, 2, :3]
    # People hold cameras level, tilted up or down but not sideways: up is square to every "right". Someone who only
    # walks straight ahead has a single "right"; then it counts that a way leads along the ground, not up into the air.
    up = -down.mean(axis=0)
    up /= np.linalg.norm(up)
    moved = eyes(views) - eyes(views).mean(axis=0)
    ways = moved.T @ moved / max(float((moved**2).sum()), 1e-12)
    _, turns = np.linalg.eigh(right.T @ right / len(right) + 0.03 * ways - 0.001 * np.outer(up, up))
    level = turns[:, 0] * np.sign(turns[:, 0] @ up)
    # Pictures taken on their side say nothing of the kind; then the mean has to do.
    up = level if level @ up > 0.8 else up
    back = -ahead[0] + (ahead[0] @ up) * up
    back = back if np.linalg.norm(back) > 0.05 else np.cross(right[0], up)
    back /= np.linalg.norm(back)
    turn = np.stack([np.cross(up, back), up, back])
    at, cloud = eyes(views) @ turn.T, points @ turn.T
    middle, height = np.median(at, axis=0), float(np.median(at[:, 1]))
    span = max(float(np.percentile(np.linalg.norm(at - middle, axis=1), 90)), 1e-6)
    below = cloud[(np.linalg.norm((cloud - middle)[:, [0, 2]], axis=1) < 3 * span) & (cloud[:, 1] < height)]
    floor = float(np.percentile(below[:, 1], 3)) if len(below) >= 50 else height - span
    scale = EYES / max(height - floor, 1e-6)
    out = np.eye(4)
    out[:3, :3] = scale * turn
    out[:3, 3] = -scale * np.array([middle[0], floor, middle[2]])
    return out


def covered(at: np.ndarray, ahead: np.ndarray, away: float, eyes_: np.ndarray, axes: np.ndarray, reach: np.ndarray) -> tuple[np.ndarray, bool]:
    """How high the view may be at each position, in degrees, so that a film has no empty edges, and whether that was
    possible everywhere: at the beginning of a way straight ahead no more is known than the first pictures show. ``reach`` is how far each picture sees to the
    side and up, as tangents."""
    shape = film_shape(float(reach[0, 0] / reach[0, 1]))[1]
    # What a film can show of each picture. No position gets less than the nearest one, and none more than WIDE unless the pictures do.
    own = np.degrees(2 * np.arctan(np.minimum(reach[:, 1], reach[:, 0] / shape)))
    most = max(float(np.median(own)), WIDE)
    line = np.linspace(-1, 1, 9)
    edge = np.concatenate([np.column_stack([line, side + 0 * line]) for side in (-1, 1)] + [np.column_stack([side + 0 * line, line]) for side in (-1, 1)])
    out, everywhere = [], True
    for place, front in zip(at, ahead):
        least = min(EDGE * float(own[np.linalg.norm(eyes_ - place, axis=1).argmin()]), WIDE)
        right = np.cross(front, [0.0, 1.0, 0.0])
        right /= max(float(np.linalg.norm(right)), 1e-6)
        up = np.cross(right, front)
        for fov in [*np.arange(most, least, -2.0), least]:
            tall = np.tan(np.radians(fov / 2))
            rays = front + np.outer(edge[:, 0] * tall * shape, right) + np.outer(edge[:, 1] * tall, up)
            spots = place + np.concatenate([far * away * rays for far in (0.5, 1, 2)])
            there = np.einsum("nij,nkj->nki", axes, spots[None] - eyes_[:, None])  # picture, spot, axis
            deep = np.maximum(there[..., 2], 1e-6)
            shown = (there[..., 2] > 0) & (np.abs(there[..., 0]) < deep * reach[:, :1]) & (np.abs(there[..., 1]) < deep * reach[:, 1:])
            if shown.any(axis=0).reshape(3, -1).mean(axis=1).min() >= SHOWN:
                out.append(float(fov))
                break
        else:
            out.append(least)
            everywhere = False
    return np.array(out), everywhere


def path(views: np.ndarray, lenses: np.ndarray, heights: list[int], points: np.ndarray, matrix: np.ndarray, most: int = 24) -> list[dict]:
    """Camera positions along the way the pictures were taken, for the viewer and the video. The first is the first picture."""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d

    turn = matrix[:3, :3]
    scale = np.linalg.norm(turn[0])
    at, ahead = eyes(views) @ turn.T + matrix[:3, 3], views[:, 2, :3] @ turn.T / scale
    # Pictures that jump about are no way to walk; only the first stretch without a jump is one.
    steps = np.linalg.norm(np.diff(at, axis=0), axis=1)
    jumps = np.flatnonzero(steps > max(6 * float(np.median(steps)), 0.3)) if len(steps) else []
    end = next((int(j) + 1 for j in jumps if j + 1 >= max(FEWEST, len(at) // 3)), len(at)) if len(jumps) else len(at)
    smooth = len(at[:end]) / most
    at[:end], ahead[:end] = (gaussian_filter1d(v[:end], smooth, axis=0, mode="nearest") if smooth > 0.5 else v[:end] for v in (at, ahead))
    # Pictures are not taken at an even pace, but a walk is: equal distances from one position to the next. Turning on the spot counts a little.
    far = np.linalg.norm(np.diff(at[:end], axis=0), axis=1)
    reached = np.concatenate([[0], np.cumsum(far + 0.1 * max(float(far.mean()), 1e-6))])
    even = np.linspace(0, reached[-1], min(most, end))
    at, ahead = (np.stack([np.interp(even, reached, row) for row in v[:end].T], axis=-1) for v in (at, ahead))
    away = max(float(np.median(np.linalg.norm(points @ turn.T + matrix[:3, 3] - at[0], axis=1))), 0.5)
    # Photos are aimed at things, often downwards; someone who walks looks ahead, and sees more at once than a photo shows.
    reach = np.column_stack([lenses[:, 0, 2] / lenses[:, 0, 0], np.array(heights) / 2 / lenses[:, 1, 1]])
    aimed = ahead
    for level in np.linspace(LEVEL, 1, 6):  # but no higher than the pictures show
        ahead = aimed * [1, level, 1]
        ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
        wide, everywhere = covered(at, ahead, away, eyes(views) @ turn.T + matrix[:3, 3], views[:, :3, :3] @ turn.T / scale, reach)
        if everywhere:
            break
    fov = gaussian_filter1d(minimum_filter1d(wide, 3, mode="nearest"), 1.0, mode="nearest")
    return [{"position": [round(float(v), 4) for v in p], "target": [round(float(v), 4) for v in p + min(away, 3.0) * a], "fov": round(float(min(f, 100)), 2)}
            for p, a, f in zip(at, ahead, fov)]
