"""Objects from several photos: what stages/splat does when ReconViaGen makes the splat. The model itself runs in
stages/recon, in its own environment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import headlib
import makerlib
from splatlib import Splat, camera_at, write_ply

HERE = Path(__file__).resolve().parent / "recon"
SIDE = 518  # of the square pictures the model reads
ROOM = 1.1  # width of the picture as a share of the object's, as in the authors' code
SURE = 204  # of 255: from here on a pixel counts as part of the object when its middle is looked for
MOST = 8  # photos; more were not tested
NEEDS = 6500  # MiB on the graphics card, with eight photos
Z_UP = np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]])  # from the model's file, read as a splat file, to world axes
CELLS = 48  # the first look for the front compares pictures this small
YAWS, PITCHES = range(0, 360, 12), (-10, 10, 30, 55)


def shown(cutout):
    """The object on black, in the middle of a square, or None when the cut-out is empty."""
    from PIL import Image

    cutout = cutout.convert("RGBA")
    box = cutout.getchannel("A").point(lambda v: 255 * (v > SURE)).getbbox()
    if box is None:
        return None
    side = max(1, int(max(box[2] - box[0], box[3] - box[1]) * ROOM))
    left, top = round((box[0] + box[2] - side) / 2), round((box[1] + box[3] - side) / 2)
    out = Image.new("RGBA", (side, side), "black")
    out.alpha_composite(cutout.crop((left, top, left + side, top + side)))
    return out.convert("RGB").resize((SIDE, SIDE), Image.Resampling.LANCZOS)


def small(cutout) -> np.ndarray:
    """The object filling a small square picture, colours times opacity, and its opacity."""
    from PIL import Image

    box = headlib.subject_box(cutout)
    side = max(box[2] - box[0], box[3] - box[1])
    left, top = (box[0] + box[2] - side) // 2, (box[1] + box[3] - side) // 2
    area = cutout.crop((left, top, left + side, top + side)).convert("RGBa")
    return np.asarray(area.resize((CELLS, CELLS), Image.Resampling.BOX), dtype=np.float32) / 255


def axes_of(yaw: float, pitch: float) -> np.ndarray:
    """Right, up and towards the camera, for a camera at these angles."""
    z = np.array(camera_at(yaw, pitch, 1.0))
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def seen_along(points: np.ndarray, colour: np.ndarray, axes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The colour in every cell of a small picture of the object along these axes, and which cells it covers."""
    seen = points @ (axes * [[1], [-1], [1]]).T
    low, high = np.percentile(seen[:, :2], [0.1, 99.9], axis=0)
    span = max(float((high - low).max()), 1e-9)
    cell = np.floor(((seen[:, :2] - (low + high) / 2) / span + 0.5) * (CELLS - 1e-6)).astype(int)
    ok = ((cell >= 0) & (cell < CELLS)).all(axis=1)
    at, near, colour = cell[ok, 1] * CELLS + cell[ok, 0], seen[ok, 2], colour[ok]
    top = np.full(CELLS * CELLS, -np.inf)
    np.maximum.at(top, at, near)
    skin = near > top[at] - 0.03 * span
    count = np.bincount(at[skin], minlength=CELLS * CELLS)
    total = np.stack([np.bincount(at[skin], colour[skin, i], CELLS * CELLS) for i in range(3)], axis=1)
    return total / np.maximum(count, 1)[:, None], count > 0


def unlike(points: np.ndarray, colour: np.ndarray, axes: np.ndarray, photo: np.ndarray) -> float:
    """How different the object looks along these axes from a ``small`` photo."""
    mean, here = seen_along(points, colour, axes)
    there = photo[..., 3].ravel() > 0.5
    both = here & there
    if not both.any():
        return 9.0
    return float(np.abs(mean[both] - photo.reshape(-1, 4)[both, :3]).mean()) + 0.5 * float(1 - both.sum() / (here | there).sum())


def front(splat: Splat, cutouts: list, turns: list, yaws=YAWS) -> dict[str, float]:
    """Where the first photo was taken from. The model puts objects upright, but turned as it likes.

    ``turns`` says how the photos were taken relative to each other, so all of them together decide on one angle.
    ``yaws``: where to look for it, when the model knows about where it is."""
    solid = np.random.default_rng(0).permutation(np.flatnonzero(headlib.solid_ones(splat)))[:20000]
    points, colour = splat.points()[solid].astype(np.float64), headlib.colours(splat)[solid]
    flip, turns = np.diag([1.0, -1.0, -1.0]), np.asarray(turns, dtype=np.float64)
    steps = [flip @ turn @ turns[0].T @ flip for turn in turns]
    photos = [small(cutout) for cutout in cutouts]

    def off(yaw: float, pitch: float) -> float:
        axes = axes_of(yaw, pitch)
        return float(np.mean([unlike(points, colour, step @ axes, photo) for step, photo in zip(steps, photos)]))

    best = min((off(yaw, pitch), yaw, pitch) for yaw in yaws for pitch in PITCHES)
    for step in (6.0, 3.0, 1.5):
        for _ in range(4):
            _, yaw, pitch = best
            near = [(yaw + step, pitch), (yaw - step, pitch), (yaw, min(pitch + step, 85.0)), (yaw, max(pitch - step, -85.0))]
            found = min([best, *((off(*way), *way) for way in near)])
            if found == best:
                break
            best = found
    return {"yaw": float((best[1] + 180) % 360 - 180), "pitch": float(best[2])}


def make(stage, pictures: list, cutouts: list, seed: int, out: Path, minutes: int) -> dict:
    """Runs ReconViaGen on the prepared pictures and writes the splat at ``out``."""
    made, facts = makerlib.make(stage, "ReconViaGen", HERE, pictures, [str(seed)], minutes)
    splat = headlib.moved(made, 1.0, Z_UP, np.zeros(3))
    write_ply(out, splat)
    return {"camera": front(splat, cutouts, facts["turns"]), "splats": len(splat), "gpu_mib": facts.get("gpu_mib")}
