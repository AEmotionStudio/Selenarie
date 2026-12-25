"""A splat that moves: how it looks at any moment, and which moment each picture of a film shows.

Everything here is in the axes of the files, y down, as in motion/tracked.motion. ``load`` reads that file: it returns
the rig and the description with frames, fps, size and middle.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "motion"))
from rig import Moments, Rig, posed, times  # noqa: E402
from splatlib import TO_WORLD, Splat, bounds  # noqa: E402
from tracked import load  # noqa: E402, F401  for the stages

BACK = np.array([1.0, -1.0, -1.0, -1.0])


def pose(rig: Rig, t: float) -> np.ndarray:
    """(K, 8) turn and dual of every node at a moment, counted in frames. Between two frames all eight numbers are blended."""
    t = min(max(float(t), 0.0), len(rig.turns) - 1.0)
    first = int(t)
    pair = []
    for frame in (first, min(first + 1, len(rig.turns) - 1)):
        turns, shifts = rig.turns[frame], rig.shifts[frame]
        pair.append(np.concatenate([turns, 0.5 * times(np.concatenate([np.zeros_like(shifts[:, :1]), shifts], 1), turns)], 1))
    a, b = pair
    share = np.where((a[:, :4] * b[:, :4]).sum(1, keepdims=True) < 0, first - t, t - first)
    both = (1 - (t - first)) * a + share * b
    return both / np.linalg.norm(both[:, :4], axis=1, keepdims=True)


def length_of(rig: Rig | Moments) -> int:
    """How many frames the movement has."""
    return rig.frames if isinstance(rig, Moments) else len(rig.turns)


def at_frame(splat: Splat, rig: Rig | Moments, t: float) -> Splat:
    """The still splat it is at a moment, counted in frames; its splats stay in the same order. Of a scene in which every
    frame has splats of its own, only those that are there then.

    Colour that depends on the view (spherical harmonics above degree 0) is left as it is: it does not turn along.
    The film does turn it, on the graphics card.
    """
    if len(splat) != len(rig.frame if isinstance(rig, Moments) else rig.joints):
        raise SystemExit("the movement belongs to another version of this splat")
    if isinstance(rig, Moments):
        return splat.kept((rig.frame < 0) | (rig.frame == int(np.clip(t, 0, rig.frames - 1))))
    nodes, blend = pose(rig, t), np.zeros((len(splat), 8))
    for joint, share in zip(rig.joints.T, rig.weights.T / 255.0):
        mine = nodes[joint]
        # The short way round, compared with the sum so far, as the viewer does it.
        blend += np.where((blend[:, :4] * mine[:, :4]).sum(1) < 0, -share, share)[:, None] * mine
    blend /= np.linalg.norm(blend[:, :4], axis=1, keepdims=True)
    q, d = blend[:, :4], blend[:, 4:]
    place, spin = [splat.names.index(c) for c in "xyz"], [splat.names.index(f"rot_{i}") for i in range(4)]
    points = splat.rows[:, place].astype(np.float64)
    rows = splat.rows.copy()
    rows[:, place] = points + 2 * np.cross(q[:, 1:], np.cross(q[:, 1:], points) + q[:, :1] * points) + 2 * times(d, q * BACK)[:, 1:]
    rows[:, spin] = times(q, splat.rows[:, spin].astype(np.float64))
    return Splat(splat.names, rows, splat.comments)


def beside(splat: Splat, rig: Rig, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """For a camera that goes along with someone who walks: (frames, 3) where they are, in upright axes, and the size of
    the box around that place that holds them at every moment. The way is smoothed, so that a camera on it does not sway
    with every step, and its height stays the same, so that a jump is still seen as one."""
    from scipy.ndimage import gaussian_filter1d

    points, opacity = splat.points().astype(np.float64) * TO_WORLD, splat.opacity()
    some = np.flatnonzero(opacity >= 0.5)
    some = some if len(some) >= 100 else np.arange(len(points))
    some = some[::max(1, len(some) // 5000)]
    part = Rig(rig.turns, rig.shifts, rig.joints[some], rig.weights[some])
    middles, boxes = [], []
    for t in range(len(rig.turns)):
        there = posed(part, points[some], t)[0] * TO_WORLD
        middles.append(np.median(there, axis=0))
        boxes.append(bounds(there, opacity[some]))
    way, boxes = gaussian_filter1d(np.array(middles), 0.3 * rate, axis=0, mode="nearest"), np.array(boxes)
    low, high = boxes[:, 0, 1].min(), boxes[:, 1, 1].max()
    way[:, 1] = (low + high) / 2
    return way, 2 * np.abs(boxes - way[:, None]).max(axis=(0, 1))


def period(frames: int, rate: float, again: str) -> float:
    """Seconds until the movement is back at its start. ``rate``: its frames per second."""
    return (max(1, 2 * (frames - 1)) if again == "back and forth" else frames) / rate


def whole(seconds: float, length: float) -> float:
    """The whole number of movements nearest to so many seconds, at least one; in seconds."""
    return max(1, round(seconds / length)) * length


def moments(count: int, fps: float, frames: int, rate: float, again: str, shutter: float = 0.0) -> list[list[float]]:
    """For every picture of a film: the frame of the movement at which the shutter opens, its middle, and at which it closes.

    ``shutter``: the part of a picture's time that it is open. Where the movement jumps back to its start, nothing is
    blurred across the jump.
    """
    last = frames - 1
    if not last:
        return [[0.0] * 3] * count
    middle, half = np.arange(count) * rate / fps, shutter / 2 * rate / fps
    span = np.stack([middle - half, middle, middle + half], 1)
    if again == "back and forth":
        # The shutter can be open at the very turn; its ends then lie on the same way, a hair short of the turn.
        way = np.floor(middle / last) * last
        span = np.clip(span, way[:, None], way[:, None] + last)
        return (last - np.abs(np.mod(span, 2 * last) - last)).tolist()
    if again == "start over":
        span -= np.floor(middle / frames)[:, None] * frames
    return np.clip(span, 0, last).tolist()
