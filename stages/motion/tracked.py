"""The movement of a splat in one small file, motion/tracked.motion, for the page and the exports. numpy only.

    8 bytes   SELMOVE1
    4 bytes   length H of the description, little endian; 12 + H is a multiple of 8
    H bytes   the description: JSON, filled up with spaces
    T*K*8*4   float32: for every frame and node a dual quaternion, turn x y z w, then move x y z w
    N*4*2     uint16: for every splat its four nodes, each as weight + 256 * node; the weights add up to 255

Both tables are what SplatSkinning in Spark keeps in its two textures, so the page copies them as they are.
Like the splat they have y pointing down, and the splats come in the order of finish/splat.ply.

A scene that moves (stages/place/clip.py) has no nodes: K is 0, "moments" is true in the description, and the first of a
splat's four numbers says in which frame it is there, counted from 1, or 0 when it always is.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from rig import Moments, Rig, times

MAGIC = b"SELMOVE1"


def _write(path: Path, about: dict, bones: np.ndarray, joints: np.ndarray) -> None:
    text = json.dumps(about).encode()
    text += b" " * (-(12 + len(text)) % 8)
    part = path.with_name(path.name + ".tmp")
    with open(part, "wb") as fh:
        fh.write(MAGIC + struct.pack("<I", len(text)) + text)
        bones.tofile(fh)
        joints.tofile(fh)
    part.replace(path)


def save_moments(path: Path, moments: Moments, fps: float, size, middle) -> None:
    joints = np.zeros((len(moments.frame), 4), "<u2")
    joints[:, 0] = moments.frame + 1
    about = {"frames": moments.frames, "nodes": 0, "moments": True, "splats": len(joints), "fps": float(fps),
             "size": [round(float(v), 5) for v in size], "middle": [round(float(v), 5) for v in middle], "remade": None}
    _write(path, about, np.zeros(0, "<f4"), joints)


def save(path: Path, rig: Rig, fps: float, size, middle, remade: str | None = None) -> None:
    """``size`` and ``middle``: the box around the whole movement, in the upright axes of splat.json.
    ``remade``: checksum of the re-made frames that belong to it, so that this one file tells whether anything changed."""
    turns = rig.turns / np.linalg.norm(rig.turns, axis=-1, keepdims=True)
    moves = 0.5 * times(np.concatenate([np.zeros_like(rig.shifts[..., :1]), rig.shifts], -1), turns)
    bones = np.concatenate([turns[..., [1, 2, 3, 0]], moves[..., [1, 2, 3, 0]]], -1).astype("<f4")
    joints = np.zeros((len(rig.joints), 4), "<u2")
    joints[:, :rig.joints.shape[1]] = rig.weights.astype("<u2") + 256 * rig.joints.astype("<u2")
    frames, nodes = bones.shape[:2]
    about = {"frames": frames, "nodes": nodes, "splats": len(joints), "fps": float(fps),
             "size": [round(float(v), 5) for v in size], "middle": [round(float(v), 5) for v in middle], "remade": remade}
    _write(path, about, bones, joints)


def load(path: Path) -> tuple[Rig | Moments, dict]:
    data = path.read_bytes()
    if data[:8] != MAGIC:
        raise SystemExit(f"{path.name} is not a movement this studio can read")
    start = 12 + struct.unpack_from("<I", data, 8)[0]
    about = json.loads(data[12:start])
    t, k, n = about["frames"], about["nodes"], about["splats"]
    if len(data) != start + 32 * t * k + 8 * n:
        raise SystemExit(f"{path.name} is damaged")
    if about.get("moments"):
        return Moments(np.frombuffer(data, "<u2", n * 4, start).reshape(n, 4)[:, 0].astype(np.int32) - 1, t), about
    bones = np.frombuffer(data, "<f4", t * k * 8, start).reshape(t, k, 8).astype(np.float64)
    packed = np.frombuffer(data, "<u2", n * 4, start + 32 * t * k).reshape(n, 4)
    turns, moves = bones[..., [3, 0, 1, 2]], bones[..., [7, 4, 5, 6]]
    shifts = 2 * times(moves, turns * np.array([1, -1, -1, -1.0]))[..., 1:]
    return Rig(turns, shifts, (packed >> 8).astype(np.uint8), (packed & 255).astype(np.uint8)), about
