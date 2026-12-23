"""People who follow a skeleton: from the turns of 55 joints to the nodes and weights in motion/tracked.motion.

LHM++ builds a person on SMPL-X's skeleton. stages/people/maker.py writes down its joints and each splat's weights, so
nothing has to be guessed here. numpy and scipy only; everything in the upright axes of the unfinished splat.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

BODY = 22  # of the 55 joints; after them the jaw, the eyes and fifteen for each hand


def matrices(turns: np.ndarray) -> np.ndarray:
    """(..., 3, 3) of turns written as axis times angle."""
    return Rotation.from_rotvec(turns.reshape(-1, 3)).as_matrix().reshape(*turns.shape[:-1], 3, 3)


def in_world(local: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """(T, J, 3, 3) how far each joint has turned in all, from how far it has turned against the one above it."""
    out = local.copy()
    for j in range(1, len(parents)):
        out[:, j] = out[:, parents[j]] @ local[:, j]
    return out


def places(joints: np.ndarray, parents: np.ndarray, world: np.ndarray, root: np.ndarray) -> np.ndarray:
    """(T, J, 3) where the joints are; ``root`` (T, 3) is where the hips are."""
    out = np.zeros((len(world), len(joints), 3))
    out[:, 0] = root
    for j in range(1, len(parents)):
        out[:, j] = out[:, parents[j]] + world[:, parents[j]] @ (joints[j] - joints[parents[j]])
    return out


def moves(skeleton: dict, world: np.ndarray, root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, J, 3, 3) and (T, J, 3): what each joint does to a point of the splat as it stands."""
    joints, parents = skeleton["joints"].astype(np.float64), skeleton["parents"]
    stands = in_world(matrices(skeleton["stance"].astype(np.float64))[None], parents)
    there = places(joints, parents, stands, joints[:1])
    turns = world @ np.swapaxes(stands, -1, -2)
    return turns, places(joints, parents, world, root) - np.einsum("tjab,jb->tja", turns, there[0])


# The bones whose direction is matched between two T-poses: the joint that carries each and the joint at its end.
LIMBS = {1: 4, 2: 5, 4: 7, 5: 8, 16: 18, 17: 19, 18: 20, 19: 21}
SOLES = (7, 8, 10, 11)  # ankles and the balls of the feet


def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest turn that takes direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    way, cos = np.cross(a, b), float(np.clip(a @ b, -1, 1))
    size = np.linalg.norm(way)
    return np.eye(3) if size < 1e-9 else Rotation.from_rotvec(way / size * np.arctan2(size, cos)).as_matrix()


def facing_front(clip: dict) -> dict:
    """The clip turned about the upright so that it starts facing the viewer, as the splat does. A video has no front."""
    ahead = clip["world"][0, 0].astype(np.float64) @ [0, 0, 1]
    if np.hypot(ahead[0], ahead[2]) < 0.3:  # lying down
        return clip
    turn = Rotation.from_euler("y", -np.arctan2(ahead[0], ahead[2])).as_matrix()
    return {**clip, "at": clip["at"] @ turn.T, **{k: turn @ clip[k] for k in ("world", "fingers") if k in clip}}


def carried_over(skeleton: dict, clip: dict) -> tuple[np.ndarray, np.ndarray]:
    """A clip made on another skeleton (see stages/body/kimodo_motion.py) on this one: the turns of all joints and the way of the hips.

    Limbs point where the clip's do. The hips travel as far as legs of this length take them, and the lowest foot of
    the clip's T-pose and of this one stand on the same ground.
    """
    joints, parents = skeleton["joints"].astype(np.float64), skeleton["parents"]
    rest, made = clip["rest"].astype(np.float64), clip["world"].astype(np.float64)
    world = np.repeat(np.eye(3)[None, None], len(made), 0).repeat(len(joints), 1)
    world[:, :BODY] = made
    for j, end in LIMBS.items():
        world[:, j] = made[:, j] @ between(joints[end] - joints[j], rest[end] - rest[j])
    stands = in_world(matrices(skeleton["stance"].astype(np.float64))[None], parents)[0]
    for j in range(BODY, len(joints)):  # face and fingers stay as they are against the joint above them
        world[:, j] = world[:, parents[j]] @ (stands[parents[j]].T @ stands[j])
    legs = [sum(np.linalg.norm(p[a] - p[b]) for a, b in ((1, 4), (4, 7), (2, 5), (5, 8))) for p in (joints, rest)]
    root = clip["at"][:, 0].astype(np.float64) * legs[0] / legs[1]
    root[:, [0, 2]] -= root[0, [0, 2]]
    ground = joints[list(SOLES), 1].min() - (rest[list(SOLES), 1].min() - float(clip["sole"])) * legs[0] / legs[1]
    root[:, 1] += ground
    root[:, [0, 2]] += joints[0, [0, 2]]
    return world, root


FINGERS = tuple(range(25, 55))  # of the 55 joints, in the order of a clip's own: index, middle, little, ring finger and thumb, first left


def with_fingers(skeleton: dict, clip: dict, world: np.ndarray) -> np.ndarray:
    """The turns with the clip's fingers, when it has any. Each finger bone points where the clip's does."""
    if "fingers" not in clip:
        return world
    joints, rest, world = skeleton["joints"].astype(np.float64), clip["fingers_rest"].astype(np.float64), world.copy()
    for i, j in enumerate(FINGERS):
        a, b = (i, i + 1) if i % 3 < 2 else (i - 1, i)  # the last bone goes on as the one before it
        fit = between(joints[FINGERS[b]] - joints[FINGERS[a]], rest[b] - rest[a])
        world[:, j] = clip["fingers"][:, i].astype(np.float64) @ fit
    return world


def on_the_spot(root: np.ndarray, fps: float) -> np.ndarray:
    """The way of the hips without where it leads: swaying and jumping stay."""
    from scipy.ndimage import gaussian_filter1d

    out = root.copy()
    line = np.linspace(0, 1, len(root))[:, None] * (root[-1] - root[0]) + root[0]
    off = root - line  # without its straight part, the ends are not drawn towards the middle
    out[:, [0, 2]] = (off - gaussian_filter1d(off, fps, axis=0, mode="nearest") + root[0])[:, [0, 2]]
    return out


def grounded(turns: np.ndarray, shifts: np.ndarray, nodes: np.ndarray, shares: np.ndarray, points: np.ndarray, solid: np.ndarray) -> float:
    """How far up the movement has to go so that the soles stand where they stand in the splat.

    The soles are measured on the splat itself: shoes are thicker than feet. Most movements stand on the ground most of
    the time; the lower tenth of what the lowest point does is taken as standing.
    """
    from rig import Rig, posed, quaternions

    feet = np.flatnonzero(solid & np.isin(nodes[:, 0], SOLES))
    if len(feet) < 50:
        return 0.0
    feet = feet[np.argsort(points[feet, 1])[:max(50, len(feet) // 3)]]  # their lower part
    part = Rig(quaternions(turns), shifts, nodes[feet], shares[feet])
    low = [np.percentile(posed(part, points[feet], t)[0][:, 1], 2) for t in range(len(turns))]
    return float(np.percentile(points[feet, 1], 2) - np.percentile(low, 10))


def same_splats(made: np.ndarray, today: np.ndarray) -> np.ndarray:
    """Which splat of the unfinished splat each of today's is, both in unfinished axes; some may have been cut away."""
    from scipy.spatial import cKDTree

    apart, which = cKDTree(made.astype(np.float64)).query(today, workers=-1)
    if np.percentile(apart, 99) > 1e-3:
        raise SystemExit("motion: the skeleton belongs to another version of this splat; run the job again from Splat")
    return which


def in_file(turns: np.ndarray, shifts: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turns and shifts of nodes, from the upright axes of the unfinished splat to those of the finished file.

    ``matrix`` puts the unfinished splat where it is today.
    """
    from rig import quaternions, steady

    size = np.linalg.norm(matrix[:3, 0])
    turn, move = matrix[:3, :3] / size, matrix[:3, 3]
    turns = turn @ turns @ turn.T
    shifts = move - np.einsum("tjab,b->tja", turns, move) + size * shifts @ turn.T
    flip = np.diag([-1.0, -1.0, 1.0])
    return steady(quaternions(flip @ turns @ flip)), shifts @ flip


def rig_for(skeleton: dict, clip: dict, points: np.ndarray, opacity: np.ndarray, matrix: np.ndarray, travels: bool, fps: float):
    """The nodes and weights for the finished splat.

    ``points``: its centres in unfinished axes; ``matrix`` puts those where the splat is today. The skeleton's own
    points tell which splat is which, for some may have been cut away.
    """
    from rig import INFLUENCES, Rig

    which = same_splats(skeleton["points"], points)
    nodes, shares = skeleton["nodes"][which].astype(np.int64), skeleton["shares"][which].astype(np.uint8)
    clip = facing_front(clip)
    world, root = carried_over(skeleton, clip)
    if not travels:
        root = on_the_spot(root, fps)
    turns, shifts = moves(skeleton, with_fingers(skeleton, clip, world), root)
    shifts[..., 1] += grounded(turns, shifts, nodes, shares, points, opacity > 0.1)
    assert nodes.shape[1] == INFLUENCES
    return Rig(*in_file(turns, shifts, matrix), nodes.astype(np.uint8), shares)
