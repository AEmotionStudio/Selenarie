"""The points of the body that 4DAnyone's stick figures are drawn with, taken from GEM-X's body: joints, and for the
nose, ears, toes, heels, elbows and shoulders a few points on its skin.

They sit within some centimetres of those its authors get from another body, and as well on the person in the video.
"""

from __future__ import annotations

import numpy as np

SIDES = (("left", "Left", 1.0), ("right", "Right", -1.0))
JOINTS = {"shoulder": "Arm", "elbow": "ForeArm", "wrist": "Hand", "hip": "Leg", "knee": "Shin", "ankle": "Foot"}
# From the tip of a finger to where it leaves the hand.
FINGERS = {"index": ("IndexEnd", "Index4", "Index3", "Index2"), "middle": ("MiddleEnd", "Middle4", "Middle3", "Middle2"), "ring": ("RingEnd", "Ring4", "Ring3", "Ring2"),
           "pinky": ("PinkyEnd", "Pinky4", "Pinky3", "Pinky2"), "thumb": ("ThumbEnd", "Thumb3", "Thumb3", "Thumb2")}
PARTS = ("tip", "first-joint", "second-joint", "third-joint")
SKIN = 6  # points of the skin for each mark


def furthest(where: np.ndarray, how_far: np.ndarray) -> np.ndarray:
    """The points of the skin in ``where`` that lie furthest out."""
    found = np.flatnonzero(where)
    return found[np.argsort(-how_far[found])[:SKIN]]


def choose(skin: np.ndarray, joints: np.ndarray, names: list[str]) -> dict[str, int | np.ndarray]:
    """For each mark a joint, or points of the skin. The body stands with its arms out, facing z, with y up."""
    x, y, z = skin.T
    at = {name: joints[i] for i, name in enumerate(names)}
    head = at["Head"][1]
    marks: dict[str, int | np.ndarray] = {"neck": names.index("Neck1"), "nose": furthest((abs(x) < 0.012) & (abs(y - head - 0.025) < 0.035), z)}
    for side, joint, way in SIDES:
        out = way * x
        for mark, name in JOINTS.items():
            marks[f"{side}-{mark}"] = names.index(joint + name)
        for finger, places in FINGERS.items():
            for part, name in zip(PARTS, places):
                marks[f"{side}-{finger}-{part}"] = names.index(f"{joint}Hand{name}")
        eye, ankle, elbow, shoulder = (at[joint + n] for n in ("Eye", "Foot", "ForeArm", "Arm"))
        marks[f"{side}-eye"] = np.argsort(np.linalg.norm(skin - eye - [0, 0, 0.012], axis=1))[:SKIN]
        marks[f"{side}-ear"] = furthest((abs(y - head - 0.035) < 0.025) & (abs(z - 0.01) < 0.03), out)
        foot = (y < ankle[1] + 0.004) & (out > 0)
        beside = out - way * ankle[0]
        marks[f"{side}-big-toe-tip"] = furthest(foot & (beside < 0), z)
        marks[f"{side}-small-toe-tip"] = furthest(foot & (beside > 0.02), z + 0.45 * out)
        marks[f"{side}-heel"] = furthest(foot, -z)
        arm = (abs(x - elbow[0]) < 0.012) & (abs(y - elbow[1]) < 0.08)
        marks[f"{side}-olecranon"], marks[f"{side}-cubital-fossa"] = furthest(arm, -z), furthest(arm, z)
        marks[f"{side}-acromion"] = furthest((abs(x - 0.96 * shoulder[0]) < 0.012) & (y > shoulder[1] - 0.04), y)
    return marks


def follow(marks: dict[str, int | np.ndarray], skin: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Where the marks are in each frame: frames, marks, xyz."""
    return np.stack([joints[:, m] if isinstance(m, int) else skin[:, m].mean(axis=1) for m in marks.values()], axis=1)
