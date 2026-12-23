"""A person follows the turns of joints: on a figure of sticks, whose every place is known."""

import json
import sys

import numpy as np
import pytest
import splatlib
from conftest import STAGES, load, make_splat
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(STAGES / "motion"))
import rig as rigs  # noqa: E402
import skeleton  # noqa: E402
import tracked  # noqa: E402

FLIP = np.diag([-1.0, -1.0, 1.0])
# SMPL-X: hips, spine, legs, neck, collars, head, arms; then jaw, eyes and fifteen joints for each hand.
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15]
                   + [20 if i % 3 == 0 else 24 + i for i in range(15)] + [21 if i % 3 == 0 else 39 + i for i in range(15)])
PLACES = {0: (0, 1, 0), 1: (.1, .95, 0), 2: (-.1, .95, 0), 3: (0, 1.1, 0), 4: (.1, .5, 0), 5: (-.1, .5, 0), 6: (0, 1.2, 0), 7: (.1, .1, 0), 8: (-.1, .1, 0),
          9: (0, 1.3, 0), 10: (.1, .05, .1), 11: (-.1, .05, .1), 12: (0, 1.5, 0), 13: (.05, 1.45, 0), 14: (-.05, 1.45, 0), 15: (0, 1.6, 0),
          16: (.2, 1.45, 0), 17: (-.2, 1.45, 0), 18: (.45, 1.45, 0), 19: (-.45, 1.45, 0), 20: (.7, 1.45, 0), 21: (-.7, 1.45, 0), 22: (0, 1.6, .05), 23: (.03, 1.65, .05), 24: (-.03, 1.65, .05)}


def figure():
    """Joints in a T-pose, and a cloud of points around each that hangs on it alone. The person stands with lowered arms."""
    joints = np.zeros((55, 3))
    for j, place in PLACES.items():
        joints[j] = place
    for hand, side, wrist in ((25, 1, 20), (40, -1, 21)):
        for i in range(15):
            joints[hand + i] = joints[wrist] + [side * (.08 + .03 * (i % 3)), 0, .04 - .02 * (i // 3)]
    stance = np.zeros((55, 3))
    stance[16], stance[17] = [0, 0, -1.2], [0, 0, 1.2]
    stands = skeleton.in_world(skeleton.matrices(stance)[None], PARENTS)
    there = skeleton.places(joints, PARENTS, stands, joints[:1])[0]
    nodes = np.repeat(np.arange(55), 100)
    points = there[nodes] + np.random.default_rng(0).normal(0, .01, (5500, 3))
    shares = np.zeros((5500, 4), np.uint8)
    shares[:, 0] = 255
    ties = np.zeros((5500, 4), np.uint8)
    ties[:, 0] = nodes
    return {"joints": joints, "parents": PARENTS, "stance": stance, "nodes": ties, "shares": shares, "points": points}


def clip_of(bones, frames=30, scale=1.0, way=(0, 0, 0)):
    """The left knee bends; the hips go some way. Made on a figure of another size."""
    rest = bones["joints"][:22] * scale
    world = np.tile(np.eye(3), (frames, 22, 1, 1))
    bend = Rotation.from_euler("x", np.linspace(0, 80, frames)[:, None], degrees=True).as_matrix()
    for j in (4, 7, 10):
        world[:, j] = bend
    at = np.repeat(rest[None], frames, 0) + np.linspace(0, 1, frames)[:, None, None] * np.array(way) * scale
    return {"world": world, "at": at, "rest": rest, "sole": np.float64(rest[[7, 8, 10, 11], 1].min())}


def middles(rig, points, frame):
    placed = rigs.posed(rig, points @ FLIP, frame)[0] @ FLIP
    return np.array([placed[i * 100:(i + 1) * 100].mean(0) for i in range(55)])


@pytest.mark.parametrize("scale", [1.0, 1.8])
def test_the_clip_is_carried_over(scale):
    bones = figure()
    clip, joints = clip_of(bones, scale=scale, way=(0, 0, 1)), bones["joints"]
    rig = skeleton.rig_for(bones, clip, bones["points"], np.full(5500, .9), np.eye(4), True, 30)
    first, last = middles(rig, bones["points"], 0), middles(rig, bones["points"], 29)
    assert np.abs(first[:22] - joints[:22]).max() < .02, "the clip starts in a T-pose, whatever the person stands like"
    turn = Rotation.from_euler("x", 80, degrees=True).as_matrix()
    assert np.abs(last[7] - (joints[4] + turn @ (joints[7] - joints[4]) + [0, 0, 1])).max() < .02, "as far as legs of this length go"
    assert np.abs(last[8] - joints[8] - [0, 0, 1]).max() < .02
    held = skeleton.rig_for(bones, clip, bones["points"], np.full(5500, .9), np.eye(4), False, 30)
    assert np.abs(middles(held, bones["points"], 29)[0] - joints[0]).max() < .02, "on the spot"


def test_fingers_and_the_ground():
    bones = figure()
    clip = clip_of(bones)
    clip["fingers"] = np.tile(Rotation.from_euler("z", -90, degrees=True).as_matrix(), (30, 30, 1, 1))
    clip["fingers_rest"] = bones["joints"][25:]
    clip["at"][:, :, 1] -= .3  # a clip that sank into its floor
    rig = skeleton.rig_for(bones, clip, bones["points"], np.full(5500, .9), np.eye(4), True, 30)
    got = middles(rig, bones["points"], 5)
    assert np.abs((got[26] - got[25]) - [0, -.03, 0]).max() < .01, "the left index finger points down"
    assert abs(got[11, 1] - bones["joints"][11, 1]) < .02, "the standing foot is on the ground"


def test_a_clip_starts_facing_the_viewer():
    bones = figure()
    clip = clip_of(bones, way=(0, 0, 1))
    turn = Rotation.from_euler("y", 130, degrees=True).as_matrix()
    turned = {**clip, "world": turn @ clip["world"], "at": clip["at"] @ turn.T}
    plain, back = (skeleton.rig_for(bones, c, bones["points"], np.full(5500, .9), np.eye(4), True, 30) for c in (clip, turned))
    assert np.abs(middles(plain, bones["points"], 29) - middles(back, bones["points"], 29)).max() < 1e-5


def test_another_splat_is_refused():
    bones = figure()
    with pytest.raises(SystemExit, match="another version"):
        skeleton.rig_for(bones, clip_of(bones), bones["points"] + .5, np.full(5500, .9), np.eye(4), True, 30)


def test_the_stage(tmp_path, monkeypatch):
    """A finished splat that was turned, sized, moved and cut follows the same movement."""
    motion, bones = load("motion"), figure()
    for name in ("finish", "splat", "drive"):
        (tmp_path / name).mkdir()
    np.savez(tmp_path / "drive/moves.npz", **clip_of(bones))
    np.savez(tmp_path / "splat/skeleton.npz", **{k: v for k, v in bones.items() if k != "points"})
    splatlib.write_ply(tmp_path / "splat/raw.ply", make_splat(bones["points"]))
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = 1.7 * Rotation.from_euler("y", 70, degrees=True).as_matrix(), [.3, .1, -.2]
    results = []
    for m, kept in ((np.eye(4), np.arange(5500)), (matrix, np.arange(5500)[::2])):
        placed = motion.carried(bones["points"][kept], m)
        splatlib.write_ply(tmp_path / "finish/splat.ply", make_splat(placed))
        (tmp_path / "finish/splat.json").write_text(json.dumps({"matrix": m.T.ravel().tolist()}))
        for name, outputs, metrics in (("finish", {"splat": "finish/splat.ply", "about": "finish/splat.json"}, {}),
                                       ("splat", {"splat": "splat/raw.ply", "skeleton": "splat/skeleton.npz"}, {}), ("drive", {"moves": "drive/moves.npz"}, {"fps": 30, "follow": "skeleton"})):
            (tmp_path / name / "result.json").write_text(json.dumps({"outputs": outputs, "metrics": metrics}))
        (tmp_path / "params.json").write_text(json.dumps({"follow": "skeleton"}))
        monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(tmp_path), "--params", str(tmp_path / "params.json")])
        motion.main()
        made, about = tracked.load(tmp_path / "motion/tracked.motion")
        assert (about["frames"], about["nodes"], about["splats"]) == (30, 55, len(kept))
        results.append(rigs.posed(made, placed @ FLIP, 29)[0] @ FLIP)
    assert np.abs(results[1] - motion.carried(results[0][::2], matrix)).max() < 2e-3
