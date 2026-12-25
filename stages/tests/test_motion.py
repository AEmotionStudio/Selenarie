"""The splat follows its nodes, the file holds the movement, and an earlier run is used again only where it fits."""

import json
import shutil
import sys
import types
import zipfile

import numpy as np
import pytest
import splatlib
from conftest import STAGES, load, make_splat, needs_converter
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(STAGES / "motion"))
import rig as rigs  # noqa: E402
import tracked  # noqa: E402

FLIP = np.diag([-1.0, -1.0, 1.0])


@pytest.fixture(scope="module")
def motion():
    return load("motion")


def bar(count=6000, seed=0):
    """An upright bar, 1 high."""
    return np.random.default_rng(seed).uniform([-0.1, 0, -0.1], [0.1, 1, 0.1], (count, 3))


def leaning(points, frames=20, nodes=100, degrees=50.0):
    """Nodes on the bar, and how they move when it bends to the side, more towards the top."""
    rest = points[np.linspace(0, len(points) - 1, nodes).astype(int)]
    positions, rotations = np.zeros((frames, nodes, 3)), np.zeros((frames, nodes, 3, 3))
    for t in range(frames):
        turn = Rotation.from_euler("z", (degrees * t / (frames - 1) * rest[:, 1])[:, None], degrees=True).as_matrix()
        rotations[t], positions[t] = turn, np.einsum("kij,kj->ki", turn, rest)
    return positions, rotations


def test_the_rig(tmp_path):
    points = bar()
    positions, rotations = leaning(points)
    made = rigs.bind(points, np.full(len(points), 0.9), positions, rotations)
    assert (made.weights.astype(int).sum(1) == 255).all()
    assert np.abs(rigs.posed(made, points, 0)[0] - points).max() < 1e-9
    turn = Rotation.from_euler("z", (50 * points[:, 1])[:, None], degrees=True).as_matrix()
    ideal = np.einsum("nij,nj->ni", turn, points)
    assert np.percentile(np.linalg.norm(rigs.posed(made, points, 19)[0] - ideal, axis=1), 99) < 0.04
    tracked.save(tmp_path / "a.motion", made, 16, [1, 2, 3], [0, 1, 0], "sum")
    again, about = tracked.load(tmp_path / "a.motion")
    assert (about["frames"], about["nodes"], about["splats"], about["fps"], about["remade"]) == (20, 100, 6000, 16.0, "sum")
    for t in (0, 7, 19):
        assert np.abs(rigs.posed(again, points, t)[0] - rigs.posed(made, points, t)[0]).max() < 1e-6
    cut = (tmp_path / "a.motion").read_bytes()[:-8]
    (tmp_path / "b.motion").write_bytes(cut)
    with pytest.raises(SystemExit, match="damaged"):
        tracked.load(tmp_path / "b.motion")


@pytest.mark.parametrize("degrees, stray", [(80, False), (20, True)])
def test_nothing_hangs_between_a_hand_and_the_leg_it_leaves(degrees, stray):
    """Two bars that touch; one swings away, the other stays. A stray splat far off changes nothing."""
    rng = np.random.default_rng(1)
    leg, arm = (rng.uniform([x, 0, -0.05], [x + 0.1, 1, 0.05], (6000, 3)) for x in (-0.1, 0.0))
    points = np.concatenate([leg, arm, [[3, 1, 0]] * stray]) if stray else np.concatenate([leg, arm])
    nodes = np.concatenate([leg[:40], arm[:40]])
    positions, rotations = np.repeat(nodes[None], 12, 0), np.tile(np.eye(3), (12, 80, 1, 1))
    pivot = np.array([0.05, 1, 0])
    for t in range(12):
        turn = Rotation.from_euler("z", degrees * t / 11, degrees=True).as_matrix()
        rotations[t, 40:], positions[t, 40:] = turn, (nodes[40:] - pivot) @ turn.T + pivot
    made = rigs.bind(points, np.full(len(points), 0.9), positions, rotations)
    there = rigs.posed(made, points, 11)[0]
    swung = (points - pivot) @ rotations[11, 40].T + pivot
    off = np.minimum(np.linalg.norm(there - points, axis=1), np.linalg.norm(there - swung, axis=1))
    low = points[:, 1] < 0.7
    far, few = (0.1, 0.002) if degrees > 40 else (0.05, 0.02)
    assert (off[low] > far).mean() < few, (off[low] > far).mean()


def test_what_twists_stays_in_one_piece():
    """A thick trunk turns its upper part by 90 degrees; its nodes part, but nothing tears."""
    rng = np.random.default_rng(5)
    round_, high = rng.uniform(0, 2 * np.pi, 24000), rng.uniform(0, 1, 24000)
    points = np.column_stack([0.2 * np.cos(round_), high, 0.2 * np.sin(round_)])
    nodes = points[:128]
    share = np.clip((nodes[:, 1] - 0.35) / 0.3, 0, 1)
    rotations = np.stack([Rotation.from_euler("y", 90 * t / 11 * share[:, None], degrees=True).as_matrix() for t in range(12)])
    positions = np.einsum("tkij,kj->tki", rotations, nodes)
    there = rigs.posed(rigs.bind(points, np.full(len(points), 0.9), positions, rotations), points, 11)[0]
    from scipy.spatial import cKDTree

    apart, near = cKDTree(points).query(points, k=7)
    torn = np.linalg.norm(there[near[:, 1:]] - there[:, None], axis=2) - apart[:, 1:]
    assert torn.max() < 0.15, torn.max()


@pytest.mark.parametrize("splats, nodes", [(30, 3), (300, 1), (3000, 256)])
def test_few_splats_and_nodes(splats, nodes):
    points = bar(splats)
    made = rigs.bind(points, np.full(splats, 0.9), *leaning(points, 5, nodes))
    assert (made.weights.astype(int).sum(1) == 255).all()
    assert np.isfinite(rigs.posed(made, points, 4)[0]).all()


def test_the_axes_do_not_matter():
    points = bar()
    positions, rotations = leaning(points)
    opacity = np.full(len(points), 0.9)
    upright = rigs.posed(rigs.bind(points, opacity, positions, rotations), points, 19)[0]
    in_file = rigs.posed(rigs.bind(points @ FLIP, opacity, positions @ FLIP, FLIP @ rotations @ FLIP), points @ FLIP, 19)[0]
    assert np.percentile(np.linalg.norm(in_file @ FLIP - upright, axis=1), 99) < 5e-3


def test_smoothing_keeps_the_first_pose(motion):
    way = np.random.default_rng(0).normal(size=(20, 5, 3))
    smooth = motion.smoothed(way, 0.5)
    assert (smooth[0] == way[0]).all() and np.diff(smooth[1:], axis=0).std() < 0.6 * np.diff(way[1:], axis=0).std()
    assert (motion.smoothed(way, 0) == way).all()


def test_when_an_earlier_run_is_used_again(motion):
    points = bar()
    kept = {"made_from": points.astype(np.float32), "positions": leaning(points)[0]}
    assert motion.still_there(kept, points, whole=True).all()
    less = points[points[:, 1] < 0.8]
    left = motion.still_there(kept, less, whole=False)
    assert 64 <= left.sum() < 100
    assert motion.still_there(kept, less, whole=True) is None  # re-made frames would show what was cut
    assert motion.still_there(kept, points[points[:, 1] < 0.3], whole=False) is None  # too few nodes left
    far = np.array([[3000.0, 5, 5]])
    strays = {**kept, "made_from": np.concatenate([less, far]).astype(np.float32)}
    assert motion.still_there(strays, np.concatenate([points, far]), whole=False) is None  # a stray does not blunt the test
    assert motion.still_there(strays, np.concatenate([less, far + 1e-4]), whole=False) is not None
    assert motion.still_there({**kept, "made_from": less.astype(np.float32)}, points, whole=False) is None  # a cut undone


@needs_converter
def test_the_model_reads_every_kind_of_opacity(tmp_path):
    splat = make_splat(bar(500))
    splat.names[9], splat.rows[:, 9] = "opacity_linear", 0.7
    splatlib.write_ply(tmp_path / "a.ply", splat)
    splatlib.convert("--ply-logit-opacity", tmp_path / "a.ply", "-r", "0,0,180", tmp_path / "b.ply")
    made = splatlib.read_ply(tmp_path / "b.ply")
    assert "opacity" in made.names and np.allclose(made.opacity(), 0.7, atol=1e-4)


@needs_converter
def test_the_stage(motion, tmp_path, monkeypatch):
    """The whole stage with a stand-in for the model: a splat turned, sized and moved after the first run follows the same movement."""
    calls = []

    class Runner:
        def __init__(self, tell):
            self.tell = tell

        def follow(self, asset, frames, seed):
            calls.append("follow")
            splat = splatlib.read_ply(asset)
            points = np.stack([splat.column(c) for c in "xyz"], 1).astype(np.float64)
            assert points[:, 1].mean() > 0.3 and len(list(frames.glob("*.png"))) == 20  # y is up in this file
            self.tell(0.5, "half")
            positions, rotations = leaning(points)
            return {"positions": positions, "rotations": rotations, "identity": np.zeros((2, 3)), "model_from_asset": np.diag([2.0, 2, 2, 1])}

        def remake(self, identity, model_from_asset, positions, rotations, folder):
            calls.append("remake")
            Runner.last = (model_from_asset, positions)
            folder.mkdir()
            for t, places in enumerate(positions):
                file = folder / f"{t}.ply"
                splat = make_splat(places)
                splat.rows[:, :3] = places  # y up, as the model writes them
                splatlib.write_ply(file, splat)
                yield file

        def peak_mib(self):
            return 1

    monkeypatch.setitem(sys.modules, "runner", types.SimpleNamespace(Runner=Runner))
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    monkeypatch.setenv("STUDIO_MIN_FREE_MEMORY_MIB", "0")
    points = bar(3000)
    (tmp_path / "drive").mkdir()
    with zipfile.ZipFile(tmp_path / "drive/frames.zip", "w") as pack:
        for i in range(20):
            pack.writestr(f"{i:04d}.png", b"x")
    (tmp_path / "drive/result.json").write_text(json.dumps({"outputs": {"frames": "drive/frames.zip"}, "metrics": {"fps": 16}}))

    def run(matrix, points=points, **params):
        (tmp_path / "finish").mkdir(exist_ok=True)
        splatlib.write_ply(tmp_path / "finish/splat.ply", make_splat(motion.carried(points, matrix)))
        placed = motion.carried(points, matrix)
        size, middle = np.ptp(placed, axis=0).tolist(), ((placed.min(0) + placed.max(0)) / 2).tolist()
        (tmp_path / "finish/splat.json").write_text(json.dumps({"matrix": matrix.T.ravel().tolist(), "size": size, "middle": middle}))
        (tmp_path / "finish/result.json").write_text(json.dumps({"outputs": {"splat": "finish/splat.ply", "about": "finish/splat.json"}, "metrics": {}}))
        (tmp_path / "params.json").write_text(json.dumps(params))
        monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(tmp_path), "--params", str(tmp_path / "params.json")])
        motion.main()
        result = json.loads((tmp_path / "motion/result.json").read_text())
        made, about = tracked.load(tmp_path / result["outputs"]["tracked"])
        file = motion.carried(points, matrix) @ FLIP
        assert np.abs(rigs.posed(made, file, 0)[0] - file).max() < 1e-5
        return rigs.posed(made, file, 19)[0] @ FLIP, result, about

    first, result, about = run(np.eye(4), smoothing=0.0)
    assert calls == ["follow"] and not result["metrics"]["nodes_reused"] and about["remade"] is None
    assert about["size"][0] > 0.6  # the box holds the whole movement
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = 1.7 * Rotation.from_euler("yx", [70, 20], degrees=True).as_matrix(), [0.3, 0.1, -0.2]
    second, result, _ = run(matrix, smoothing=0.0)
    assert calls == ["follow"] and result["metrics"]["nodes_reused"]
    assert np.percentile(np.linalg.norm(second - motion.carried(first, matrix), axis=1), 99) < 0.02
    _, result, about = run(matrix, smoothing=0.0, remade=True)
    assert calls == ["follow", "remake"] and about["remade"]
    model_from_asset, positions = Runner.last
    assert np.allclose(model_from_asset @ matrix, np.diag([2.0, 2, 2, 1]))
    with zipfile.ZipFile(tmp_path / result["outputs"]["remade"]) as pack:
        assert pack.namelist()[0] == "frame_0001.spz" and len(pack.namelist()) == 20
        (tmp_path / "f.spz").write_bytes(pack.read("frame_0020.spz"))
    splatlib.convert(tmp_path / "f.spz", tmp_path / "f.ply")
    back = splatlib.read_ply(tmp_path / "f.ply").points()
    assert np.abs(np.sort(back, 0) - np.sort(positions[19], 0)).max() < 1e-3
    run(matrix, smoothing=0.0, remade=True)
    assert calls == ["follow", "remake"]
    run(matrix, seed=1)
    assert calls == ["follow", "remake", "follow"] and not (tmp_path / "motion/remade.zip").exists()
    # Re-made frames of a cut splat are not taken for those of the whole one, though the matrix is the same.
    calls.clear()
    less = points[points[:, 1] < 0.8]
    _, _, about = run(matrix, less, seed=2, remade=True)
    (tmp_path / "previous").mkdir()
    shutil.copytree(tmp_path / "motion", tmp_path / "previous/motion")
    run(matrix, seed=2)
    _, _, again = run(matrix, seed=2, remade=True)
    assert calls == ["follow", "remake", "follow", "remake"] and again["remade"] != about["remade"]
    # SPZ is too coarse for a splat of a centimetre.
    _, result, about = run(np.diag([0.01, 0.01, 0.01, 1]), seed=2, remade=True)
    assert "too coarse" in result["metrics"]["warning"] and "remade" not in result["outputs"] and about["remade"] is None
