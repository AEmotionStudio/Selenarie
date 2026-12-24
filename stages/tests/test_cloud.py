"""The surfaces of a place as coloured points (stages/place/cloud.py), and their way through the stages."""

import json
import sys

import numpy as np
import torch
from conftest import STAGES, load, make_splat, needs_converter

sys.path.insert(0, str(STAGES / "place"))
import cloud  # noqa: E402
import splatlib  # noqa: E402

finish = load("finish")


def test_the_file_has_z_up_and_comes_back_the_same(tmp_path):
    points, colours = np.array([[1.0, 2.0, 3.0], [-4, 5, 6]], np.float32), np.array([[255, 0, 10], [1, 2, 3]], np.uint8)
    splatlib.write_points(tmp_path / "p.ply", points, colours)
    data = (tmp_path / "p.ply").read_bytes()
    head, body = data.split(b"end_header\n", 1)
    assert b"element vertex 2" in head and b"property uchar red" in head and len(body) == 30
    assert np.frombuffer(body[:12], "<f4").tolist() == [1, -3, 2] and tuple(body[12:15]) == (255, 0, 10)
    again = splatlib.read_points(tmp_path / "p.ply")
    assert (again[0] == points).all() and (again[1] == colours).all()


def test_only_surfaces_that_other_pictures_confirm():
    # Two cameras side by side look at a wall three metres away.
    lens = torch.tensor([[50.0, 0, 50], [0, 50, 50], [0, 0, 1]]).expand(2, 3, 3)
    views = torch.eye(4).repeat(2, 1, 1)
    views[1, 0, 3] = -0.5
    far = [torch.full((100, 100), 3.0)] * 2
    points = torch.tensor([[0.0, 0, 3], [0, 0, 3.05], [0, 0, 1.5], [0, 0, 5], [-2.9, 0, 3]])
    count, against = cloud.agreed(points, [1], far, views, lens)
    assert count.tolist() == [1, 1, 0, 0, 0]
    assert against.tolist() == [0, 0, 1, 0, 0]  # in the air before the wall; one behind it, or out of the picture, proves nothing


def test_thinning_keeps_the_shape_and_the_colours():
    chance = torch.Generator().manual_seed(0)
    points = torch.rand(20000, 3, generator=chance)
    points[0] = 1000.0  # one far out
    colours = torch.where(points[:, :1] < 0.5, torch.tensor([[200, 0, 0]]), torch.tensor([[0, 0, 100]])).to(torch.uint8)
    few, shades = cloud.thinned(points, colours, 2000, torch.full((3,), 0.5), 1.0)
    assert 1000 < len(few) <= 2000 and few.max() == 1000
    inner, shades = few[few[:, 0] < 0.4], shades[few[:, 0] < 0.4]
    assert (shades == torch.tensor([200, 0, 0], dtype=torch.uint8)).all() and torch.allclose(inner[:, 1:].mean(0), torch.tensor([0.5, 0.5]), atol=0.05)
    # Twice as far from the middle as counts as near, the cubes are twice as large.
    line = torch.zeros(80000, 3)
    line[:, 0] = torch.linspace(0, 8, 80000)
    spots = cloud.thinned(line, torch.zeros(80000, 3, dtype=torch.uint8), 1000, torch.zeros(3), 2.0)[0][:, 0]
    many = [int(((spots > a) & (spots < b)).sum()) for a, b in ((0, 2), (2, 4), (4, 8))]
    assert 400 < many[0] and abs(many[0] / many[1] - 2) < 0.1 and abs(many[2] / many[1] - 1) < 0.1
    same = cloud.thinned(points, colours, 20000, torch.zeros(3), 1.0)
    assert same[0] is points


@needs_converter
def test_the_points_are_turned_and_cut_with_the_splat(tmp_path, monkeypatch):
    (tmp_path / "place").mkdir()
    (tmp_path / "finish").mkdir()
    world = np.random.default_rng(0).uniform([-1, 0, -1], [1, 2, 1], (400, 3)).astype(np.float32)
    splatlib.write_ply(tmp_path / "place/raw.ply", make_splat(world))
    splatlib.write_points(tmp_path / "place/points.ply", world, np.full((len(world), 3), 9, np.uint8))
    (tmp_path / "place/result.json").write_text(json.dumps({"outputs": {"splat": "place/raw.ply", "points": "place/points.ply"}, "metrics": {"camera": None, "model": None}, "params": {}}))
    half = np.eye(4)
    half[:3, :3] *= 0.4
    half[0, 3] = 1.0  # keeps what is left of the middle
    box = [{"op": "box", "matrix": half.T.ravel().tolist()}]
    (tmp_path / "finish/params.json").write_text(json.dumps({"clean": "off", "turn": 90, "edits": json.dumps(box)}))
    monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(tmp_path)])
    finish.main()
    made = json.loads((tmp_path / "finish/result.json").read_text())["outputs"]
    points, _ = splatlib.read_points(tmp_path / made["points"])
    after = splatlib.read_ply(tmp_path / made["splat"]).points()
    assert 0 < len(points) < len(world) and len(points) == len(after)
    assert np.allclose(np.sort(points, axis=0), np.sort(after, axis=0), atol=1e-3)
