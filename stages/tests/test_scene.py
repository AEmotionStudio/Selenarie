"""A scene that moves: made from a short video, with splats of its own for every frame beside those that are always there."""

import gzip
import base64
import json
import re
import sys
import zipfile

import numpy as np
import pytest
from conftest import STAGES, load, make_splat, needs_converter
from PIL import Image
from test_film import needs_card, picture
from test_splats import run

import movelib
import splatlib

sys.path.insert(0, str(STAGES / "place"))
import clip  # noqa: E402

motion, export, render, finish = load("motion"), load("export"), load("render"), load("finish")
from rig import Moments  # noqa: E402
import tracked  # noqa: E402

FRAMES = 4
WAY = [{"position": [0.1 * i, 1.5, 0], "target": [0.1 * i, 1.0, -4], "fov": 40} for i in range(3)]


def scene(tmp_path, cut=False):
    """A wall of splats and one ball per frame that goes from left to right, through finish and motion."""
    rng = np.random.default_rng(4)
    wall = np.column_stack([rng.uniform(-2, 2, 400), rng.uniform(0, 2, 400), np.full(400, -5.0)])
    balls = [rng.normal([t - 1.5, 1, -4], 0.05, (50, 3)) for t in range(FRAMES)]
    points = np.concatenate([wall, *balls])
    frame = np.repeat([-1, *range(FRAMES)], [400, *[50] * FRAMES]).astype(np.int32)
    splat = make_splat(points)
    splat.rows[:, 10:13] = -3
    splat.rows[:, 6:9] = np.where(frame[:, None] < 0, [-1.5, -1.5, 1.5], [1.7, -1.5, -1.5])
    (tmp_path / "place").mkdir()
    splatlib.write_ply(tmp_path / "place/raw.ply", splat)
    np.savez_compressed(tmp_path / "place/moments.npz", frame=frame, frames=FRAMES, fps=8.0)
    (tmp_path / "place/path.json").write_text(json.dumps(WAY))
    (tmp_path / "place/result.json").write_text(json.dumps({"outputs": {"splat": "place/raw.ply", "path": "place/path.json", "moments": "place/moments.npz"}, "metrics": {"camera": None, "model": "neoverse"}}))
    edits = json.dumps([{"op": "box", "matrix": np.diag([1 / 1.2, 1 / 9, 1 / 9, 1]).flatten().tolist()}]) if cut else ""
    run(finish, tmp_path, "finish", {"edits": edits})
    run(motion, tmp_path, "motion", {"follow": "moments"})
    return splat, frame


def test_sizes_fit_the_card():
    for shape in ((1920, 1080), (1080, 1920), (640, 640), (4000, 500)):
        for side in clip.SIDES.values():
            wide, high = clip.size_for(*shape, side)
            assert wide % clip.CELL == high % clip.CELL == 0 and max(wide, high) <= side + clip.CELL
        assert clip.side_for(*shape, 784, 8) == 784
        side = clip.side_for(*shape, 784, 120)
        assert clip.SIDES["draft"] <= side <= 784 and (side == clip.SIDES["draft"] or clip.longest(*clip.size_for(*shape, side)) >= 120)


def test_a_film_has_the_shape_of_its_clip(tmp_path):
    for size, shape in (((1920, 1080), "wide"), ((1080, 1920), "tall"), ((500, 480), "square")):
        Image.new("RGB", size).save(tmp_path / "first.jpg")
        assert render.shape_of(tmp_path / "first.jpg") == shape


def test_frames_are_read_no_more_than_fit(tmp_path, monkeypatch):
    files = []
    for i in range(12):
        files.append(tmp_path / f"{i:02d}.png")
        Image.new("RGB", (320, 180), (i, 0, 0)).save(files[-1])
    assert clip.read(files, 448).shape == (12, 252, 448, 3)
    monkeypatch.setattr(clip, "longest", lambda *_: 9)
    assert len(clip.read(files, 448)) == 9


def test_fewer_splats_go_where_there_is_detail():
    torch = pytest.importorskip("torch")
    pictures = torch.zeros(1, 3, 40, 80)
    pictures[..., 40:] = (torch.arange(40) % 2).float()
    details = clip.detail(pictures)[0]
    assert details[:, :36].max() == 0 and details[:, 44:].min() > 0.3
    chance = clip.chances(details.flatten(), 1000).reshape(40, 80)
    assert abs(float(chance.sum()) - 1000) < 20 and chance[:, 44:].min() > 5 * chance[:, :36].max() > 0
    assert (clip.chances(details.flatten(), 5000) == 1).all()
    splats = {"means": torch.zeros(3200, 3), "scales": torch.ones(3200, 3), "foot": torch.ones(3200)}
    fewer = clip.thinned(splats, torch.full((3200,), 0.25))
    assert 600 < len(fewer["means"]) < 1000 and torch.allclose(fewer["scales"], torch.tensor(2.0))


def test_the_way_follows_the_camera_and_ends_where_it_ended():
    views = np.tile(np.eye(4), (40, 1, 1))
    views[:, 2, 3] = -np.linspace(0, 2, 40)  # forwards
    lenses = np.tile(np.array([[500.0, 0, 280], [0, 500, 160], [0, 0, 1]]), (40, 1, 1))
    turn = np.diag([1.0, -1, -1, 1])
    way = clip.path(views, lenses, (320, 560), np.full((320, 560), 4.0), turn)
    assert len(way) == 24 and np.allclose(way[0]["position"], 0, atol=1e-3) and np.allclose(way[-1]["position"], [0, 0, -2], atol=1e-3)
    aside = max(abs(key["position"][0]) for key in way)
    assert 0.8 * clip.SWAY * 4 < aside <= clip.SWAY * 4 + 1e-3
    assert all(key["target"][2] < key["position"][2] for key in way) and 20 <= way[0]["fov"] <= 40


def test_which_splats_are_there_at_a_moment(tmp_path):
    splat, frame = scene(tmp_path)
    rig, about = tracked.load(tmp_path / "motion/tracked.motion")
    assert isinstance(rig, Moments) and np.array_equal(rig.frame, frame) and movelib.length_of(rig) == FRAMES
    assert about["moments"] and about["fps"] == 8 and about["nodes"] == 0
    for t in range(FRAMES):
        there = movelib.at_frame(splatlib.read_ply(tmp_path / "finish/splat.ply"), rig, t)
        assert len(there) == 450 and np.allclose(there.points()[400:], splat.points()[frame == t], atol=1e-5)
    result = json.loads((tmp_path / "motion/result.json").read_text())
    assert result["metrics"]["follow"] == "moments" and result["metrics"]["seconds"] == 0.5


def test_a_cut_keeps_every_splat_in_its_moment(tmp_path):
    scene(tmp_path, cut=True)
    left = splatlib.read_ply(tmp_path / "finish/splat.ply")
    rig, _ = tracked.load(tmp_path / "motion/tracked.motion")
    assert 100 <= len(left) < 600 and len(left) == len(rig.frame)
    for t in (1, 2):  # the two that were inside
        assert (rig.frame == t).sum() == 50 and np.allclose(left.points()[rig.frame == t].mean(0)[0], t - 1.5, atol=0.05)
    assert not (rig.frame == 0).any() and not (rig.frame == 3).any()


@needs_card
def test_the_film_shows_each_moment_alone(tmp_path):
    scene(tmp_path)
    run(render, tmp_path, "render", {"move": "walk", "resolution": 540, "shape": "wide", "format": "png", "fps": 24})
    made = json.loads((tmp_path / "render/result.json").read_text())
    assert made["metrics"]["frames"] == 12  # once through, however long was asked for
    with zipfile.ZipFile(tmp_path / "render/frames.zip") as bundle:
        bundle.extractall(tmp_path / "out")
    middles = []
    for name in sorted((tmp_path / "out").iterdir()):
        rows = picture(name)
        red = (rows[..., 0] > 150) & (rows[..., 2] < 100)
        assert red.any() and np.ptp(np.nonzero(red)[1]) < 200  # one ball, not four
        middles.append(np.nonzero(red)[1].mean())
    steps = np.diff(middles)
    assert (np.abs(steps[2::3]) > 60).all() and np.abs(np.delete(steps, [2, 5, 8])).max() < 60


@needs_converter
def test_the_exports_of_a_scene(tmp_path, monkeypatch):
    scene(tmp_path)
    (tmp_path / "export").mkdir()
    (tmp_path / "job.json").write_text('{"name": "Street"}')
    (tmp_path / "player.js").write_text("1")
    monkeypatch.setattr(export, "PLAYER", tmp_path / "player.js")
    run(export, tmp_path, "export", {**{key: False for key in export.FILES}, "spz": True, "moving_page": True, "sequence": "ply"})
    result = json.loads((tmp_path / "export/result.json").read_text())
    assert result["metrics"]["warning"] is None and not (tmp_path / "export/_first.ply").exists()
    splatlib.convert(tmp_path / "export/splat.spz", tmp_path / "still.ply")
    assert len(splatlib.read_ply(tmp_path / "still.ply")) == 450  # as it begins, not all moments at once
    text = (tmp_path / "export/moving.html").read_text()
    held = lambda name: re.search(rf'id="{name}">(.*?)</script>', text, re.S)[1]  # noqa: E731
    assert json.loads(held("way")) == json.loads((tmp_path / "finish/splat.json").read_text())["path"]
    assert gzip.decompress(base64.b64decode(held("motion"))) == (tmp_path / "motion/tracked.motion").read_bytes()
    assert "Made with NeoVerse<" in text and "for non-commercial use" not in text
    with zipfile.ZipFile(tmp_path / "export/sequence.zip") as bundle:
        about = bundle.read("about.txt").decode()
        bundle.extractall(tmp_path / "out")
    print(about)
    assert "differs from file to file" in about and "order in every file" not in about and "non-commercial" not in about
    assert [len(splatlib.read_ply(f)) for f in sorted((tmp_path / "out/splat").iterdir())] == [450] * FRAMES
