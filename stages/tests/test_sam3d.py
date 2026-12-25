import json

import numpy as np
from conftest import load, make_splat
from PIL import Image
from test_recon import axes_of, block, photo

import headlib
import samlib
import splatlib

splat = load("splat")
LYING = np.diag([-1.0, -1.0, 1.0])


def cut_out():
    cut = Image.new("RGBA", (100, 200), (10, 200, 10, 0))  # the green lawn is still there behind the see-through parts
    cut.paste((200, 30, 30, 255), (30, 20, 70, 180))
    return cut


def test_the_model_sees_the_whole_photo():
    seen = samlib.shown(cut_out(), own_transparency=False)
    assert seen.getpixel((2, 2)) == (10, 200, 10, 0) and seen.getpixel((50, 100)) == (200, 30, 30, 255)
    seen = samlib.shown(cut_out(), own_transparency=True)  # nobody knows what this file has there
    assert seen.getpixel((2, 2)) == (225, 225, 225, 0) and seen.getpixel((50, 100)) == (200, 30, 30, 255)
    assert max(samlib.shown(cut_out().resize((3000, 6000)), False).size) == samlib.SIDE
    assert samlib.shown(Image.new("RGBA", (50, 50)), False) is None


def pose_of(camera, over):
    """What the model tells when the photo was taken from ``camera``, in its own axes, with ``over`` up."""
    camera, over = np.array(camera, dtype=float), np.array(over, dtype=float)
    ahead = -camera / np.linalg.norm(camera)
    over = over - (over @ ahead) * ahead
    over /= np.linalg.norm(over)
    turn = np.stack([np.cross(over, ahead), over, ahead], axis=1)
    return {"turn": turn.tolist(), "shift": (-2.0 * camera @ turn).tolist(), "scale": 2.0}


def test_it_stands_and_faces_the_photo():
    # The camera is at +x in the model's axes, a little above: +x has to come to the front, z up.
    turn = samlib.upright(pose_of([3, 0, 0.5], [0, 0, 1])) @ LYING
    assert np.allclose(turn @ [1, 0, 0], [0, 0, 1], atol=1e-9) and np.allclose(turn @ [0, 0, 1], [0, 1, 0], atol=1e-9)
    assert np.isclose(np.linalg.det(turn), 1)
    # Lying on its side: for the photo, up is -y.
    turn = samlib.upright(pose_of([0, 0, -3], [0, -1, 0])) @ LYING
    assert np.allclose(turn @ [0, -1, 0], [0, 1, 0], atol=1e-9) and np.allclose(turn @ [0, 0, -1], [0, 0, 1], atol=1e-9)
    # Seen steeply from above it stands too, with its front at the lower edge of the photo.
    turn = samlib.upright(pose_of([0, 0.5, 3], [-1, 0, 0.1])) @ LYING
    assert np.allclose(turn @ [0, 0, 1], [0, 1, 0], atol=1e-9) and (turn @ [1, 0, 0])[2] > 0.99
    # From right above there is a front all the same.
    assert np.isclose(np.linalg.det(samlib.upright(pose_of([0, 0, 3], [0, 1, 1e-6])) @ LYING), 1)


def test_white_fur_in_a_dark_photo_does_not_burn_out():
    rng = np.random.default_rng(3)
    dark, white = rng.uniform(0.02, 0.12, (9700, 1)), rng.uniform(0.6, 0.8, (300, 1))
    want = np.concatenate([dark, white]) * [1, 0.95, 0.9]
    have = np.concatenate([dark / 2.5, white * 0.8]) * [1, 0.95, 0.9]
    gain, *rest = samlib.tone(have, want)
    done = samlib.toned(have, gain, *rest)
    assert gain > 1.5 and np.median(done[:9700]) > 1.5 * np.median(have[:9700])
    assert done[9700:].max() < 0.85 and np.ptp(done[9700:] @ samlib.LIGHT) > 0.05  # not one white patch
    # What is light already stays as it is.
    assert np.allclose(samlib.toned(want, 1.0, 1.0, 1.0, 0.5, 0.8)[9700:], want[9700:])


def test_a_dark_splat_gets_the_light_of_the_photo():
    made = block()
    rng = np.random.default_rng(2)
    shade = rng.uniform(0.3, 1.0, len(made.rows))
    bright = headlib.colours(made) * 0.8 * shade[:, None] + 0.05
    at = [made.names.index(f"f_dc_{i}") for i in range(3)]
    made.rows[:, at] = (bright - 0.5) / headlib.SH0
    picture = photo(made, axes_of(0, 5))
    dark = splatlib.Splat(made.names, made.rows.copy(), made.comments)
    dark.rows[:, at] = (bright * 0.55 - 0.5) / headlib.SH0
    fixed, curve = samlib.like_the_photo(dark, picture, {"yaw": 0.0, "pitch": 5.0})
    assert abs(headlib.colours(fixed).mean() / bright.mean() - 1) < 0.15 and curve["gain"] > 1.4
    same, _ = samlib.like_the_photo(made, picture, {"yaw": 0.0, "pitch": 5.0})
    assert abs(headlib.colours(same).mean() / bright.mean() - 1) < 0.1


def test_one_photo_makes_one_splat(tmp_path, monkeypatch):
    home = tmp_path / "sam3d"
    (home / ".venv/bin").mkdir(parents=True)
    note = json.dumps({"step": "made", "fraction": 0.9, "message": "m", "gpu_mib": 7, "pose": pose_of([0, -3, 0], [0, 0, 1])})
    python = home / ".venv/bin/python"
    python.write_text(f"#!/bin/sh\necho \"$@\" > '{tmp_path}/given'\ncp '{tmp_path}/made.ply' \"$2\"\necho '@@{note}'\n")
    python.chmod(0o755)
    monkeypatch.setattr(samlib, "HERE", home)
    monkeypatch.setattr(samlib.reconlib, "front", lambda *a: {"yaw": 1.23456, "pitch": 3.0})
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    made = tmp_path / "job/cutout"
    made.mkdir(parents=True)
    cut_out().save(made / "cutout.png")
    cut_out().save(made / "view-2.png")
    (made / "result.json").write_text(json.dumps({"outputs": {"cutout": "cutout/cutout.png"}, "metrics": {"own_transparency": False, "views": ["cutout/view-2.png"]}}))
    (tmp_path / "job/splat").mkdir()
    (tmp_path / "job/splat/params.json").write_text(json.dumps({"model": "sam3d", "seed": 9, "photo_colours": False}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path / "job")])
    splatlib.write_ply(tmp_path / "made.ply", make_splat([[0, 0, 1.0], [0, 0, 0]]))  # one above the other, z up
    splat.main()
    given = (tmp_path / "given").read_text().split()
    assert given[-2] == "9" and given[-1].endswith("/0.png")
    metrics = json.loads((tmp_path / "job/splat/result.json").read_text())["metrics"]
    assert metrics == {"model": "sam3d", "camera": {"yaw": 1.2346, "pitch": 3.0}, "splats": 2, "colours": None, "gpu_mib": 7, "warning": splat.ONE_PHOTO}
    points = splatlib.read_ply(tmp_path / "job/splat/raw.ply").points()
    assert np.allclose(points[0] - points[1], [0, 1, 0], atol=1e-6)


def test_a_white_mug_stays_white():
    rng = np.random.default_rng(4)
    want = rng.uniform(0.74, 0.87, (5000, 1)) * np.ones(3)
    for dark in (0.55, 0.7, 0.85):
        done = samlib.toned(want * dark, *samlib.tone(want * dark, want))
        assert np.abs(np.percentile(done, [5, 50, 95]) - np.percentile(want, [5, 50, 95])).max() < 0.03
