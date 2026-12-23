import json

import numpy as np
from conftest import load, make_splat
from PIL import Image

import headlib
import reconlib
import splatlib

splat = load("splat")
FLIP = np.diag([1.0, -1.0, -1.0])


def test_the_object_sits_on_black_with_a_little_room():
    cut = Image.new("RGBA", (400, 300))
    cut.paste((200, 30, 30, 255), (0, 50, 200, 150))  # touches the edge of the photo
    out = reconlib.shown(cut)
    assert out.size == (518, 518) and out.getpixel((2, 2)) == (0, 0, 0)
    ys, xs = np.nonzero(np.asarray(out)[..., 0] > 100)
    assert abs((np.ptp(xs) + 1) / 518 - 1 / reconlib.ROOM) < 0.01
    assert abs(xs.min() + xs.max() - 517) <= 4 and abs(ys.min() + ys.max() - 517) <= 4
    assert reconlib.shown(Image.new("RGBA", (50, 50))) is None


def block():
    """A box whose four sides have four colours, in world axes: +z red, +x green, -z blue, -x yellow."""
    rng = np.random.default_rng(1)
    at = rng.uniform(-1, 1, (12000, 3)) * [0.3, 0.5, 0.2]
    side = rng.integers(0, 4, len(at))
    for i, (axis, value) in enumerate([(2, 0.2), (0, 0.3), (2, -0.2), (0, -0.3)]):
        at[side == i, axis] = value
    colour = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=float)[side]
    made = make_splat((at * [-1, -1, 1]).tolist())
    for i in range(3):
        made.rows[:, made.names.index(f"f_dc_{i}")] = (colour[:, i] - 0.5) / headlib.SH0
    made.rows[:, made.names.index("opacity")] = 5
    return made


def axes_of(yaw, pitch):
    z = np.array(splatlib.camera_at(yaw, pitch, 1.0))
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def photo(made, axes):
    """The nearest splat's colour in every cell of a small picture."""
    seen = made.points() @ axes.T
    cell = ((seen[:, :2] * [1, -1] + 0.7) / 1.4 * 60).astype(int)
    out = np.zeros((60, 60, 4), dtype=np.uint8)
    for i in np.argsort(seen[:, 2]):
        out[cell[i, 1], cell[i, 0]] = [*np.round(headlib.colours(made)[i] * 255), 255]
    return Image.fromarray(out)


def test_the_photos_agree_on_the_front():
    made = block()
    views = [axes_of(yaw, 5) for yaw in (130, 220, 310)]
    away = axes_of(33, 20)  # the common frame of the turns is any
    turns = [(FLIP @ view @ away.T @ FLIP).tolist() for view in views]
    found = reconlib.front(made, [photo(made, view) for view in views], turns)
    assert abs(found["yaw"] - 130) <= 6 and abs(found["pitch"] - 5) <= 8


def test_several_photos_make_one_splat(tmp_path, monkeypatch):
    home = tmp_path / "recon"
    (home / ".venv/bin").mkdir(parents=True)
    note = json.dumps({"step": "made", "fraction": 0.9, "message": "m", "gpu_mib": 7, "turns": [np.eye(3).tolist()] * 2})
    python = home / ".venv/bin/python"
    python.write_text(f"#!/bin/sh\necho \"$@\" > '{tmp_path}/given'\ncp '{tmp_path}/made.ply' \"$2\"\necho '@@{note}'\n")
    python.chmod(0o755)
    monkeypatch.setattr(reconlib, "HERE", home)
    monkeypatch.setattr(reconlib, "front", lambda splat, cutouts, turns: {"yaw": 12.34567, "pitch": 3.0})
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    made = tmp_path / "job/cutout"
    made.mkdir(parents=True)
    cut = Image.new("RGBA", (100, 200))
    cut.paste((200, 30, 30, 255), (30, 20, 70, 180))
    cut.save(made / "cutout.png")
    cut.save(made / "view-2.png")
    (made / "result.json").write_text(json.dumps({"outputs": {"cutout": "cutout/cutout.png"}, "metrics": {"views": ["cutout/view-2.png"]}}))
    (tmp_path / "job/splat").mkdir()
    (tmp_path / "job/splat/params.json").write_text(json.dumps({"model": "reconviagen", "seed": 9}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path / "job")])
    splatlib.write_ply(tmp_path / "made.ply", make_splat([[0, 0, 1.0], [0, 0, 0]]))  # one above the other, z up
    splat.main()
    given = (tmp_path / "given").read_text().split()
    assert given[2] == "9" and [g.rsplit("/")[-1] for g in given[3:]] == ["0.png", "1.png"]
    result = json.loads((tmp_path / "job/splat/result.json").read_text())
    assert result["metrics"] == {"model": "reconviagen", "camera": {"yaw": 12.3457, "pitch": 3.0}, "splats": 2, "gpu_mib": 7, "photos": 2, "warning": None}
    points = splatlib.read_ply(tmp_path / "job/splat/raw.ply").points()
    assert np.allclose(points[0] - points[1], [0, 1, 0], atol=1e-6)
