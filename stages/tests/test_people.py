import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import load, make_splat
from PIL import Image

import peoplelib
import splatlib

cutout = load("cutout")
splat = load("splat")


def test_the_person_fills_the_picture_on_white():
    cut = Image.new("RGBA", (400, 900))
    cut.paste((200, 30, 30, 255), (150, 100, 250, 800))
    cut.paste((0, 0, 0, 12), (0, 0, 40, 40))  # a faint shadow does not count
    out = peoplelib.shown(cut)
    assert out.size == peoplelib.PICTURE and out.getpixel((0, 0)) == (255, 255, 255)
    rows = np.flatnonzero((np.asarray(out)[:, :, 1] < 100).any(axis=1))
    assert abs((rows[-1] - rows[0] + 1) / 840 - peoplelib.FILLED) < 0.01
    assert peoplelib.shown(Image.new("RGBA", (50, 50))) is None


def test_upright_is_half_a_turn():
    from scipy.spatial.transform import Rotation

    made = make_splat([[0.1, 1.7, 0.2], [0.3, 0.0, -0.1]])
    made.rows[:, [made.names.index(f"rot_{i}") for i in range(4)]] = [0.5, 0.1, -0.7, 0.5]
    out = peoplelib.upright(made)
    assert np.allclose(out.points(), made.points() * [-1, -1, 1])

    def turn(s):
        w, x, y, z = (s.column(f"rot_{i}") for i in range(4))
        return Rotation.from_quat(np.stack([x, y, z, w], axis=1)).as_matrix()

    assert np.allclose(turn(out), np.diag([-1, -1, 1]) @ turn(made), atol=1e-6)


def test_further_photos_come_in_order(tmp_path):
    folder = tmp_path / "input/views"
    folder.mkdir(parents=True)
    for name in ("10.png", "2.jpg", "1.png", "note.txt"):
        (folder / name).write_bytes(b"x")
    stage = SimpleNamespace(params={"views": "input/views"}, job_path=lambda p: tmp_path / p)
    assert [p.name for p in cutout.find_views(stage)] == ["1.png", "2.jpg", "10.png"]
    stage.params["views"] = None
    assert cutout.find_views(stage) == []


def job(tmp_path, monkeypatch, script):
    """A job with two cut-outs, and a stand-in for LHM++ that runs ``script``."""
    people = tmp_path / "people"
    (people / ".venv/bin").mkdir(parents=True)
    (people / ".venv/bin/python").write_text("#!/bin/sh\n" + script)
    (people / ".venv/bin/python").chmod(0o755)
    monkeypatch.setattr(peoplelib, "HERE", people)
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    made = tmp_path / "job/cutout"
    made.mkdir(parents=True)
    cut = Image.new("RGBA", (100, 200))
    cut.paste((200, 30, 30, 255), (30, 20, 70, 180))
    cut.save(made / "cutout.png")
    cut.save(made / "view-2.png")
    (made / "result.json").write_text(json.dumps({"outputs": {"cutout": "cutout/cutout.png"}, "metrics": {"views": ["cutout/view-2.png"]}}))
    (tmp_path / "job/splat").mkdir()
    (tmp_path / "job/splat/params.json").write_text(json.dumps({"model": "lhmpp"}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path / "job")])
    splatlib.write_ply(tmp_path / "lhm.ply", make_splat([[0, 1.0, 0], [0, 0.0, 0]]))


def test_all_photos_reach_the_model(tmp_path, monkeypatch, capsys):
    note = json.dumps({"step": "made", "fraction": 0.9, "message": "m", "gpu_mib": 7})
    job(tmp_path, monkeypatch, f"echo chatter\necho \"$@\" > '{tmp_path}/given'\ncp '{tmp_path}/lhm.ply' \"$2\"\necho bones > \"${{2%.ply}}.skeleton.npz\"\necho '@@{note}'\n")
    splat.main()
    given = (tmp_path / "given").read_text().split()
    assert given[2] == "relaxed" and [g.rsplit("/")[-1] for g in given[3:]] == ["0.png", "1.png"]
    result = json.loads((tmp_path / "job/splat/result.json").read_text())
    assert result["metrics"] == {"model": "lhmpp", "splats": 2, "camera": {"yaw": 0.0, "pitch": 0.0}, "photos": 2, "gpu_mib": 7, "warning": None}
    assert (tmp_path / "job" / result["outputs"]["skeleton"]).read_text() == "bones\n"
    assert np.allclose(splatlib.read_ply(tmp_path / "job/splat/raw.ply").points()[0], [0, -1, 0])
    assert (tmp_path / "job/splat/people.log").read_text() == "chatter\n" and "chatter" not in capsys.readouterr().out


@pytest.mark.parametrize("said, told", [("torch.cuda.OutOfMemoryError: no", "ran out of memory"), ("KeyError: 5", "KeyError: 5")])
def test_a_failure_says_why(tmp_path, monkeypatch, said, told):
    job(tmp_path, monkeypatch, f'echo "{said}"\nexit 1\n')
    with pytest.raises(SystemExit, match=told):
        splat.main()
    assert not (tmp_path / "job/splat/result.json").exists()
