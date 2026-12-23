import json

import numpy as np
import pytest
from conftest import load
from PIL import Image

import cutlib

turnaround = load("turnaround")
splat = load("splat")


def test_everything_comes_after_what_it_is_drawn_from():
    assert turnaround.order_of(["back"]) == ["front", "back"]
    assert turnaround.order_of(["left", "back", "right"]) == ["front", "left", "back", "right"]
    whole = turnaround.order_of(turnaround.SIDES["all"])
    assert len(whole) == 8
    for i, view in enumerate(whole):
        assert turnaround.VIEWS[view][1] in ["photo", *whole[:i]]


def test_the_person_stands_whole_on_white():
    cut = Image.new("RGBA", (300, 900))
    cut.paste((10, 20, 200, 255), (100, 50, 180, 850))
    out = np.asarray(turnaround.on_white(cut))
    rows = np.flatnonzero((out[:, :, 0] < 100).any(axis=1))
    assert out.shape == (1024, 1024, 3) and tuple(out[0, 0]) == (255, 255, 255)
    assert abs(len(rows) - 1024 / turnaround.ROOM) < 4


def job(tmp_path, monkeypatch, sides, views=()):
    made = tmp_path / "cutout"
    made.mkdir()
    cut = Image.new("RGBA", (100, 200))
    cut.paste((200, 30, 30, 255), (30, 20, 70, 180))
    cut.save(made / "cutout.png")
    (made / "result.json").write_text(json.dumps({"outputs": {"cutout": "cutout/cutout.png"}, "metrics": {"views": list(views)}}))
    (tmp_path / "turnaround").mkdir()
    (tmp_path / "turnaround/params.json").write_text(json.dumps({"sides": sides, "cutter": "ben3"}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path)])
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")

    class Fake:
        """Cuts away what is white."""

        NEEDS = {"ben3": 0}

        def __init__(self, *_):
            pass

        def __call__(self, picture):
            rgba = np.dstack([np.asarray(picture), 255 * (np.asarray(picture).min(axis=2) < 200).astype(np.uint8)])
            return Image.fromarray(rgba)

    monkeypatch.setattr(cutlib, "Cutter", Fake)

    def result():
        turnaround.main()
        return json.loads((tmp_path / "turnaround/result.json").read_text())

    return result


@pytest.mark.parametrize("sides, views", [("off", []), ("around", ["cutout/view-2.png"])])
def test_nothing_is_drawn_when_not_wanted_or_photos_are_there(tmp_path, monkeypatch, sides, views):
    monkeypatch.setattr(turnaround, "draw", lambda *_: pytest.fail("drew"))
    assert job(tmp_path, monkeypatch, sides, views)()["metrics"] == {"skipped": True}


def test_drawn_sides_reach_the_splat(tmp_path, monkeypatch):
    white = Image.new("RGB", (64, 64), "white")
    monkeypatch.setattr(turnaround, "draw", lambda stage, photo, wanted: {v: white if v == "right" else photo for v in wanted})
    made = job(tmp_path, monkeypatch, "around")()
    assert made["metrics"]["views"] == ["turnaround/left.png", "turnaround/back.png"] and "right" in made["metrics"]["warning"]
    assert Image.open(tmp_path / made["outputs"]["sheet"]).size == (3 * 504, 840)
    (tmp_path / "splat").mkdir()
    (tmp_path / "splat/params.json").write_text(json.dumps({"model": "lhmpp"}))
    assert [p.name for p in splat.views_of(splat.Stage(splat.STAGE_DIR))] == ["left.png", "back.png"]
