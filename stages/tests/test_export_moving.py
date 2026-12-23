import base64
import gzip
import json
import zipfile
from html.parser import HTMLParser

import numpy as np
import pytest
from conftest import STAGES, load, make_splat, needs_converter

import splatlib

export = load("export")
import export_moving  # noqa: E402
from movelib import at_frame  # noqa: E402
from rig import Rig  # noqa: E402
from tracked import save  # noqa: E402

RNG = np.random.default_rng(2)
SIZE = {"size": [1.0, 1.0, 1.0], "middle": [0.0, 0.0, 0.0]}
ALL_OFF = {key: False for key in export.FILES}


def moving_job(tmp_path, monkeypatch, moves=True, about=SIZE, splats=300, frames=3):
    """A finished job whose splat goes up by 0.1 in every frame; half of it also turns around the upright axis."""
    splat = make_splat(RNG.random((300, 3)) - 0.5)
    turns, shifts = np.zeros((frames, 2, 4)), np.zeros((frames, 2, 3))
    turns[..., 0], shifts[..., 1] = 1.0, -0.1 * np.arange(frames)[:, None]
    half = 0.3 * np.arange(frames)
    turns[:, 1, 0], turns[:, 1, 2] = np.cos(half), np.sin(half)
    joints, weights = np.zeros((splats, 4), np.uint8), np.zeros((splats, 4), np.uint8)
    joints[: splats // 2, 0], weights[:, 0] = 1, 255
    rig = Rig(turns, shifts, joints, weights)
    for name in ("finish", "motion", "export"):
        (tmp_path / name).mkdir()
    splatlib.write_ply(tmp_path / "finish/splat.ply", splat)
    (tmp_path / "finish/splat.json").write_text(json.dumps(about))
    (tmp_path / "finish/result.json").write_text(json.dumps({"outputs": {"splat": "finish/splat.ply", "about": "finish/splat.json"}, "metrics": {}}))
    if moves:
        save(tmp_path / "motion/tracked.motion", rig, 12, about["size"], about["middle"])
    (tmp_path / "motion/result.json").write_text(json.dumps({"outputs": {"tracked": "motion/tracked.motion"} if moves else {}, "metrics": {} if moves else {"skipped": True}}))
    (tmp_path / "job.json").write_text(json.dumps({"name": '</title><script>bad()</script> {{SPLAT}} & "me"'}))
    (tmp_path / "player.js").write_text('const a = "</script><!--<script>";')
    monkeypatch.setattr(export, "PLAYER", tmp_path / "player.js")
    return splat, rig


def run(tmp_path, monkeypatch, **params):
    (tmp_path / "export/params.json").write_text(json.dumps({**ALL_OFF, **params}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path)])
    export.main()
    return json.loads((tmp_path / "export/result.json").read_text())


class Parts(HTMLParser):
    """What a browser finds in the page: its elements, and the text in those with an id or a type."""

    def __init__(self, text):
        super().__init__()
        self.tags, self.held, self.now = [], {}, None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.now = dict(attrs).get("id") or dict(attrs).get("type") or tag

    def handle_endtag(self, tag):
        self.now = None

    def handle_data(self, data):
        if self.now:
            self.held[self.now] = self.held.get(self.now, "") + data


def test_a_still_splat_is_exported_as_before(tmp_path, monkeypatch):
    moving_job(tmp_path, monkeypatch, moves=False)
    old = tmp_path / "export/moving.html"
    old.write_text("from before")
    result = run(tmp_path, monkeypatch, sequence="ply")
    assert result["outputs"] == {} and result["metrics"] == {"skipped": True} and not old.exists()


@needs_converter
def test_the_page_holds_the_splat_and_its_movement(tmp_path, monkeypatch):
    moving_job(tmp_path, monkeypatch)
    result = run(tmp_path, monkeypatch, spz=True)
    assert set(result["outputs"]) == {"spz", "moving_page"} and result["metrics"]["warning"] is None
    text = (tmp_path / "export/moving.html").read_text()
    page = Parts(text)
    assert page.tags.count("script") == 5 and "{{" not in text.replace("{{SPLAT}} &amp;", "")
    assert page.held["title"] == '</title><script>bad()</script> {{SPLAT}} & "me"'
    assert page.held["module"] == r'const a = "\x3C/script>\x3C!--\x3Cscript>";'
    assert gzip.decompress(base64.b64decode(page.held["motion"])) == (tmp_path / "motion/tracked.motion").read_bytes()
    (tmp_path / "held.spz").write_bytes(base64.b64decode(page.held["splat"]))
    for name in ("held", "export/splat"):
        splatlib.convert(tmp_path / f"{name}.spz", tmp_path / f"{name}.ply")
    held, sent = (splatlib.read_ply(tmp_path / f"{name}.ply").points() for name in ("held", "export/splat"))
    # The player turns the splat itself; a file for others has y pointing up, as the rules of SPZ say.
    assert np.allclose(held, splatlib.read_ply(tmp_path / "finish/splat.ply").points(), atol=0.001)
    assert np.allclose(sent, held * [-1, -1, 1], atol=0.001)
    assert "Copyright © 2025 WORLD LABS" in text and "three.js authors" in text and "FAIR Noncommercial" in text
    assert "http" not in (STAGES / "export/player.html").read_text()  # nothing is fetched


def test_without_a_built_viewer_only_the_page_is_missing(tmp_path, monkeypatch):
    moving_job(tmp_path, monkeypatch)
    (tmp_path / "player.js").unlink()
    result = run(tmp_path, monkeypatch, sequence="ply")
    assert set(result["outputs"]) == {"sequence"} and "viewer has not been built" in result["metrics"]["warning"]


def test_what_a_cancelled_run_left_is_cleared(tmp_path, monkeypatch):
    moving_job(tmp_path, monkeypatch, moves=False)
    (tmp_path / "export/_moving").mkdir()
    (tmp_path / "export/_moving/frame.ply").write_text("half")
    run(tmp_path, monkeypatch)
    assert not (tmp_path / "export/_moving").exists()


def test_a_numbered_ply_for_every_frame(tmp_path, monkeypatch):
    splat, rig = moving_job(tmp_path, monkeypatch, frames=11)
    run(tmp_path, monkeypatch, moving_page=False, sequence="ply")
    assert not (tmp_path / "export/moving.html").exists()
    assert sorted(p.name for p in (tmp_path / "export").iterdir()) == ["params.json", "result.json", "sequence.zip"]
    with zipfile.ZipFile(tmp_path / "export/sequence.zip") as bundle:
        assert bundle.namelist() == ["about.txt"] + [f"splat/frame_{i:04d}.ply" for i in range(1, 12)]
        about = bundle.read("about.txt").decode()
        bundle.extractall(tmp_path / "out")
    assert "Frames: 11" in about and "Frames per second: 12 " in about and "y points down" in about and export_moving.made_with("film") in about
    for t in (0, 10):
        made, meant = splatlib.read_ply(tmp_path / f"out/splat/frame_{t + 1:04d}.ply"), at_frame(splat, rig, t)
        assert len(made) == 300 and "nx" not in made.names
        for name in made.names:
            assert np.allclose(made.column(name), meant.column(name), atol=1e-5), name
    first = splatlib.read_ply(tmp_path / "out/splat/frame_0001.ply")
    assert np.allclose(first.points(), splat.points(), atol=1e-6)
    assert np.allclose((made.points() - splat.points())[:, 1], 1.0, atol=1e-5)  # up, seen in world axes
    assert np.allclose((made.points() - splat.points())[150:, [0, 2]], 0, atol=1e-5)


@needs_converter
@pytest.mark.parametrize("kind", ["compressed ply", "spz"])
def test_the_smaller_kinds(tmp_path, monkeypatch, kind):
    splat, rig = moving_job(tmp_path, monkeypatch)
    run(tmp_path, monkeypatch, moving_page=False, sequence=kind)
    ending = export_moving.ENDINGS[kind]
    with zipfile.ZipFile(tmp_path / "export/sequence.zip") as bundle:
        assert bundle.namelist()[1:] == [f"splat/frame_{i:04d}{ending}" for i in (1, 2, 3)]
        about = bundle.read("about.txt").decode()
        bundle.extractall(tmp_path / "out")
    splatlib.convert(tmp_path / f"out/splat/frame_0003{ending}", tmp_path / "back.ply")
    back, meant = splatlib.read_ply(tmp_path / "back.ply").points(), at_frame(splat, rig, 2).points()
    if kind == "compressed ply":  # another order
        assert np.allclose(back.mean(0), meant.mean(0), atol=0.01)
    else:
        assert np.allclose(back, meant * [-1, -1, 1], atol=0.001)  # y points up
        assert "y points up" in about and "Import SPZ" in about


def test_what_does_not_fit_is_said(tmp_path, monkeypatch):
    moving_job(tmp_path, monkeypatch, about={"size": [0.02] * 3, "middle": [0.0] * 3})
    result = run(tmp_path, monkeypatch, sequence="spz")
    assert result["outputs"] == {} and result["metrics"]["warning"].count("left out") == 2


def test_a_movement_of_another_splat_is_refused(tmp_path, monkeypatch):
    moving_job(tmp_path, monkeypatch, splats=200)
    with pytest.raises(SystemExit, match="another version"):
        run(tmp_path, monkeypatch, sequence="ply")


def test_the_note_on_colours_that_turn():
    assert "do not turn along" in export_moving.notes("ply", 3, 16.0, True)
    assert "do not turn along" not in export_moving.notes("ply", 3, 16.0)
