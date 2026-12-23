"""The driving video: its length, its first picture, and what is kept of it."""

import json
import subprocess
import sys

import numpy as np
import pytest
from conftest import load
from PIL import Image


@pytest.fixture(scope="module")
def drive():
    return load("drive")


def test_lengths_wan_can_make(drive):
    assert [drive.frames_for(s) for s in (1.5, 3, 5, 20)] == [25, 49, 81, 81]


def test_the_start_is_the_photo_s_moment(drive):
    params = {"video": "input/video.mp4", "start": 1.0}
    assert drive.start_of(params, {"video": "input/video.mp4", "start": 2.5}) == 2.5
    assert drive.start_of(params, {"video": "input/other.mp4", "start": 2.5}) == 1.0
    assert drive.start_of(params, None) == 1.0


def test_the_view_does_not_depend_on_the_place(drive):
    about = {"camera": {"yaw": 0.0, "pitch": 20.0}, "matrix": np.eye(4).ravel().tolist()}
    grown = np.eye(4) * 3
    grown[:3, 3], grown[3, 3] = [1, 2, 3], 1
    assert drive.unfinished_view(about) == drive.unfinished_view({**about, "matrix": grown.T.ravel().tolist()})


def test_a_rolled_splat_gets_a_new_video(drive):
    from scipy.spatial.transform import Rotation
    from splatlib import camera_at, seen_from

    def rolled(axis, degrees):
        turn = np.eye(4)
        turn[:3, :3] = Rotation.from_euler(axis, degrees, degrees=True).as_matrix()
        return {"camera": seen_from(turn[:3, :3] @ camera_at(0, 20, 1)), "matrix": turn.T.ravel().tolist()}

    plain = drive.unfinished_view(rolled("y", 0))
    assert drive.unfinished_view(rolled("y", 70)) == plain
    assert drive.unfinished_view(rolled("z", 20)) != plain


def test_a_video_of_the_user_s(drive, tmp_path, monkeypatch):
    """A disc that moves to the right, cut out by its colour."""

    class Cutter:
        NEEDS = {"ben3": 0}
        used = 0

        def __init__(self, *_):
            pass

        def __call__(self, picture):
            Cutter.used += 1
            out = np.array(picture.convert("RGBA"))
            out[..., 3] = np.where(out[..., 0].astype(int) - out[..., 1] > 60, 255, 3)
            return Image.fromarray(out)

    monkeypatch.setattr(drive, "Cutter", Cutter)
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    (tmp_path / "input").mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:size=320x201:rate=30:duration=3", "-f", "lavfi", "-i",
                    "color=c=red:size=40x60:rate=30:duration=3", "-filter_complex", "overlay=x=40+60*t:y=70", "-pix_fmt", "yuv444p", str(tmp_path / "input/video.mp4")], check=True)

    def run(**params):
        (tmp_path / "p.json").write_text(json.dumps({"source": "video", "video": "input/video.mp4", "cutter": "ben3", "seconds": 1.5, "fps": 12, **params}))
        monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(tmp_path), "--params", str(tmp_path / "p.json")])
        drive.main()
        return json.loads((tmp_path / "drive/result.json").read_text())

    result = run()
    assert result["metrics"]["frames"] == 18 and result["metrics"]["warning"] is None and not result["metrics"]["reused"]
    import io
    import zipfile

    with zipfile.ZipFile(tmp_path / "drive/frames.zip") as pack:
        pictures = [np.asarray(Image.open(io.BytesIO(pack.read(name)))) for name in pack.namelist()]
    assert len(pictures) == 18 and pictures[0].shape[2] == 4 and len({p.shape for p in pictures}) == 1
    middles = [np.flatnonzero((p[..., 3] > 127).any(0)).mean() for p in pictures]
    assert middles[-1] - middles[0] > 60 and pictures[0].shape[1] < 200  # it moves within one common crop
    assert (tmp_path / "drive/drive.mp4").stat().st_size > 0 and not (tmp_path / "drive/work").exists()
    before = (tmp_path / "drive/frames.zip").read_bytes()
    assert run()["metrics"]["reused"] and Cutter.used == 18
    assert not run(seconds=1.6)["metrics"]["reused"]
    run()
    assert (tmp_path / "drive/frames.zip").read_bytes() == before
    with pytest.raises(SystemExit, match="seconds are left"):
        run(start=2.0)
    (tmp_path / "cutout").mkdir()
    (tmp_path / "cutout/result.json").write_text(json.dumps({"outputs": {}, "metrics": {"taken_from": {"video": "input/video.mp4", "start": 2.5}}}))
    with pytest.raises(SystemExit, match="under Cut-out"):
        run()
    # A white disc on nothing: the remover would see a white picture.
    from PIL import ImageDraw

    shots = []
    for i in range(30):
        shot = Image.new("RGBA", (200, 100), (255, 255, 255, 0))
        ImageDraw.Draw(shot).ellipse((10 + 4 * i, 30, 50 + 4 * i, 70), fill=(255, 255, 255, 255))
        shots.append(shot)
    shots[0].save(tmp_path / "input/own.gif", save_all=True, append_images=shots[1:], duration=80, disposal=2, loop=0)
    used = Cutter.used
    result = run(video="input/own.gif")
    assert Cutter.used == used and result["metrics"]["cutter"] is None and result["metrics"]["frames"] == 18
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:size=320x200:rate=30:duration=3", str(tmp_path / "input/empty.mp4")], check=True)
    with pytest.raises(SystemExit, match="nothing was found"):
        run(video="input/empty.mp4")
