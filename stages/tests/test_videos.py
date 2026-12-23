"""The photo taken from a video has to be the first frame that the movement is read from."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import videolib

WAYS = {"mp4": ["-c:v", "libx264", "-bf", "2"], "mov": ["-c:v", "libx264", "-bf", "2"], "webm": ["-c:v", "libvpx-vp9", "-cpu-used", "8"], "gif": []}


def made(tmp_path, ending, rate=30, extra=()):
    out = tmp_path / f"video.{ending}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=320x200:rate={rate}:duration=3", *extra, *WAYS[ending], str(out)], check=True)
    return out


@pytest.mark.parametrize("ending", list(WAYS))
@pytest.mark.parametrize("start", [0.0, 0.51, 1.234])
def test_the_photo_is_the_first_frame(tmp_path, ending, start):
    video = made(tmp_path, ending, 25 if ending == "gif" else 30)
    photo = videolib.frames(video, tmp_path / "a", "t", start, 24, 1)
    for fps in (12, 16, 24):
        run = videolib.frames(video, tmp_path / "b", "t", start, fps, 500)
        assert run[0].read_bytes() == photo[0].read_bytes()
        assert abs(len(run) - (3 - start) * fps) <= 1.5


def test_what_cannot_be_read_is_said_plainly(tmp_path):
    video = made(tmp_path, "mp4")
    with pytest.raises(SystemExit, match="3.0 seconds long"):
        videolib.frames(video, tmp_path / "a", "t", 5)
    broken = tmp_path / "x.mp4"
    broken.write_bytes(video.read_bytes()[:3000])
    with pytest.raises(SystemExit, match="cannot be read"):
        videolib.frames(broken, tmp_path / "a", "t")
    playlist = tmp_path / "y.mp4"
    playlist.write_text("#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n")
    with pytest.raises(SystemExit, match="cannot be read"):
        videolib.frames(playlist, tmp_path / "a", "t")


def test_a_costly_file_is_found_again(tmp_path):
    import json

    from stagelib import Stage

    folder = tmp_path / "demo"
    folder.mkdir()
    (folder / "stage.toml").write_text('name = "demo"\n')
    job = tmp_path / "job"
    job.mkdir()
    (job / "in.ply").write_text("one")
    stage = Stage(folder, ["--job", str(job)])
    key = stage.key_of(job / "in.ply", {"seed": 1})
    assert stage.earlier("nodes.npz", key) is None
    (stage.out_dir / "nodes.npz").write_text("nodes")
    assert stage.earlier("nodes.npz", key) is None, "it may be half a file"
    stage.keep("nodes.npz", key)
    # The server moves the folder away before a rerun.
    (job / "previous").mkdir()
    (job / "demo").rename(job / "previous/demo")
    assert stage.earlier("nodes.npz", key).read_text() == "nodes"
    assert (job / "demo/nodes.npz.key").is_file() and stage.earlier("nodes.npz", stage.key_of(job / "in.ply", {"seed": 2})) is None
    assert stage.optional_result("demo") is None
    (job / "demo/result.json").write_text(json.dumps({"outputs": {}, "metrics": {"skipped": True}}))
    assert stage.optional_result("demo") is None


def test_pixels_that_are_not_square(tmp_path):
    from PIL import Image

    video = made(tmp_path, "mp4", extra=["-vf", "scale=720:576,setsar=16/11"])
    with Image.open(videolib.frames(video, tmp_path / "a", "t")[0]) as picture:
        assert picture.size == (1047, 576)


def test_a_stopped_copy_is_not_taken_for_a_whole_file(tmp_path, monkeypatch):
    import stagelib

    (tmp_path / "demo").mkdir()
    (tmp_path / "demo/stage.toml").write_text('name = "demo"\n')
    job = tmp_path / "job"
    (job / "previous/demo").mkdir(parents=True)
    stage = stagelib.Stage(tmp_path / "demo", ["--job", str(job)])
    for folder, text in ((stage.out_dir, "now"), (job / "previous/demo", "then")):
        (folder / "made.zip").write_text(text)
        (folder / "made.zip.key").write_text(text)

    def stopped(_, target):
        target.write_text("th")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(stagelib.shutil, "copy", stopped)
        with pytest.raises(KeyboardInterrupt):
            stage.earlier("made.zip", "then")
    assert stage.earlier("made.zip", "now").read_text() == "now"
    assert stage.earlier("made.zip", "then").read_text() == "then"
