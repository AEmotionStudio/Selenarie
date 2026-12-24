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


def test_a_movement_in_words(drive, tmp_path, monkeypatch):
    """A stand-in for Wan, which moves a red square to the right."""
    import wanlib

    asked, late = [], [0.0]

    class Wan:
        def __init__(self, stage_name, where):
            assert where == {"vae": "a file"}

        def __call__(self, words, picture, seed, count, report):
            asked.append((words, picture.getpixel((0, 0)), seed, count))
            report("Making the movement", 0.5)
            late[0] = 61.0
            report("Adding detail", 0.9)
            frames = [Image.new("RGB", (160, 160), "gray") for _ in range(count)]
            for i, frame in enumerate(frames):
                frame.paste("red", (10 + 2 * i, 50, 50 + 2 * i, 110))
            return frames

    class Cutter:
        NEEDS = {"ben3": 0}

        def __init__(self, *_):
            pass

        def __call__(self, picture):
            out = np.array(picture.convert("RGBA"))
            out[..., 3] = np.where(out[..., 0].astype(int) - out[..., 1] > 60, 255, 3)
            return Image.fromarray(out)

    def still(splat, about, work):
        Image.new("RGB", (160, 160), "blue").save(work / "first.png")
        return work / "first.png"

    clock = drive.time.monotonic
    monkeypatch.setattr(drive.time, "monotonic", lambda: clock() + late[0])
    monkeypatch.setattr(wanlib, "Wan", Wan)
    monkeypatch.setattr(wanlib, "files", lambda _: {"vae": "a file"})
    monkeypatch.setattr(wanlib, "MEMORY", 0)
    monkeypatch.setattr(drive, "Cutter", Cutter)
    monkeypatch.setattr(drive, "picture_of", still)
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    monkeypatch.setattr(wanlib, "NEEDS", 0)
    (tmp_path / "finish").mkdir()
    (tmp_path / "finish/a.ply").write_text("a splat")
    (tmp_path / "finish/about.json").write_text(json.dumps({"camera": {"yaw": 0.0, "pitch": 0.0}, "matrix": np.eye(4).ravel().tolist()}))
    (tmp_path / "finish/result.json").write_text(json.dumps(
        {"params": {"splat": "finish/a.ply"}, "outputs": {"splat": "finish/a.ply", "about": "finish/about.json"}, "metrics": {}}))

    def run(**params):
        late[0] = 0.0
        (tmp_path / "p.json").write_text(json.dumps({"source": "words", "words": " it hops ", "model": "wan22-i2v", "cutter": "ben3", "seconds": 1.5, "seed": 3, **params}))
        monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(tmp_path), "--params", str(tmp_path / "p.json")])
        drive.main()
        return json.loads((tmp_path / "drive/result.json").read_text())["metrics"]

    with pytest.raises(SystemExit, match="gave up after 1 minutes"):
        run(timeout_minutes=1)
    assert not (tmp_path / "drive/made.zip").exists()
    made = run()
    assert (made["frames"], made["fps"], made["model"], made["reused"]) == (25, 16, "wan22-i2v", False)
    assert asked[-1] == ("it hops", (0, 0, 255), 3, 25)
    import io
    import zipfile

    with zipfile.ZipFile(tmp_path / "drive/frames.zip") as pack:
        lefts = [np.flatnonzero((np.asarray(Image.open(io.BytesIO(pack.read(name))))[..., 3] > 127).any(0))[0] for name in sorted(pack.namelist())]
    assert len(lefts) == 25 and lefts == sorted(lefts) and lefts[-1] - lefts[0] >= 24, "in their order"
    run()
    assert len(asked) == 2, "the same film is not made twice"
    run(seed=4)
    assert len(asked) == 3 and asked[-1][2] == 4


@pytest.mark.parametrize("bones,params,told", [
    (False, {"source": "words", "words": "walks"}, "has no skeleton"),
    (True, {"source": "words", "words": " "}, "say in a sentence"),
    (True, {"source": "video"}, "choose a video"),
    (True, {"source": "video", "video": "input/none.mp4"}, "not found"),
])
def test_what_a_skeleton_needs(drive, tmp_path, monkeypatch, bones, params, told):
    (tmp_path / "splat").mkdir()
    (tmp_path / "splat/result.json").write_text(json.dumps({"outputs": {"skeleton": "splat/skeleton.npz"} if bones else {}, "metrics": {}}))
    (tmp_path / "params.json").write_text(json.dumps({"follow": "skeleton", **params}))
    monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(tmp_path), "--params", str(tmp_path / "params.json")])
    with pytest.raises(SystemExit, match=told):
        drive.main()


def test_the_joints_are_kept(drive, tmp_path, monkeypatch):
    """A stand-in for Kimodo: asked once for the same words, and again for others."""
    (tmp_path / "splat").mkdir()
    (tmp_path / "splat/result.json").write_text(json.dumps({"outputs": {"skeleton": "splat/skeleton.npz"}, "metrics": {}}))
    body = tmp_path / "body"
    (body / ".venv/bin").mkdir(parents=True)
    (body / ".venv/bin/python").write_text(f"#!/bin/sh\nexec '{sys.executable}' \"$@\"\n")
    (body / ".venv/bin/python").chmod(0o755)
    (body / "kimodo_motion.py").write_text(
        "import json, sys, numpy\nr = json.load(open(sys.argv[1]))\nc = r['clips'][0]\nopen(sys.argv[0] + '.calls', 'a').write(c['prompt'] + '\\n')\n"
        "print(json.dumps({'done': 0, 'peak_mib': 7}), flush=True)\n"
        "if 'fail' in c['prompt']: sys.exit('it went wrong')\nnumpy.savez(r['out'] + '/clip00.npz', world=numpy.zeros((c['frames'], 22, 3, 3)))\n")
    monkeypatch.setattr(drive, "BODY", body)
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    monkeypatch.setenv("STUDIO_MIN_FREE_MEMORY_MIB", "0")

    def run(words):
        (tmp_path / "params.json").write_text(json.dumps({"follow": "skeleton", "source": "words", "words": words, "seconds": 20}))
        monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(tmp_path), "--params", str(tmp_path / "params.json")])
        drive.main()
        return json.loads((tmp_path / "drive/result.json").read_text())

    first = run("walks")
    assert first["outputs"] == {"moves": "drive/moves.npz"} and first["metrics"]["seconds"] == 10 and not first["metrics"]["reused"]
    assert run("walks")["metrics"]["reused"] and not run("runs")["metrics"]["reused"]
    assert (body / "kimodo_motion.py.calls").read_text() == "walks\nruns\n"
    with pytest.raises(SystemExit, match="could not be made: it went wrong"):
        run("fail")
