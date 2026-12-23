"""Heads that talk: how expressions become nodes, what is read from a voice or a face, and what the stages hand on."""

import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest
import splatlib
from conftest import STAGES, load, make_splat
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(STAGES / "motion"))
import rig as rigs  # noqa: E402
import tracked  # noqa: E402

FLIP = np.diag([-1.0, -1.0, 1.0])


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, STAGES / path)
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


face, moves = module("face_nodes", "motion/face.py"), module("face_moves", "face/moves.py")


def head(count=3000):
    """A ball of skin points with 52 expressions, each a smooth bulge somewhere on it, and splats between three of them."""
    rng = np.random.default_rng(1)
    skin = rng.normal(size=(5023, 3))
    skin *= .1 / np.linalg.norm(skin, axis=1, keepdims=True)
    spots, ways = skin[rng.integers(0, 5023, 52)], rng.normal(size=(52, 3)) * .008
    shapes = np.exp(-(((skin[None] - spots[:, None]) / .04) ** 2).sum(2))[..., None] * ways[:, None]
    near = np.argsort(((skin[rng.integers(0, 5023, count)][:, None] - skin[None]) ** 2).sum(2), axis=1)[:, :3]
    shares = rng.dirichlet([1, 1, 1], count)
    points = np.einsum("nk,nkc->nc", shares, skin[near])
    neck = (points[:, 1] * 8 + .8).clip(0, 1)
    return shapes.astype(np.float32), {"points": points, "corners": near, "shares": shares, "neck": neck, "pivot": np.array([0, -.1, 0])}


def clip_of(frames=40, turn=15.0):
    t = np.linspace(0, 1, frames)
    values = np.zeros((frames, 52))
    values[:, :12] = np.abs(np.sin(np.outer(t, np.arange(1, 13)) * 3))
    return {"values": values, "turns": Rotation.from_euler("y", (turn * np.sin(6 * t))[:, None], degrees=True).as_matrix()}


def truth(shapes, a, clip, frame):
    moved = a["points"] + np.einsum("nk,s,snkc->nc", a["shares"], clip["values"][frame], shapes[:, a["corners"]])
    turn = Rotation.from_rotvec(Rotation.from_matrix(clip["turns"][frame]).as_rotvec()[None] * a["neck"][:, None])
    return a["pivot"] + turn.apply(moved - a["pivot"])


def test_a_mix_of_four_spots():
    import torch

    corners = torch.tensor([[0., 0], [1, 0], [0, 1], [1, 1]])
    shares, off = face.mixes(corners[None].expand(3, -1, -1), torch.tensor([[.25, .5], [1, 1], [2, 0]]))
    assert torch.allclose(shares.sum(1), torch.ones(3), atol=1e-4) and (shares >= 0).all()
    assert torch.allclose(shares @ corners, torch.tensor([[.25, .5], [1, 1], [1, 0]]), atol=1e-3), "outside, the nearest place counts"
    assert torch.allclose(off, torch.tensor([0., 0, 1]), atol=1e-3)


def test_every_splat_goes_where_the_expressions_take_it(monkeypatch):
    shapes, a = head()
    monkeypatch.setattr(face, "shapes", lambda: shapes)
    clip = clip_of()
    rig = face.rig_for(a, clip, a["points"], np.eye(4))
    assert rig.turns.shape[1] <= 256 and (rig.weights.astype(int).sum(1) == 255).all()
    for frame in (0, 13, 39):
        wanted = truth(shapes, a, clip, frame)
        off = np.linalg.norm(rigs.posed(rig, a["points"] @ FLIP, frame)[0] @ FLIP - wanted, axis=1)
        went = np.linalg.norm(wanted - a["points"], axis=1)
        assert np.percentile(off, 99) < .003 and off.mean() < .15 * max(went.mean(), .002), "the ball bulges in far more ways than a face"


def test_the_stage_and_another_splat(tmp_path, monkeypatch):
    """A head that was turned, sized, moved and cut makes the same face."""
    motion, (shapes, a) = load("motion"), head(1500)
    used = motion.sys.modules.get("face")
    monkeypatch.setitem(sys.modules, "face", used or face)
    monkeypatch.setattr(sys.modules["face"], "shapes", lambda: shapes)
    for name in ("finish", "splat", "drive"):
        (tmp_path / name).mkdir()
    np.savez(tmp_path / "drive/moves.npz", **clip_of())
    np.savez(tmp_path / "splat/face.npz", **{k: v for k, v in a.items() if k != "points"})
    splatlib.write_ply(tmp_path / "splat/raw.ply", make_splat(a["points"]))
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = 3 * Rotation.from_euler("y", 70, degrees=True).as_matrix(), [.3, .1, -.2]
    kept = np.arange(1500)[::2]
    placed = motion.carried(a["points"][kept], matrix)
    splatlib.write_ply(tmp_path / "finish/splat.ply", make_splat(placed))
    (tmp_path / "finish/splat.json").write_text(json.dumps({"matrix": matrix.T.ravel().tolist()}))
    for name, outputs, metrics in (("finish", {"splat": "finish/splat.ply", "about": "finish/splat.json"}, {}),
                                   ("splat", {"splat": "splat/raw.ply", "face": "splat/face.npz"}, {}), ("drive", {"moves": "drive/moves.npz"}, {"fps": 30, "follow": "face"})):
        (tmp_path / name / "result.json").write_text(json.dumps({"outputs": outputs, "metrics": metrics}))
    (tmp_path / "params.json").write_text(json.dumps({"follow": "face"}))
    monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(tmp_path), "--params", str(tmp_path / "params.json")])
    motion.main()
    made, about = tracked.load(tmp_path / "motion/tracked.motion")
    assert (about["frames"], about["splats"]) == (40, len(kept)) and about["nodes"] <= 256
    wanted = motion.carried(truth(shapes, a, clip_of(), 20)[kept], matrix)
    off = np.linalg.norm(rigs.posed(made, placed @ FLIP, 20)[0] @ FLIP - wanted, axis=1)
    assert np.percentile(off, 99) < 3 * .003


# ---- what stages/face/moves.py finds out ----

def test_names_and_turns():
    assert len(moves.NAMES) == 52 and moves.NAMES == sorted(moves.NAMES)
    assert (face.EYES[0], face.EYES[1]) == (moves.AT["eyeBlinkLeft"], moves.AT["eyeBlinkRight"])
    turns = np.random.default_rng(0).normal(size=(20, 3))
    assert np.allclose(moves.matrices(turns), Rotation.from_rotvec(turns).as_matrix())
    assert np.allclose(moves.softened(np.full((9, 2), 3.0), 2.0), 3.0)


def test_eyes_blink_and_the_head_sways():
    sound = np.sin(np.arange(16000 * 12) / 20) * np.repeat([0, 1], 16000 * 6)
    values, turns = moves.alive(np.full((360, 52), .3), sound, 7)
    eyes = values[:, moves.AT["eyeBlinkLeft"]]
    assert 2 <= ((eyes == 1) & (np.roll(eyes, 1) < 1)).sum() <= 6 and (values[:, 0] == .3).all()
    angle = np.degrees(Rotation.from_matrix(turns).magnitude())
    assert .5 < angle.max() < 15 and np.degrees(Rotation.from_matrix(turns[1:] @ np.swapaxes(turns[:-1], 1, 2)).magnitude()).max() < 1
    again, _ = moves.alive(np.full((360, 52), .3), sound, 7)
    other, _ = moves.alive(np.full((360, 52), .3), sound, 8)
    assert (again == values).all() and (other != values).any()


def points_of(gap, left, right, frames=40):
    """The few points of a face that count, as far apart as in a picture of a face 200 pixels wide."""
    points = np.zeros((frames, 478, 3))
    (la, lb, lo, li), (ra, rb, ro, ri) = moves.LIDS
    points[:, lo], points[:, li], points[:, ro], points[:, ri] = [100, 0, 0], [40, 0, 0], [-100, 0, 0], [-40, 0, 0]
    points[:, la, 0] = points[:, lb, 0] = 70
    points[:, ra, 0] = points[:, rb, 0] = -70
    points[:, la, 1], points[:, ra, 1] = left, right
    points[:, moves.LIPS[1], 1], points[:, moves.LIPS[0], 1] = 80 + gap, 80
    return points


def test_eyelids_and_lips_are_measured(monkeypatch):
    monkeypatch.setattr(moves, "lip_gap", lambda values: (values[:, moves.AT["jawOpen"]] * .03, .03))
    lids = np.full(40, 20.0)
    lids[10:14] = 1
    gap = np.zeros(40)
    gap[20:] = .02 / moves.APART * 200
    got = moves.measured(np.zeros((40, 52)), points_of(gap, lids, lids))
    left, right = got[:, moves.AT["eyeBlinkLeft"]], got[:, moves.AT["eyeBlinkRight"]]
    assert (left[10:14] > .95).all() and np.allclose(left, right) and (left[:10] < .05).all()
    assert np.allclose(got[:20, moves.AT["jawOpen"]], 0) and np.allclose(got[20:, moves.AT["jawOpen"]], 2 / 3, atol=.01)
    wink = moves.measured(np.zeros((40, 52)), points_of(gap, lids, np.full(40, 20.0)))
    assert wink[11, moves.AT["eyeBlinkLeft"]] > .9 and wink[11, moves.AT["eyeBlinkRight"]] < .1


# ---- the picture UIKA is shown ----

def test_the_head_is_cut_out_square(monkeypatch):
    import facelib
    from PIL import Image

    picture = Image.new("RGBA", (400, 600), (255, 0, 0, 255))
    monkeypatch.setattr(facelib, "find_face", lambda _: (150, 40, 100, 120))
    made = facelib.shown(picture)
    assert made.size == (facelib.SIDE, facelib.SIDE)
    assert made.getpixel((256, 256))[3] == 255 and made.getpixel((256, 5))[3] == 0, "above the photo there is nothing"
    assert facelib.on_white(made).getpixel((256, 5)) == (255, 255, 255)
    monkeypatch.setattr(facelib, "find_face", lambda _: None)
    assert facelib.shown(picture) is None
    assert facelib.needs(1) == facelib.needs(3) < facelib.needs(8) < 9500


# ---- sound ----

def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def heard(file):
    said = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name,duration", "-of", "csv=p=0", str(file)],
                          capture_output=True, text=True, check=True).stdout.strip()
    return said.split(",") if said else None


def test_the_sound_of_a_file(tmp_path):
    drive = load("drive")
    ffmpeg("-f", "lavfi", "-i", "sine=d=3", tmp_path / "tone.wav")
    ffmpeg("-f", "lavfi", "-i", "anullsrc=d=2", tmp_path / "quiet.wav")
    ffmpeg("-f", "lavfi", "-i", "color=d=1:s=64x64", tmp_path / "silent.mp4")
    assert -30 < drive.sound_of(tmp_path / "tone.wav", 1, 1.5, tmp_path / "a.m4a") < 0
    assert abs(float(heard(tmp_path / "a.m4a")[1]) - 1.5) < .1
    level = drive.sound_of(tmp_path / "quiet.wav", 0, 9, tmp_path / "b.m4a")
    assert level is None or level < drive.QUIET
    assert drive.sound_of(tmp_path / "silent.mp4", 0, 9, tmp_path / "c.m4a") is None and not (tmp_path / "c.m4a").exists()


def refused(tmp_path, monkeypatch, face=True, **params):
    drive = load("drive")
    (tmp_path / "splat").mkdir(exist_ok=True)
    (tmp_path / "splat/result.json").write_text(json.dumps({"outputs": {"splat": "splat/raw.ply", **({"face": "splat/face.npz"} if face else {})}, "metrics": {}}))
    (tmp_path / "params.json").write_text(json.dumps({"follow": "face", **params}))
    monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(tmp_path), "--params", str(tmp_path / "params.json")])
    with pytest.raises(SystemExit) as why:
        drive.main()
    return str(why.value)


def test_what_cannot_be_followed_is_refused(tmp_path, monkeypatch):
    assert "no face" in refused(tmp_path, monkeypatch, face=False, source="words", words="Hello")
    assert "write what" in refused(tmp_path, monkeypatch, source="words", words=" ")
    assert "recording first" in refused(tmp_path, monkeypatch, source="voice")
    assert "not found" in refused(tmp_path, monkeypatch, source="video", video="input/gone.mp4")
    assert "head" in refused(tmp_path, monkeypatch, source="voice", follow="film", voice="input/voice.wav")


@pytest.mark.parametrize(("kind", "codec"), [("mp4", "aac"), ("webm", "opus")])
def test_the_film_is_heard(tmp_path, kind, codec):
    from PIL import Image

    render = load("render")
    (tmp_path / "frames").mkdir()
    for i in range(30):
        Image.new("RGBA", (64, 64), (8 * i, 0, 0, 255)).save(tmp_path / f"frames/frame.{i:04d}.webp")
    ffmpeg("-f", "lavfi", "-i", "sine=d=1", tmp_path / "tone.m4a")
    out = tmp_path / f"film.{kind}"
    render.encode(tmp_path / "frames", 10, kind, False, out, 3.0, tmp_path / "tone.m4a", 1.0)
    assert heard(out)[0] == codec
    level = subprocess.run(["ffmpeg", "-ss", "2.3", "-i", str(out), "-vn", "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True).stderr
    assert float(level.split("max_volume: ")[1].split()[0]) > -40, "it starts again with the movement"


def test_exports_say_where_the_sound_is():
    import export_moving

    text = export_moving.notes("ply", 5, 30, follow="face", talks=True)
    assert "sound.m4a" in text and "UIKA" in text and "ActionMesh" not in text
    assert "sound.m4a" not in export_moving.notes("ply", 5, 30) and "ActionMeshV2" in export_moving.notes("ply", 5, 30)
