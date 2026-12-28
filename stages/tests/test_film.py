"""The film of a splat that moves has to look as the converter's film of a still one does."""

import json
import subprocess
import zipfile

import numpy as np
import pytest
from conftest import NAMES, load, make_splat
from PIL import Image
from test_splats import ball, run

import movelib
import splatlib
from rig import Rig, posed, quaternions, steady, times
from scipy.spatial.transform import Rotation
from tracked import save

render = load("render")
SIDE = 160
CAMERA = {"position": [0.4, 0.5, 2.6], "target": [0, 0, 0], "fov": 30}
ABOUT = {"size": [0.8, 0.8, 0.8], "middle": [0.0, 0.0, 0.0]}
ROOM = {"size": [1.6, 1.2, 1.0], "middle": [0.1, 0.0, 0.0]}


def can_draw() -> bool:
    try:
        return "[0]" in splatlib.convert("--list-gpus", timeout=60)
    except SystemExit:
        return False


needs_card = pytest.mark.skipif(not can_draw() or not (splatlib.TOOLS / "node_modules/playcanvas").exists(), reason="no graphics card, or scripts/setup/tools.sh was not run")


def coloured(points, bands=0, seed=1) -> splatlib.Splat:
    """A splat with random colours, sizes and turns, and with colour that depends on the view."""
    rng = np.random.default_rng(seed)
    plain = make_splat(points)
    rows = plain.rows
    rows[:, 6:9] = rng.uniform(-1.5, 1.5, (len(rows), 3))
    rows[:, 10:13] = rng.uniform(-5, -3, (len(rows), 3))
    turns = rng.normal(size=(len(rows), 4))
    rows[:, 13:17] = turns / np.linalg.norm(turns, axis=1, keepdims=True)
    count = 3 * [0, 3, 8, 15][bands]
    return splatlib.Splat([*NAMES, *(f"f_rest_{i}" for i in range(count))], np.hstack([rows, rng.normal(0, 0.25, (len(rows), count))]).astype(np.float32))


def bending(points: np.ndarray, frames=5) -> Rig:
    """Four nodes above each other that turn more and more, and move a little; ``points`` in the axes of the file."""
    amount = np.linspace(0, 1, frames)[:, None] * np.array([0, 0.4, 1.0, 2.2])
    turns = quaternions(Rotation.from_rotvec(amount.reshape(-1, 1) * [0.3, 0.2, 0.9]).as_matrix().reshape(frames, 4, 3, 3))
    share = np.exp(-((points[:, 1:2] - np.linspace(-0.4, 0.4, 4)) ** 2) / 0.03)
    whole = np.round(share / share.sum(1, keepdims=True) * 255).astype(int)
    whole[np.arange(len(whole)), share.argmax(1)] += 255 - whole.sum(1)
    return Rig(steady(turns), amount[..., None] * [0.05, 0.02, -0.04], np.tile(np.arange(4, dtype=np.uint8), (len(points), 1)), whole.astype(np.uint8))


def raw(splat):
    return np.stack([splat.column(c) for c in "xyz"], 1).astype(np.float64)


def picture(path):
    """Without the colours of what cannot be seen: WebP fills them in as it likes."""
    rows = np.asarray(Image.open(path).convert("RGBA")).astype(int)
    return rows * (rows[..., 3:] > 0)


def by_converter(tmp_path, source, camera=CAMERA, extra=()):
    (tmp_path / "track.json").write_text(json.dumps({"frameRate": 30, "frames": [camera] * 2}))
    splatlib.convert(source, tmp_path / "still.webp", "--camera-track", tmp_path / "track.json", "--resolution", f"{SIDE}x{SIDE}",
                     "--camera-near", "0.002", "--background", "0,0,0,0", *extra)
    return picture(tmp_path / "still.0000.webp")


def by_film(tmp_path, moments, cameras=None, **more):
    folder = tmp_path / "film"
    folder.mkdir(exist_ok=True)
    plan = {"width": SIDE, "height": SIDE, "near": 0.002, "background": {"r": 0, "g": 0, "b": 0, "a": 0}, "shutter": 0, "track": cameras or [CAMERA] * len(moments),
            "moments": [m if isinstance(m, list) else [m] * 3 for m in moments], "out": str(folder / "f"), **more}
    render.film_moving(plan, folder)
    return [picture(folder / f"f.{i:04d}.png") for i in range(len(moments))]


def moving(tmp_path, splat, rig, name="tracked.motion", **more):
    splatlib.write_ply(tmp_path / "splat.ply", splat)
    save(tmp_path / name, rig, 16, ROOM["size"], ROOM["middle"], **more)
    return {"splat": str(tmp_path / "splat.ply"), "rig": str(tmp_path / name)}


# ---- where everything is, and when ----


def test_a_moment_of_a_movement():
    splat = coloured(ball(2000))
    rig = bending(raw(splat))
    assert np.array_equal(movelib.at_frame(splat, rig, 0).rows, splat.rows)
    spin = [splat.names.index(f"rot_{i}") for i in range(4)]
    for t in (1, 4):
        places, turns = posed(rig, raw(splat), t)
        there = movelib.at_frame(splat, rig, t)
        assert np.allclose(raw(there), places, atol=1e-6) and np.allclose(there.rows[:, spin], times(turns, splat.rows[:, spin].astype(float)), atol=1e-6)
    before, between, after = (raw(movelib.at_frame(splat, rig, t)) for t in (2, 2.5, 3))
    assert np.abs(between - (before + after) / 2).max() < 0.1 * np.abs(after - before).max()  # on a bow, not a line
    assert np.array_equal(movelib.at_frame(splat, rig, 9).rows, movelib.at_frame(splat, rig, 4).rows)
    with pytest.raises(SystemExit, match="another version"):
        movelib.at_frame(splat.kept(np.arange(2000) < 100), rig, 0)


@pytest.mark.parametrize("shutter", [0, 0.5])
def test_which_moment_every_picture_shows(shutter):
    for again in ("start over", "back and forth", "stop at the end"):
        for count, frames, rate, fps in ((190, 33, 16, 30), (60, 2, 24, 24), (300, 17, 8, 60), (10, 1, 16, 30)):
            shown = np.array(movelib.moments(count, fps, frames, rate, again, shutter))
            assert shown.shape == (count, 3) and shown.min() >= 0 and shown.max() <= frames - 1
            low, high = np.sort(shown, axis=1)[:, [0, 2]].T
            assert (high - low <= shutter * rate / fps + 1e-9).all() and (low <= shown[:, 1]).all() and (shown[:, 1] <= high).all()
    middle = lambda again: np.array(movelib.moments(12, 16, 5, 16, again))[:, 1].tolist()
    assert middle("start over") == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]
    assert middle("back and forth") == [0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3]
    assert middle("stop at the end") == [0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4]


def test_a_film_lasts_whole_movements():
    assert movelib.period(33, 16, "start over") == 33 / 16 and movelib.period(33, 16, "back and forth") == 4
    assert movelib.whole(6, 4) == 8 and movelib.whole(5.9, 4) == 4 and movelib.whole(1, 4) == 4


# ---- the stage, without a graphics card ----


def job(tmp_path, motion=None):
    (tmp_path / "finish").mkdir()
    splat = coloured(ball(300))
    splatlib.write_ply(tmp_path / "finish/splat.ply", splat)
    (tmp_path / "finish/splat.json").write_text(json.dumps(ABOUT))
    (tmp_path / "finish/result.json").write_text(json.dumps({"outputs": {"splat": "finish/splat.ply", "about": "finish/splat.json"}, "metrics": {}}))
    if motion is None:
        return
    (tmp_path / "motion").mkdir()
    outputs = {}
    if motion != "skipped":
        save(tmp_path / "motion/tracked.motion", bending(raw(splat)), 16, ROOM["size"], ROOM["middle"])
        outputs["tracked"] = "motion/tracked.motion"
    if motion == "remade":
        with zipfile.ZipFile(tmp_path / "motion/remade.zip", "w") as bundle:
            for i in range(5):
                bundle.writestr(f"frame_{i + 1:04d}.spz", b"NGSP" + bytes([4, 0, 0, 0, 10 + i, 1, 0, 0]) + bytes(20))
        outputs["remade"] = "motion/remade.zip"
    (tmp_path / "motion/result.json").write_text(json.dumps({"outputs": outputs, "metrics": {"skipped": True} if motion == "skipped" else {}}))


@pytest.fixture
def drawn(monkeypatch):
    """Stand-ins for the converter and film.mjs that note what they were asked and draw grey pictures."""
    asked = {}

    def pictures(folder, count):
        for i in range(count):
            Image.new("RGBA", (16, 16), (90, 90, 90, 255)).save(folder / f"frame.{i:04d}.webp")

    def convert(*args, **more):
        asked["converter"] = (list(map(str, args)), more)
        pictures(args[1].parent, len(json.loads(open(args[args.index("--camera-track") + 1]).read())["frames"]))

    def film_moving(plan, folder):
        asked["film"] = plan
        pictures(folder, len(plan["track"]))

    monkeypatch.setattr(render, "convert", convert)
    monkeypatch.setattr(render, "graphics_card", lambda: "1")
    monkeypatch.setattr(render, "graphics_card_name", lambda: "NVIDIA GeForce")
    monkeypatch.setattr(render, "film_moving", film_moving)
    return asked


@pytest.mark.parametrize("motion, params", [(None, {}), ("skipped", {}), ("tracked", {"version": "still"})])
@pytest.mark.parametrize("blur", [False, True])
def test_a_still_splat_is_filmed_as_ever(tmp_path, drawn, motion, params, blur):
    job(tmp_path, motion)
    done = run(render, tmp_path, "render", {**params, "blur": blur, "background": "transparent" if blur else "#101014", "format": "webm", "seconds": 1.0})
    folder = tmp_path / "render"
    assert "film" not in drawn
    assert drawn["converter"] == (
        [str(tmp_path / "finish/splat.ply"), str(folder / "_frames/frame.webp"), "--camera-track", str(folder / "track.json"), "--resolution", "1080x1080",
         "--camera-near", "0.001600", "--background", "0,0,0,0" if blur else "0.062745,0.062745,0.078431,1.000000", *(["--shutter", "0.5"] if blur else [])],
        {"gpu": "1", "timeout": 3600})
    track = json.loads((folder / "track.json").read_text())
    expected = render.camera_track(done["params"], ABOUT, 1.0)
    assert track == {"frameRate": 30, "frames": expected} and len(expected) == 30
    assert done["metrics"] == {"frames": 30, "size": [1080, 1080], "transparent": blur, "warning": None}


@pytest.mark.parametrize("move", ["turntable", "swing", "rise", "push in", "by hand"])
def test_a_moving_splat_is_filmed_with_room_and_to_its_end(tmp_path, drawn, move):
    job(tmp_path, "tracked")
    keys = json.dumps([{"position": [i, 0.5, 3], "target": [0, 0, 0], "fov": 30} for i in range(3)])
    done = run(render, tmp_path, "render", {"move": move, "keys": keys, "blur": True, "seconds": 1.0, "background": "transparent", "format": "prores"})
    plan = drawn["film"]
    assert "converter" not in drawn and len(plan["track"]) == len(plan["moments"]) == done["metrics"]["frames"] == round(3 * 5 / 16 * 30)
    assert plan["track"] == render.camera_track({**done["params"], "seconds": 3 * 5 / 16}, ROOM, 1.0)
    assert plan["near"] == pytest.approx(1.6 / 500) and plan["shutter"] == 0.5 and plan["gpu"] == "NVIDIA GeForce"
    assert plan["background"] == {"r": 0, "g": 0, "b": 0, "a": 0} and done["metrics"]["transparent"] and "video" in done["outputs"]
    assert done["params"]["seconds"] == 1.0, "what the user chose stays"


def test_the_camera_goes_along_with_who_walks(tmp_path, drawn):
    """Four metres ahead with a little sway: as large as on the spot, always in the middle, and seen crossing only by hand."""
    job(tmp_path, "tracked")
    count = 300
    ahead = np.linspace(0, 4, 48)
    shifts = np.column_stack([0.03 * np.sin(np.arange(48) * 1.5), 0 * ahead, ahead])[:, None]
    rig = Rig(np.tile([1.0, 0, 0, 0], (48, 1, 1)), shifts, np.zeros((count, 4), np.uint8), np.tile(np.array([255, 0, 0, 0], np.uint8), (count, 1)))
    save(tmp_path / "motion/tracked.motion", rig, 16, [1, 1, 5], [0, 0, -2])
    told = {"outputs": {"tracked": "motion/tracked.motion"}, "metrics": {"follow": "skeleton"}, "params": {"place": "travels"}}
    (tmp_path / "motion/result.json").write_text(json.dumps(told))
    # It stands on the floor and beside the middle, so that its axes cannot be mixed up unnoticed.
    points = raw(splatlib.read_ply(tmp_path / "finish/splat.ply")) * [0.3, 1, 0.3] + [0.4, -0.6, 0]
    splatlib.write_ply(tmp_path / "finish/splat.ply", coloured(points * splatlib.TO_WORLD))
    run(render, tmp_path, "render", {"seconds": 6.0, "blur": True})
    plan = drawn["film"]
    largest = 0
    for view, (_, at, _) in zip(plan["track"], plan["moments"], strict=True):
        eye, target = np.array(view["position"]), np.array(view["target"])
        there = (points + [np.interp(at, range(48), row) for row in shifts[:, 0].T]) * splatlib.TO_WORLD
        look = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(look, [0, 1, 0]) / np.linalg.norm(np.cross(look, [0, 1, 0]))
        side, high = ((there - eye) @ v / ((there - eye) @ look) / np.tan(np.radians(view["fov"] / 2)) for v in (right, np.cross(right, look)))
        assert max(abs(side).max(), abs(high).max()) < 1, at
        largest = max(largest, abs(high).max())
    assert largest > 0.6
    assert plan["cuts"] == [89], "the movement begins anew once, and the camera jumps with it"
    # Planned by hand, the camera stays where it was put.
    keys = json.dumps([{"position": [i, 0.5, 3], "target": [0, 0, 0], "fov": 30} for i in range(3)])
    run(render, tmp_path, "render", {"move": "by hand", "keys": keys, "seconds": 6.0})
    assert drawn["film"]["track"][0]["position"] == [0, 0.5, 3] and drawn["film"]["cuts"] == []


def test_endings_and_re_made_frames(tmp_path, drawn):
    job(tmp_path, "remade")
    done = run(render, tmp_path, "render", {"version": "re-made", "again": "stop at the end", "seconds": 1.0, "format": "png"})
    plan = drawn["film"]
    assert done["metrics"]["frames"] == 30 and plan["moments"][-1] == [4, 4, 4] and plan["most"] == 270 and len(plan["pack"]["parts"]) == 5
    assert "rig" not in plan and plan["background"]["a"] == 1 and done["metrics"]["warning"] is None


def test_missing_re_made_frames_are_said(tmp_path, drawn):
    job(tmp_path, "tracked")
    done = run(render, tmp_path, "render", {"version": "re-made", "background": "transparent", "seconds": 0.5})
    assert "rig" in drawn["film"] and "no re-made frames" in done["metrics"]["warning"] and "MP4" in done["metrics"]["warning"]


def test_re_made_frames_deleted_by_free_space(tmp_path, drawn):
    job(tmp_path, "remade")
    (tmp_path / "motion/remade.zip").unlink()
    done = run(render, tmp_path, "render", {"version": "re-made", "seconds": 0.5})
    assert "rig" in drawn["film"] and "no re-made frames" in done["metrics"]["warning"]


# ---- on the graphics card ----


@needs_card
def test_the_film_looks_as_the_converter_draws_it(tmp_path):
    splat = coloured(ball(4000))
    rig = bending(raw(splat))
    moments = [0, 2, 2.5, 4]
    film = by_film(tmp_path, moments, **moving(tmp_path, splat, rig))
    for t, drawn in zip(moments, film):
        splatlib.write_ply(tmp_path / "there.ply", movelib.at_frame(splat, rig, t))
        still = by_converter(tmp_path, tmp_path / "there.ply")
        # Colours of see-through pixels are of no account.
        apart = np.abs(drawn * (drawn[..., 3:] > 8) - still * (still[..., 3:] > 8))
        assert np.array_equal(drawn, still) if t == 0 else np.percentile(apart, 99.9) <= 1 and apart.mean() < 0.01, t
    assert np.abs(film[3] - film[0]).mean() > 5


@needs_card
@pytest.mark.parametrize("bands", [1, 2, 3])
@pytest.mark.parametrize("comments", [[], ["comment SplatRenderMode: mip"]])
def test_shine_turns_along(tmp_path, bands, comments):
    splat = coloured(ball(3000), bands)
    splat.comments = comments
    spun = Rotation.from_rotvec([0.3, -1.1, 0.5])
    # In the file x and y point the other way.
    turn = quaternions(np.stack([np.eye(3), np.diag([-1, -1, 1.0]) @ spun.as_matrix() @ np.diag([-1, -1, 1.0])]))[:, None]
    rig = Rig(turn, np.zeros((2, 1, 3)), np.zeros((3000, 4), np.uint8), np.tile(np.array([255, 0, 0, 0], np.uint8), (3000, 1)))
    rest, _ = by_film(tmp_path, [0, 1], **moving(tmp_path, splat, rig))
    assert np.array_equal(rest, by_converter(tmp_path, tmp_path / "splat.ply"))
    # Turned with a camera that has gone round as far: the same picture, but for the camera's own upright.
    ahead = np.array(CAMERA["position"], dtype=float)
    level = Rotation.from_rotvec([0, 0.9, 0])
    turn[1, 0] = quaternions(level.as_matrix() * np.outer([-1, -1, 1], [-1, -1, 1]))
    film = by_film(tmp_path, [0, 1], [CAMERA, {**CAMERA, "position": level.apply(ahead).tolist()}], **moving(tmp_path, splat, rig))
    assert np.array_equal(film[0], rest) and np.abs(film[1] - rest)[rest[..., 3] > 8].mean() < 0.05


@needs_card
def test_blur_is_the_mean_of_the_moments(tmp_path):
    splat = coloured(ball(3000))
    files = moving(tmp_path, splat, bending(raw(splat)))
    black = {"r": 0, "g": 0, "b": 0, "a": 1}
    blurred = by_film(tmp_path, [[1.0, 2.0, 3.0]] * 2, shutter=0.5, background=black, **files)[0]
    parts = by_film(tmp_path, (1 + (np.arange(32) + 0.5) / 16).tolist(), background=black, **files)
    mean = 255 * np.mean([(p / 255) ** 2.2 for p in parts], axis=0) ** (1 / 2.2)  # light adds up, not the numbers in a file
    apart = np.abs(blurred - mean)
    assert apart.mean() < 0.5 and np.percentile(apart, 99) < 4 and np.abs(parts[16] - mean).mean() > 2
    # Nothing moves: as sharp as without.
    still = by_film(tmp_path, [[2.0, 2.0, 2.0]] * 2, shutter=0.5, background=black, **files)[0]
    assert np.abs(still - by_film(tmp_path, [2], background=black, **files)[0]).max() <= 1


@needs_card
@pytest.mark.parametrize("version", ["3", "4"])
def test_re_made_frames_come_from_the_zip(tmp_path, version):
    with zipfile.ZipFile(tmp_path / "remade.zip", "w") as bundle:
        for i, count in enumerate((2000, 3500, 1200)):
            splatlib.write_ply(tmp_path / "a.ply", coloured(ball(count), seed=i))
            splatlib.convert("--spz-version", version, tmp_path / "a.ply", tmp_path / f"{i}.spz")
            bundle.write(tmp_path / f"{i}.spz", f"frame_{i + 1:04d}.spz", zipfile.ZIP_DEFLATED if i == 1 else zipfile.ZIP_STORED)
    pack, most = render.pack_of(tmp_path / "remade.zip")
    assert most == 3500
    film = by_film(tmp_path, [0, 0.4, 0.6, 2, 1], pack=pack, most=most)
    stills = [by_converter(tmp_path, tmp_path / f"{i}.spz") for i in range(3)]
    for drawn, which in zip(film, (0, 0, 1, 2, 1)):
        assert np.array_equal(drawn, stills[which])


@needs_card
def test_the_whole_stage_films_a_moving_splat(tmp_path):
    job(tmp_path, "tracked")
    done = run(render, tmp_path, "render", {"seconds": 0.5, "fps": 24, "resolution": 540, "format": "webm", "background": "transparent", "again": "back and forth"})
    assert done["metrics"]["frames"] == 12 and done["metrics"]["warning"] is None
    seen = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames,width", "-of", "csv=p=0", str(tmp_path / done["outputs"]["video"])], capture_output=True, text=True)
    assert seen.stdout.strip() == "540,12"
    assert picture(tmp_path / "render/poster.png")[..., 3].max() > 200 and not (tmp_path / "render/_frames").exists()


@needs_card
def test_what_film_says_when_it_fails(tmp_path):
    splat = coloured(ball(500))
    files = moving(tmp_path, splat, bending(raw(splat)))
    splatlib.write_ply(tmp_path / "splat.ply", splat.kept(np.arange(500) < 400))
    with pytest.raises(SystemExit, match="another version of this splat"):
        by_film(tmp_path, [0], **files)
