import json
import shutil
import subprocess
import sys
import tomllib

import numpy as np
import pytest
from conftest import STAGES, load, make_splat, needs_converter

import splatlib

finish, render, splat, export = load("finish"), load("render"), load("splat"), load("export")
RNG = np.random.default_rng(1)


def ball(n, middle=(0, 0, 0), radius=0.4):
    way = RNG.normal(size=(n, 3))
    return way / np.linalg.norm(way, axis=1, keepdims=True) * radius * RNG.random((n, 1)) ** (1 / 3) + np.asarray(middle)


def run(module, tmp_path, stage, params):
    (tmp_path / stage).mkdir(exist_ok=True)
    (tmp_path / stage / "params.json").write_text(json.dumps(params))
    import sys
    old, sys.argv = sys.argv, ["run.py", "--job", str(tmp_path)]
    try:
        module.main()
    finally:
        sys.argv = old
    return json.loads((tmp_path / stage / "result.json").read_text())


def test_ply_round_trip(tmp_path):
    made = make_splat(ball(500))
    splatlib.write_ply(tmp_path / "a.ply", made)
    back = splatlib.read_ply(tmp_path / "a.ply")
    assert back.names == made.names and np.array_equal(back.rows, made.rows)
    data = (tmp_path / "a.ply").read_bytes()
    (tmp_path / "short.ply").write_bytes(data[:-10])
    with pytest.raises(SystemExit, match="too early"):
        splatlib.read_ply(tmp_path / "short.ply")


def test_specks_go_and_the_shape_stays():
    points = np.vstack([ball(20000), ball(15, (0.9, 0.9, 0), 0.01), ball(2000, (0, 0.75, 0), 0.1)])
    share = finish.parts(points, np.full(len(points), 0.9))
    assert (share[:20000] > 0.5).all()
    assert (share[20000:20015] < finish.SPECK).all()
    assert (share[20015:] > finish.SPECK).all()  # a separate part, such as a halo, is no speck


def test_edits_are_checked():
    good = {"op": "box", "matrix": np.eye(4).ravel().tolist()}
    assert finish.read_edits("") == [] and len(finish.read_edits(json.dumps([good]))) == 1
    for bad in ("{", "{}", json.dumps([{**good, "op": "x"}]), json.dumps([{**good, "matrix": [1]}]), json.dumps([{**good, "op": "lasso", "outline": [[0, 0]]}])):
        with pytest.raises(SystemExit):
            finish.read_edits(bad)


def test_the_page_and_the_stage_cut_the_same(tmp_path):
    if not shutil.which("node"):
        pytest.skip("no node")
    points = ball(3000).astype(np.float32)
    # A camera at (0.3, 0.2, 2) looking along -z, and a star with a dent.
    view = np.array([[2, 0, 0, -0.6], [0, 2, 0, -0.4], [0, 0, -1, 1], [0, 0, -1, 2]], dtype=float)
    star = [[0.0, 0.3], [0.1, 0.05], [0.3, 0.0], [0.05, -0.05], [0.0, -0.3], [-0.2, 0.0]]
    box = np.array([[4, 0.5, 0, 0.1], [0, 3, 0, 0], [0, 0, 3, -0.2], [0, 0, 0, 1]], dtype=float)
    edits = [{"op": "lasso", "matrix": view.T.ravel().tolist(), "outline": star}, {"op": "box", "matrix": box.T.ravel().tolist()}]
    (tmp_path / "in.json").write_text(json.dumps({"points": points.ravel().tolist(), "edits": edits}))
    script = f"""
      import {{ deleted }} from {json.dumps(str(STAGES.parent / "app/ui/src/lib/splat.ts"))};
      import fs from "node:fs";
      const {{ points, edits }} = JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / "in.json"))}));
      console.log(JSON.stringify(edits.map((e) => [...deleted(new Float32Array(points), e)])));"""
    page = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True).stdout)
    for edit, out in zip(edits, page):
        keep = finish.after_edits(points.astype(np.float64), [edit])
        assert 0 < keep.sum() < len(points)
        assert np.array_equal(keep, np.array(out) == 0)


@needs_converter
def test_finish_turns_sizes_and_places(tmp_path):
    # Longer along x than along anything else, with a marker on its +x end.
    points = ball(20000) * [1.0, 0.5, 0.5]
    (tmp_path / "splat").mkdir()
    splatlib.write_ply(tmp_path / "splat" / "raw.ply", make_splat(points))
    # The photo was taken from +x: that end has to face the viewer afterwards.
    (tmp_path / "splat" / "result.json").write_text(json.dumps({"outputs": {"splat": "splat/raw.ply"}, "metrics": {"camera": {"yaw": 90.0, "pitch": 5.0}, "model": "idol"}}))
    run(finish, tmp_path, "finish", {"size": 2.0})
    about = json.loads((tmp_path / "finish/splat.json").read_text())
    done = splatlib.read_ply(tmp_path / "finish/splat.ply").points()
    assert len(done) == len(points)
    matrix = np.array(about["matrix"]).reshape(4, 4).T
    assert np.allclose(points @ matrix[:3, :3].T + matrix[:3, 3], done, atol=2e-4)  # what the viewer relies on
    assert done[points[:, 0].argmax()][2] == pytest.approx(1.0, abs=0.05)
    assert max(about["size"]) == pytest.approx(2.0, abs=1e-3) and about["size"][2] == max(about["size"])
    assert np.percentile(done[:, 1], 0.05) == pytest.approx(0.0, abs=1e-2)
    # One half cut away by hand, in the axes of the unfinished splat.
    box = np.diag([2.0, 2.0, 2.0, 1.0])
    box[0, 3] = -1.0  # keeps x from 0 to 1
    result = run(finish, tmp_path, "finish", {"edits": json.dumps([{"op": "box", "matrix": box.T.ravel().tolist()}])})
    assert result["metrics"]["splats"] == int((points[:, 0] >= 0).sum()) == len(points) - result["metrics"]["removed_by_hand"]


@needs_converter
def test_an_imported_splat_stays_where_it_is(tmp_path):
    points = ball(5000, (3, 1, 2))
    (tmp_path / "input").mkdir()
    splatlib.write_ply(tmp_path / "input" / "splat.ply", make_splat(points))
    run(finish, tmp_path, "finish", {"splat": "input/splat.ply"})
    assert np.allclose(splatlib.read_ply(tmp_path / "finish/splat.ply").points(), points, atol=1e-5)


@pytest.mark.parametrize("move", ["turntable", "swing", "rise", "push in"])
@pytest.mark.parametrize("shape", ["square", "wide", "tall"])
def test_the_camera_keeps_all_of_it_in_the_picture(move, shape):
    about = {"size": [1.0, 0.4, 0.7], "middle": [0.2, 0.2, -0.1]}
    p = {"seconds": 2.0, "fps": 24, "move": move, "reverse": False, "fov": 30.0, "height": 12.0, "closeness": 1.0, "keys": ""}
    width, height = render.frame_size(shape, 720)
    track = render.camera_track(p, about, width / height)
    assert len(track) == 48
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * about["size"] + about["middle"]
    furthest = 0.0
    for view in track:
        eye, target = np.array(view["position"]), np.array(view["target"])
        ahead = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(ahead, [0, 1, 0]); right /= np.linalg.norm(right)
        up, at = np.cross(right, ahead), corners - eye
        depth, half = at @ ahead, np.tan(np.radians(view["fov"] / 2))
        furthest = max(furthest, np.abs(at @ up / depth / half).max(), np.abs(at @ right / depth / half / (width / height)).max())
    # "push in" ends closer on purpose.
    assert furthest < (1.5 if move == "push in" else 1.0) and furthest > 0.5


def test_a_path_by_hand_goes_through_its_positions():
    keys = [{"position": [i, i * i, 3], "target": [0, i, 0], "fov": 30 + i} for i in range(4)]
    p = {"seconds": 31 / 30, "fps": 30, "move": "by hand", "reverse": False, "keys": json.dumps(keys)}
    track = render.camera_track(p, {}, 1.0)
    for i in range(4):
        assert np.allclose(track[10 * i]["position"], keys[i]["position"]) and track[10 * i]["fov"] == pytest.approx(30 + i)
    with pytest.raises(SystemExit, match="at least two"):
        render.read_keys(json.dumps(keys[:1]))


def test_colours():
    assert render.colour("transparent") is None and render.colour("#fff") == (1, 1, 1) and render.colour("000080")[2] == pytest.approx(0.502, abs=1e-3)
    with pytest.raises(SystemExit):
        render.colour("bluish")


def test_the_graphics_card_is_picked_by_name():
    listing = "Detecting GPU adapters...\n[0] Intel(R) HD Graphics 630 (KBL GT2)\n[1] NVIDIA GeForce RTX 4070\nUse -g <index> to select"
    assert splatlib.pick_gpu(listing) == "1" and splatlib.pick_gpu("[0] AMD Radeon") is None


def test_the_photo_is_framed_with_room_around_it():
    from PIL import Image

    cutout = Image.new("RGBA", (600, 400))
    cutout.paste((255, 0, 0, 255), (100, 150, 300, 250))
    for margin in splat.MARGINS.values():
        seen = np.asarray(splat.framed(cutout, margin))
        assert seen.shape == (1024, 1024, 3)
        xs = np.nonzero(seen[:, :, 0].max(axis=0) > 128)[0]
        assert (xs[-1] - xs[0]) / 1024 == pytest.approx(1 / margin, abs=0.02) and abs(xs[0] + xs[-1] - 1023) < 12


def test_every_stage_describes_what_it_makes():
    shown = {"splat", "video", "image", "page", "file", "data", "motion", "sound"}
    for path in STAGES.glob("*/stage.toml"):
        manifest = tomllib.loads(path.read_text())
        assert all(o.get("label") and o.get("kind") in shown for o in manifest["outputs"]), path
        for s in manifest["settings"]:
            assert "choices" not in s or s["default"] in s["choices"], (path, s["key"])


@needs_converter
def test_the_converter_means_the_same_axes(tmp_path):
    points = ball(500, (0.1, 0.2, 0.3))
    splatlib.write_ply(tmp_path / "a.ply", make_splat(points))
    splatlib.convert(tmp_path / "a.ply", "-t", "1,2,3", tmp_path / "b.ply")
    assert np.allclose(splatlib.read_ply(tmp_path / "b.ply").points(), points + [1, 2, 3], atol=1e-5)
    for axis, turn in enumerate(np.eye(3) * 40):
        splatlib.convert(tmp_path / "a.ply", "-r", splatlib.triple(turn), tmp_path / "b.ply")
        assert np.allclose(splatlib.read_ply(tmp_path / "b.ply").points(), points @ finish.turned(axis, 40).T, atol=1e-5)


def write_table(path, columns, comments=()):
    """A PLY with columns of any kind: name -> (PLY type, numpy type, values)."""
    count = len(next(iter(columns.values()))[2])
    table = np.zeros(count, dtype=[(name, kind) for name, (_, kind, _) in columns.items()])
    for name, (_, _, values) in columns.items():
        table[name] = values
    header = ["ply", "format binary_little_endian 1.0", *comments, f"element vertex {count}", *(f"property {ply} {name}" for name, (ply, _, _) in columns.items()), "end_header"]
    path.write_bytes(("\n".join(header) + "\n").encode() + table.tobytes())


@needs_converter
def test_files_of_other_programs(tmp_path):
    (tmp_path / "input").mkdir()
    made = make_splat(ball(3000))
    columns = {name: ("float", "<f4", made.column(name)) for name in made.names}
    # An extra label, and the note that says how it has to be drawn.
    write_table(tmp_path / "input/a.ply", {**columns, "label": ("uchar", "u1", 7)}, ["comment SplatRenderMode: mip"])
    run(finish, tmp_path, "finish", {"splat": "input/a.ply", "clean": "off"})
    done = splatlib.read_ply(tmp_path / "finish/splat.ply")
    assert len(done) == 3000 and np.allclose(done.points(), made.points(), atol=1e-5)
    assert "comment SplatRenderMode: mip" in done.comments
    write_table(tmp_path / "input/b.ply", {name: columns[name] for name in "xyz"})
    with pytest.raises(SystemExit, match="point cloud"):
        run(finish, tmp_path, "finish", {"splat": "input/b.ply"})


def test_a_veil_is_no_speck():
    points = np.vstack([ball(5000), ball(5000, (2, 0, 0)), ball(8, (1, 1.5, 0), 0.01)])
    opacity = np.r_[np.full(5000, 0.9), np.full(5008, 0.07)]
    share = finish.parts(points, opacity, faint=True)
    assert (share[:10000] > finish.SPECK).all() and (share[10000:] < finish.SPECK).all()
    assert (finish.parts(points, opacity)[5000:] == 0).all()  # "one piece" keeps solid parts only


@needs_converter
def test_an_exported_spz_comes_back_upright(tmp_path):
    made = make_splat(ball(2000, (0.1, 0.7, 0.2)))
    (tmp_path / "input").mkdir()
    splatlib.write_ply(tmp_path / "input/a.ply", made)
    run(finish, tmp_path, "finish", {"splat": "input/a.ply"})
    run(export, tmp_path, "export", {key: key == "spz" for key in export.FILES} | {"moving_page": False})
    (tmp_path / "export/splat.spz").rename(tmp_path / "input/b.SPZ")
    run(finish, tmp_path, "finish", {"splat": "input/b.SPZ"})
    assert np.allclose(splatlib.read_ply(tmp_path / "finish/splat.ply").points(), made.points(), atol=0.001)


@needs_converter
def test_glass_of_a_splat_made_here_stays(tmp_path):
    # A solid body with a faint dome well above it, and a faint speck.
    points = np.vstack([ball(5000), ball(3000, (0, -3, 0)), ball(4, (3, 0, 0), 0.01)])
    made = make_splat(points)
    made.column("opacity")[5000:] = np.log(0.05 / 0.95)
    (tmp_path / "splat").mkdir()
    splatlib.write_ply(tmp_path / "splat/raw.ply", made)
    (tmp_path / "splat/result.json").write_text(json.dumps({"outputs": {"splat": "splat/raw.ply"}, "metrics": {"camera": {"yaw": 0.0, "pitch": 0.0}, "model": "idol"}}))
    run(finish, tmp_path, "finish", {})
    assert len(splatlib.read_ply(tmp_path / "finish/splat.ply")) == 8000
    run(finish, tmp_path, "finish", {"clean": "one piece"})
    assert len(splatlib.read_ply(tmp_path / "finish/splat.ply")) == 5000


@needs_converter
def test_the_photo_camera_turns_with_the_splat(tmp_path):
    (tmp_path / "splat").mkdir()
    splatlib.write_ply(tmp_path / "splat/raw.ply", make_splat(ball(2000)))
    (tmp_path / "splat/result.json").write_text(json.dumps({"outputs": {"splat": "splat/raw.ply"}, "metrics": {"camera": {"yaw": 30.0, "pitch": 10.0}, "model": "idol"}}))
    for turns in ({}, {"turn": 40.0}, {"tilt": 90.0}, {"turn": -120.0, "tilt": 25.0, "roll": 60.0}):
        run(finish, tmp_path, "finish", turns)
        about = json.loads((tmp_path / "finish/splat.json").read_text())
        matrix = np.array(about["matrix"]).reshape(4, 4).T[:3, :3]
        way = matrix @ splatlib.camera_at(30.0, 10.0, 1.0)
        assert np.allclose(splatlib.camera_at(**about["camera"], distance=1.0), way / np.linalg.norm(way), atol=1e-4)
        if set(turns) <= {"turn"}:
            assert about["camera"]["yaw"] == pytest.approx(turns.get("turn", 0.0), abs=1e-3)


def test_no_spoilt_spz():
    at = lambda size, middle=0.0: export.not_as_spz({"size": [size, size / 2, size / 2], "middle": [middle, 0, 0]})
    assert at(1.0) is None and at(0.1) is None and at(4000.0) is None
    assert "coarse" in at(0.05) and "reaches" in at(5000.0) and "reaches" in at(1.0, 3000.0)


def test_an_uncut_picture_is_refused(tmp_path):
    from PIL import Image

    (tmp_path / "input").mkdir()
    Image.new("RGBA", (80, 60), (200, 10, 10, 255)).save(tmp_path / "input/photo.png")
    with pytest.raises(SystemExit, match="no transparent background"):
        run(splat, tmp_path, "splat", {"image": "input/photo.png", "model": "idol"})


def test_a_converter_that_got_stuck_is_started_again(tmp_path, monkeypatch):
    tool, tries = tmp_path / "tool", tmp_path / "tries"
    tool.write_text(f'#!/bin/sh\necho x >> "{tries}"\n[ $(wc -l < "{tries}") -ge "$3" ] && echo made && exit 0\nexec sleep 60\n')
    tool.chmod(0o755)
    monkeypatch.setattr(splatlib, "CONVERTER", tool)
    monkeypatch.setattr(splatlib, "STUCK", 0.2)
    assert splatlib.convert("2").strip() == "made" and len(tries.read_text().split()) == 2
    tries.unlink()
    with pytest.raises(SystemExit, match="three times"):
        splatlib.convert("9")
    # One that is busy is left alone.
    tool.write_text(f"""#!/bin/sh\nexec "{sys.executable}" -c 'import time\nwhile time.process_time() < 1: pass\nprint("done")'\n""")
    assert splatlib.convert("1").strip() == "done"
