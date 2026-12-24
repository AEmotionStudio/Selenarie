"""A person as they were filmed (stages/place/filmed*.py). The models themselves are not run."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from conftest import STAGES, load
from PIL import Image

sys.path[:0] = [str(STAGES / "place"), str(STAGES / "body")]
import export_moving  # noqa: E402
import filmed  # noqa: E402
import filmed_fit  # noqa: E402
import filmed_views  # noqa: E402
import marks  # noqa: E402

place, finish = load("place"), load("finish")


def standing(moments=3, high=400, wide=600, left=250, right=320, top=80, bottom=360):
    solid = np.zeros((moments, high, wide), np.uint8)
    solid[:, top:bottom, left:right] = 255
    return solid


def test_the_part_of_the_picture_has_the_person_in_it():
    left, top, size = filmed.window(standing())
    tall = size * filmed.HIGH / filmed.WIDE
    assert left < 250 and left + size > 320 and top < 80 and top + tall > 360
    assert np.isclose(left + size / 2, 285) and np.isclose(top + tall / 2, 220)
    assert np.isclose(280 / tall, 1 - 2 * filmed.EDGE)
    # Spread arms decide instead, and then the part reaches beyond the picture.
    left, top, size = filmed.window(standing(left=0, right=600))
    assert left < 0 and left + size > 600 and top < 0


def test_a_part_beyond_the_picture_is_filled_with_paper():
    picture = Image.new("RGB", (100, 100), (200, 0, 0))
    seen = np.asarray(filmed.cut(picture, (-50.0, -50.0, 200.0), (0, 0, 200)))
    assert seen.shape == (filmed.HIGH, filmed.WIDE, 3)
    assert tuple(seen[5, 5]) == (0, 0, 200) and tuple(seen[352, 352]) == (200, 0, 0)  # 100 of 200 is the middle of the picture


def test_a_short_film_goes_there_and_back():
    order = filmed.there_and_back(50)
    assert len(order) == filmed.MOMENTS and list(order[:50]) == list(range(50)) and list(order[49:52]) == [49, 48, 47]
    assert np.abs(np.diff(order)).max() == 1 and (filmed.there_and_back(filmed.MOMENTS) == np.arange(filmed.MOMENTS)).all()


def test_others_in_the_picture_are_left_out():
    solid = standing()
    solid[:, 100:300, 500:560] = 255  # somebody else
    alone = filmed.near(solid, np.tile([250.0, 80, 320, 360], (3, 1)))
    assert (alone == standing()).all()


def test_film_outlines_and_lens_are_cut_alike(tmp_path):
    files = []
    for i in range(48):
        picture = np.full((400, 600, 3), 90, np.uint8)
        picture[80:360, 250 + i : 320 + i] = (200, 40, 40)
        files.append(tmp_path / f"{i:03d}.png")
        Image.fromarray(picture).save(files[-1])
    solid = np.stack([standing(1, left=250 + i, right=320 + i)[0] for i in range(48)])
    lens = np.tile([[700.0, 0, 300], [0, 700, 200], [0, 0, 1]], (48, 1, 1))
    # A corner of the first red box, two metres before the camera.
    corner = np.linalg.inv(lens[0]) @ [250, 80, 1] * 2
    given = {"names": np.array(["a"]), "lens": lens, "found": np.tile([250.0, 80, 1], (48, 17, 1)), "marks": np.zeros((48, 1, 3)), "before": np.tile(corner, (48, 1, 1))}
    assert filmed.prepare(files, solid, given, tmp_path) == 280
    made, there = np.load(tmp_path / "solid.npy"), np.load(tmp_path / "marks.npz")
    assert made.shape == (filmed.MOMENTS, filmed.HIGH, filmed.WIDE) and there["lens"].shape == (filmed.MOMENTS, 3, 3)
    rows, columns = np.flatnonzero((made[0] > 127).any(axis=1)), np.flatnonzero((made[0] > 127).any(axis=0))
    spot = there["lens"][0] @ there["before"][0, 0]
    assert np.allclose(spot[:2] / spot[2], [columns[0], rows[0]], atol=2) and np.allclose(there["found"][0, 5, :2], [columns[0], rows[0]], atol=2)
    # The film really has all its frames, in the right order.
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "film.mkv"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    film = np.frombuffer(raw, np.uint8).reshape(-1, filmed.HIGH, filmed.WIDE, 3)
    assert len(film) == filmed.MOMENTS
    for t in (0, 30, 47, 60, 120):
        red = np.flatnonzero((film[t, 640, :, 0] > 150))
        assert abs(red[0] - np.flatnonzero(made[t, 640] > 127)[0]) <= 1, t


def test_the_first_camera_ends_up_in_front():
    view = np.eye(4)
    view[:3, :3] = [[0, 0, 1], [0, -1, 0], [1, 0, 0]]  # looks along x, from the side of minus x
    view[:3, 3] = -view[:3, :3] @ [-3.0, 1.0, 0.5]
    matrix = filmed.facing([{"world_to_camera": view.tolist()}], [0, 1, 0.5])
    eye = matrix[:3, :3] @ [-3.0, 1.0, 0.0]
    assert np.allclose(eye, [0, 1, 3], atol=1e-6) and np.isclose(np.linalg.det(matrix), 1)


def test_long_films_are_read_in_pieces_without_a_difference():
    torch.manual_seed(0)
    layers = torch.nn.Sequential(torch.nn.Conv3d(2, 3, 3, padding=1), torch.nn.SiLU(inplace=True), torch.nn.Conv3d(3, 4, (3, 4, 4), stride=(1, 2, 2), padding=1), torch.nn.SiLU(inplace=True),
                                 torch.nn.Conv3d(4, 4, 3, padding=1), torch.nn.SiLU(inplace=True))
    x = torch.randn(1, 2, 31, 8, 8)
    before = x.clone()
    with torch.no_grad():
        for cut in (1, 7, 24, 31, 50):
            assert torch.allclose(filmed_views.in_pieces(layers, x, cut), layers(before.clone()), atol=1e-6), cut
    assert (x == before).all()


def cameras(many=6, away=3.0):
    """Around a person who stands in the middle, looking at them from one metre up."""
    views = []
    for a in np.arange(many) * 2 * np.pi / many:
        eye = np.array([away * np.sin(a), 1.0, away * np.cos(a)])
        ahead = -np.array([np.sin(a), 0, np.cos(a)])
        right = np.cross(ahead, [0, 1, 0])
        turn = np.stack([right, np.cross(ahead, right), ahead])
        views.append(np.column_stack([turn, -turn @ eye]))
    return torch.tensor(np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]]) @ np.stack(views)).float()


def outlines(points, views):
    """The pixels that some points cover."""
    out = torch.zeros(len(views), 100, 100)
    pixel, fits = filmed_fit.seen_at(points, views, 100, 100)
    for v in range(len(views)):
        out[v, pixel[v, fits[v], 1], pixel[v, fits[v], 0]] = 1
    return torch.nn.functional.max_pool2d(out[:, None], 3, 1, 1)[:, 0]


def test_the_space_inside_all_outlines_is_filled():
    views = cameras()
    ball = torch.randn(20000, 3)
    ball = ball / ball.norm(dim=1, keepdim=True) * 0.3 * torch.rand(20000, 1) ** (1 / 3) + torch.tensor([0, 1.0, 0])
    seen = outlines(ball, views)
    points = filmed_fit.hull(seen, views, torch.tensor([-1.0, 0, -1]), torch.tensor([1.0, 2, 1]))
    away = (points - torch.tensor([0, 1.0, 0])).norm(dim=1)
    assert len(points) > 5000 and away.max() < 0.48 and points.mean(0).sub(torch.tensor([0, 1.0, 0])).norm() < 0.02
    assert (filmed_fit.beside(points, seen, views) == 0).all()
    assert (filmed_fit.beside(torch.tensor([[0.9, 1.0, 0.0]]), seen, views) >= 2).all()


def test_splats_go_with_the_limb_they_lie_on():
    begin, end = torch.tensor([[0.0, 1, 0], [0.3, 0, 0]]), torch.tensor([[0.0, 2, 0], [0.3, 1, 0]])
    raised = (begin + torch.tensor([[0.0, 0.5, 0], [0, 0, 0]]), end + torch.tensor([[0.0, 0.5, 0], [0, 0, 0]]))
    points = torch.tensor([[0.03, 1.8, 0], [0.3, 0.2, 0.03]])
    moved = filmed_fit.carried(points, (begin, end), raised, torch.tensor([0.05, 0.05])) - points
    assert torch.allclose(moved, torch.tensor([[0.0, 0.5, 0], [0, 0, 0]]), atol=0.01)


def test_every_limb_has_its_marks():
    names = ["Hips", "Neck1", "Head"] + [side + part for side in ("Left", "Right") for part in (*marks.JOINTS.values(), "Eye", *(f"Hand{p}" for ps in marks.FINGERS.values() for p in ps))]
    at = {"Hips": (0, 0, 0), "Neck1": (0, 0.45, 0), "Head": (0, 0.58, 0.03), "Eye": (0.03, 0.63, 0.1), "Arm": (0.17, 0.42, 0), "ForeArm": (0.44, 0.42, 0), "Hand": (0.69, 0.42, 0), "Leg": (0.11, -0.08, 0),
          "Shin": (0.11, -0.49, 0), "Foot": (0.11, -0.88, 0)}
    joints = np.array([np.multiply(at.get(n.removeprefix("Left").removeprefix("Right"), (0.8, 0.42, 0)), (-1 if n.startswith("Right") else 1, 1, 1)) for n in names])
    skin = np.random.default_rng(0).uniform([-0.8, -0.95, -0.15], [0.8, 0.75, 0.22], (60000, 3))
    chosen = marks.choose(skin, joints, names)
    assert len(chosen) == 70 and {name for limb in filmed_fit.LIMBS for name in limb[:2]} <= set(chosen)
    where = marks.follow(chosen, skin[None], joints[None])[0]
    spot = {name: where[i] for i, name in enumerate(chosen)}
    assert spot["left-heel"][2] < spot["left-ankle"][2] < spot["left-big-toe-tip"][2] and spot["left-big-toe-tip"][0] < spot["left-small-toe-tip"][0]
    assert spot["right-ear"][0] < spot["nose"][0] < spot["left-ear"][0] and spot["left-olecranon"][2] < spot["left-cubital-fossa"][2]
    assert spot["left-acromion"][1] > spot["left-shoulder"][1]


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A job whose views are there already, with the fit replaced by three splats for each moment."""
    folder = tmp_path / "job"
    (folder / "input").mkdir(parents=True)
    out = folder / "place"
    out.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:size=90x160:rate=24:duration=3", str(folder / "input/walk.mp4")], check=True)
    params = {"walk": "input/walk.mp4", "moving": True, "filmed": "person"}
    (out / "params.json").write_text(json.dumps(params))
    monkeypatch.setattr(sys, "argv", ["run.py", "--job", str(folder)])
    monkeypatch.setattr(filmed_fit, "video", lambda path: np.zeros((filmed.MOMENTS, 4, 4, 3), np.uint8))
    asked = {}

    def fit(films, solid, views, lenses, where, names, steps, most, seed, tell):
        asked.update(films=films.shape, solid=solid.shape, marks=where.shape, steps=steps, most=most)
        n = 3 * films.shape[1]
        made = {"means": np.tile([[0.0, 0, 0], [0, 1.7, 0], [0.2, 1, 0]], (films.shape[1], 1)), "scales": np.full((n, 3), -4.0), "quats": np.tile([1.0, 0, 0, 0], (n, 1)), "opacities": np.full(n, 3.0), "sh0": np.zeros((n, 1, 3))}
        return made, np.repeat(np.arange(films.shape[1]), 3).astype(np.int32), {"psnr": 22.0, "moving": 3, "gpu_mib": 1}

    monkeypatch.setattr(filmed_fit, "fit", fit)
    for name in ("require_free_gpu", "require_free_memory"):
        monkeypatch.setattr(place.Stage, name, lambda *_, **__: None)
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = np.diag([1.0, -1, -1]), [0, 1, 3]
    work = tmp_path / "work"
    (work / "solid").mkdir(parents=True)
    (work / "cameras.json").write_text(json.dumps({"cameras": [{"world_to_camera": view.tolist(), "K": np.eye(3).tolist()}] * 2, "ring_center": [0, 1, 0]}))
    np.savez(work / "marks.npz", marks=np.zeros((filmed.MOMENTS, 1, 3)), names=np.array(["a"]))
    for i in range(2):
        (work / f"view_{i:02d}.mp4").write_bytes(b"x")
        np.save(work / "solid" / f"view_{i:02d}.npy", np.zeros((filmed.MOMENTS, 4, 4), np.uint8))
    filmed.pack_views(work, out / "views.zip", {"moments": 72, "tall": 200, "framing": "half_body", "peak_mib": 7000})
    stage = place.Stage(STAGES / "place")
    stage.keep("views.zip", stage.key_of("4danyone", folder / "input/walk.mp4", 0.0, 42))
    return folder, asked


def test_a_person_from_views_that_are_there_already(job):
    folder, asked = job
    place.main()
    done = json.loads((folder / "place/result.json").read_text())
    assert asked == {"films": (2, 72, 4, 4, 3), "solid": (2, 72, 4, 4), "marks": (72, 1, 3), "steps": 80, "most": 22000}
    assert done["metrics"]["model"] == "4danyone" and done["metrics"]["gpu_mib"] == 7000 and done["metrics"]["reused"]
    for part in ("3.0 seconds", "whole body", "small in the video"):
        assert part in done["metrics"]["warning"]
    assert "path" not in done["outputs"] and not (folder / "place/path.json").exists()
    with np.load(folder / "place/moments.npz") as file:
        assert len(file["frame"]) == 216 and int(file["frames"]) == 72 and float(file["fps"]) == 24
    assert Image.open(folder / "place/first.jpg").size == (90, 160) and not (folder / "place/_work").exists()
    # Standing on the floor, seen from around them and not from inside.
    (folder / "finish").mkdir()
    finish.main()
    about = json.loads((folder / "finish/splat.json").read_text())
    assert "path" not in about and np.isclose(about["size"][1], 1.7, atol=0.1)


def test_views_are_made_once(job, monkeypatch, tmp_path):
    folder, _ = job
    (folder / "place/views.zip.key").write_text("of another video")
    asked = []

    def helper(stage, home, command, step, span, wanted):
        """Leaves what each program would."""
        asked.append(step)
        work = folder / "place/_work"
        if wanted.name == "found.npz":
            np.savez(wanted, names=np.array(["a"]), lens=np.tile(np.eye(3), (72, 1, 1)), found=np.zeros((72, 17, 3)), marks=np.zeros((72, 1, 3)), before=np.zeros((72, 1, 3)), boxes=np.tile([20.0, 20, 70, 140], (72, 1)))
        elif wanted.name == "taken.npy":
            np.save(wanted, standing(72, 160, 90, 20, 70, 20, 140))
        elif step == "views":
            view = np.eye(4)
            view[2, 3] = 3
            (work / "cameras.json").write_text(json.dumps({"cameras": [{"world_to_camera": view.tolist(), "K": np.eye(3).tolist()}], "ring_center": [0, 1, 0], "framing": {"input_framing": {"label": "full_body"}}}))
            (work / "view_00.mp4").write_bytes(b"x")
        else:
            np.save(wanted, np.zeros((filmed.MOMENTS, 4, 4), np.uint8))
        return {"peak_mib": 6000} if step == "views" else {}

    monkeypatch.setattr(filmed, "helper", helper)
    place.main()
    done = json.loads((folder / "place/result.json").read_text())["metrics"]
    assert asked == ["look", "look", "views", "outlines"] and done["gpu_mib"] == 6000 and "reused" not in done and "whole body" not in done["warning"]
    place.main()  # another quality needs no new views
    assert len(asked) == 4 and json.loads((folder / "place/result.json").read_text())["metrics"]["reused"]


def test_a_place_leaves_no_views_behind(job, monkeypatch):
    folder, _ = job
    (folder / "place/params.json").write_text(json.dumps({"walk": "input/walk.mp4", "moving": True}))
    monkeypatch.setattr(place, "from_clip", lambda stage: None)
    place.main()
    assert not (folder / "place/views.zip").exists() and not (folder / "place/views.zip.key").exists()


def test_the_licence_goes_with_the_files():
    assert "non-commercial" in export_moving.made_with("filmed") and "non-commercial" not in export_moving.made_with("moments")
    assert "another order" in export_moving.notes("ply", 3, 24, follow="filmed") or export_moving.notes("ply", 3, 24, follow="filmed") == export_moving.notes("ply", 3, 24, follow="moments").replace("NeoVerse", "4DAnyone, CC BY-NC-SA 4.0: for non-commercial use")


def test_a_splat_just_outside_the_outline_is_noticed_only_when_asked_closely():
    views = cameras()
    column = torch.cartesian_prod(torch.linspace(-0.1, 0.1, 30), torch.linspace(0.5, 1.5, 60), torch.linspace(-0.1, 0.1, 30))
    seen = outlines(column, views)
    near = torch.tensor([[0.27, 1.0, 0.0]])
    assert filmed_fit.beside(near, seen, views)[0] == 0 and filmed_fit.beside(near, seen, views, filmed_fit.STRAY)[0] > 1
