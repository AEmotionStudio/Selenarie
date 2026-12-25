import json
import math
import sys

import numpy as np
import pytest
from conftest import STAGES, load, make_splat
from PIL import Image

import splatlib

sys.path.insert(0, str(STAGES / "place"))
import around  # noqa: E402
import cameras  # noqa: E402
import cloud  # noqa: E402
import few  # noqa: E402
import one  # noqa: E402
import photos  # noqa: E402

place, finish, render, export = load("place"), load("finish"), load("render"), load("export")


def looking(at, to):
    """From the world, y up, to a camera there: x right, y down, z forward."""
    ahead = np.subtract(to, at) / np.linalg.norm(np.subtract(to, at))
    right = np.cross(ahead, [0, 1, 0])
    right /= np.linalg.norm(right)
    turn = np.stack([right, np.cross(ahead, right), ahead])
    return np.vstack([np.column_stack([turn, -turn @ at]), [0, 0, 0, 1]])


def room():
    """Cameras 1.5 m above the floor going round a room and looking at its middle, with points on floor and walls."""
    rng = np.random.default_rng(3)
    turn = np.linspace(0, 1.5 * np.pi, 40)
    eyes = np.column_stack([1.5 * np.sin(turn), np.full(40, 1.5), 1.5 * np.cos(turn)])
    floor = rng.uniform([-3, 0, -3], [3, 0, 3], (3000, 3))
    walls = rng.uniform([-3, 0, -3], [3, 2.5, 3], (3000, 3))
    walls[:, 0] = np.where(rng.random(3000) < 0.5, -3, 3)
    return eyes, np.stack([looking(e, [0, 0.8, 0]) for e in eyes]), np.concatenate([floor, walls])


def test_a_tilted_place_is_set_on_its_floor():
    eyes, views, points = room()
    # What COLMAP finds has any size, turn and origin.
    tilt = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    tilt *= np.sign(np.linalg.det(tilt))
    there = np.eye(4)
    there[:3, :3], there[:3, 3] = 0.37 * tilt, [4, -2, 9]
    moved = views @ np.linalg.inv(there)
    moved[:, :3] /= np.linalg.norm(moved[:, 0, :3], axis=1)[:, None, None]
    cloud = points @ there[:3, :3].T + there[:3, 3]
    matrix = cameras.upright(moved, cloud)
    at = cameras.eyes(moved) @ matrix[:3, :3].T + matrix[:3, 3]
    done = cloud @ matrix[:3, :3].T + matrix[:3, 3]
    assert np.allclose(at[:, 1], 1.5, atol=0.02)
    assert np.allclose(done[:3000, 1], 0, atol=0.02)
    assert np.allclose(np.linalg.norm(at[0] - at[20]), np.linalg.norm(eyes[0] - eyes[20]), rtol=0.02)
    ahead = matrix[:3, :3] @ moved[0, 2, :3]
    assert ahead[2] < 0 and abs(ahead[0]) < 1e-6  # the first picture looks away from us
    lenses = np.broadcast_to([[800.0, 0, 400], [0, 800, 300], [0, 0, 1]], (40, 3, 3))
    way = cameras.path(moved, lenses, [600] * 40, cloud, matrix)
    assert 2 < len(way) <= 24 and np.allclose(way[0]["position"], at[0], atol=0.15)
    assert all(29 < key["fov"] < 42 for key in way)  # the photos saw 41 degrees, which a wide film cuts to 32; none shows more of the ceiling
    for key in way:
        assert abs(key["position"][1] - 1.5) < 0.05 and np.linalg.norm(np.subtract(key["target"], key["position"])) > 0.4


def test_a_walk_ahead_opens_the_view_as_more_is_known():
    """Nothing beside the first pictures is known, so a wider view of them would have empty edges."""
    eyes = np.column_stack([np.zeros(40), np.full(40, 1.5), -np.linspace(0, 12, 40)])
    views = np.stack([looking(e, e + [0, 0, -1]) for e in eyes])
    points = np.random.default_rng(6).uniform([-3, 0, -18], [3, 3, 0], (3000, 3))
    lens = lambda wide, high, long: np.broadcast_to([[long, 0, wide / 2], [0, long, high / 2], [0, 0, 1.0]], (40, 3, 3))  # noqa: E731
    fov = [key["fov"] for key in cameras.path(views, lens(1280, 720, 960.0), [720] * 40, points, np.eye(4))]  # 41 degrees
    assert cameras.EDGE * 41 < fov[0] < 41.1 and fov[-1] == cameras.WIDE and all(b >= a - 0.01 and b - a < 4 for a, b in zip(fov, fov[1:]))
    # Whatever the shape of the photos and of the film made from them, the film begins with no more than the first photo shows.
    for wide, high in ((720, 1280), (1600, 1200), (1500, 1000), (1200, 1200)):
        for long in (1156.0, 2200.0):
            keys = cameras.path(views, lens(wide, high, long), [high] * 40, points, np.eye(4))
            tall = np.tan(np.radians(keys[0]["fov"] / 2))
            seen = np.array([tall * splatlib.film_shape(wide / high)[1] / (wide / 2 / long), tall / (high / 2 / long)])
            assert 0.9 < seen.max() < 1.03, (wide, high, long, seen)
    # An upright photo among the others makes no jump.
    mixed = lens(1600, 1200, 1600.0).copy()
    mixed[2:5, 0, 2] = 600
    fov = [key["fov"] for key in cameras.path(views, mixed, [1600 if 2 <= i < 5 else 1200 for i in range(40)], points, np.eye(4))]
    assert np.abs(np.diff(fov)).max() < 4


def unseen(key: dict, aspect: float, views: np.ndarray, lenses: np.ndarray, away: float) -> float:
    """The share of a film picture that no photo shows, for things at one distance."""
    at, front = np.array(key["position"]), np.array(key["target"]) - key["position"]
    front = front / np.linalg.norm(front)
    right = np.cross(front, [0, 1.0, 0])
    right /= np.linalg.norm(right)
    tall, line = math.tan(math.radians(key["fov"] / 2)), np.linspace(-1, 1, 21)
    x, y = (v.reshape(-1, 1) for v in np.meshgrid(line, line))
    spots = at + away * (front + x * tall * aspect * right + y * tall * np.cross(right, front))
    there = np.einsum("nij,kj->nki", views[:, :3, :3], spots) + views[:, None, :3, 3]
    deep = np.maximum(there[..., 2:], 1e-6)
    middle = lenses[:, None, [0, 1], [2, 2]]
    inside = (there[..., 2] > 0) & (np.abs(there[..., :2] / deep * lenses[:, None, [0, 1], [0, 1]]) < middle).all(-1)
    return 1 - inside.any(0).mean()


@pytest.mark.parametrize("down, first", [(0, 1), (20, 1), (30, 1), (0, 2)])
def test_a_walk_shows_nothing_that_was_not_photographed(down, first):
    """Also with the camera held downwards, and when the first pictures were taken with a longer lens."""
    eyes = np.column_stack([np.zeros(40), np.full(40, 1.5), -np.linspace(0, 6, 40)])
    views = np.stack([looking(e, e + [0, -math.tan(math.radians(down)), -1]) for e in eyes])
    points = np.random.default_rng(6).uniform([-3, 0, -12], [3, 3, 0], (3000, 3))
    lenses = np.tile(np.array([[1156.0, 0, 800], [0, 1156, 600], [0, 0, 1]]), (40, 1, 1))
    lenses[:10, [0, 1], [0, 1]] *= first
    way = cameras.path(views, lenses, [1200] * 40, points, np.eye(4))
    away = float(np.median(np.linalg.norm(points - eyes[0], axis=1)))
    for key in (way[0], way[len(way) // 2], way[-1]):
        for far in (0.5, 1, 2):
            assert unseen(key, 16 / 9, views, lenses, far * away) < 0.05, (key, far)


@pytest.mark.parametrize("size", [(1200, 1200), (1200, 1600), (900, 1600), (1600, 1200)])
def test_a_film_wider_than_the_photos_has_no_empty_sides(tmp_path, size):
    render = load("render")
    Image.new("RGB", size).save(tmp_path / "first.jpg")
    long, means = 1200.0, np.random.default_rng(7).uniform([-2, -2, 2], [2, 2, 8], (500, 3))
    way = one.path(means, long, size, np.eye(4))
    for aspect in (16 / 9, 1.0, 9 / 16):
        tall = math.tan(math.radians(render.narrowed(way, tmp_path / "first.jpg", aspect)[0]["fov"] / 2))
        assert max(tall * aspect / (size[0] / 2 / long), tall / (size[1] / 2 / long)) < 1, aspect


def test_a_film_of_one_photo_shows_most_of_it():
    means = np.random.default_rng(7).uniform([-2, -2, 2], [2, 2, 8], (500, 3))
    for wide, high in ((1536, 864), (1600, 1200), (1200, 1200), (1200, 1600), (900, 1600)):
        for times in (0.8, 2.4, 5.0):  # up to 180 mm, as on film
            long = times * max(wide, high)
            tall = math.tan(math.radians(one.path(means, long, (wide, high), np.eye(4))[0]["fov"] / 2))
            seen = [tall * splatlib.film_shape(wide / high)[1] / (wide / 2 / long), tall / (high / 2 / long)]
            assert 0.85 < max(seen) < 1, (wide, high, times, seen)


def test_a_straight_walk_with_a_lowered_camera_stays_level():
    rng = np.random.default_rng(4)
    eyes = np.column_stack([rng.normal(0, 0.03, 40), 1.5 + rng.normal(0, 0.03, 40), -np.linspace(0, 12, 40)])
    views = np.stack([looking(e, e + [rng.normal(0, 0.02), -0.25, -1]) for e in eyes])
    points = rng.uniform([-3, 0, -14], [3, 0, 0], (3000, 3))
    matrix = cameras.upright(views, points)
    at = eyes @ matrix[:3, :3].T + matrix[:3, 3]
    assert abs(at[0, 1] - at[-1, 1]) < 0.3  # over 12 metres


def test_a_way_ends_where_the_pictures_jump():
    points = np.random.default_rng(1).uniform(-5, 5, (200, 3))
    eyes = np.array([[0.2 * i + (30 if i >= 20 else 0), 1.5, 0] for i in range(30)])
    views = np.stack([looking(e, e + [0, 0, -1]) for e in eyes])
    lenses = np.broadcast_to(np.diag([500.0, 500, 1]), (30, 3, 3))
    way = cameras.path(views, lenses, [500] * 30, points, np.eye(4))
    assert max(k["position"][0] for k in way) < 5


def test_fitted_splats_land_where_the_cameras_saw_them():
    rng = np.random.default_rng(2)
    means = rng.normal(size=(50, 3)).astype(np.float32)
    made = {"means": means, "sh0": np.zeros((50, 1, 3)), "opacities": np.r_[np.full(49, 2.0), -9.0],
            "scales": np.tile(np.log([0.3, 0.1, 0.01]), (50, 1)), "quats": rng.normal(size=(50, 4))}
    matrix = np.eye(4)
    turn = finish.turned(1, 70)
    matrix[:3, :3], matrix[:3, 3] = 2 * turn, [1, 2, 3]
    splat = place.as_splat(made, matrix)
    assert len(splat) == 49  # the faint one is gone
    assert np.allclose(splat.points(), means[:49] @ matrix[:3, :3].T + matrix[:3, 3], atol=1e-4)
    # Its longest side turns with it.
    w, x, y, z = (made["quats"][0] / np.linalg.norm(made["quats"][0]))
    long = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    w, x, y, z = (float(splat.column(f"rot_{i}")[0]) for i in range(4))
    now = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]) * splatlib.TO_WORLD
    assert abs(abs(now @ (turn @ long)) - 1) < 1e-4
    assert np.allclose(np.exp(splat.column("scale_0")), 0.6, atol=1e-4)


def test_frames_are_sharp_and_spread_over_the_way():
    sharp = np.ones(100)
    sharp[7::10] = 5
    assert photos.picked(sharp, np.ones(100), 10) == list(range(7, 100, 10))
    still = np.r_[np.zeros(50), np.ones(50)]  # standing still for the first half
    assert sum(i < 50 for i in photos.picked(np.ones(100), still, 20)) <= 3
    assert photos.picked(np.ones(5), np.ones(5), 10) == [0, 1, 2, 3, 4]


def test_photos_are_upright_small_enough_and_sorted_by_lens(tmp_path):
    given = tmp_path / "given"
    given.mkdir()
    turned = Image.Exif()
    turned[0x0112] = 6
    Image.new("RGB", (3200, 2400)).save(given / "001.jpg")
    Image.new("RGB", (3200, 2400)).save(given / "002.jpg", exif=turned)
    Image.new("RGB", (640, 480)).save(given / "003.png")
    (given / "note.txt").write_text("no photo")
    assert photos.prepare(given, tmp_path / "out") == 3
    sizes = {p.name: (p.parent.name, Image.open(p).size) for p in (tmp_path / "out").rglob("*.jpg")}
    assert [sizes[f"00{i}.jpg"][1] for i in (1, 2, 3)] == [(1600, 1200), (1200, 1600), (640, 480)]
    assert len({folder for folder, _ in sizes.values()}) == 3


def finished(tmp_path, params):
    """A place through the finish stage: a room with a lamp hanging on its own."""
    points = np.concatenate([room()[2], np.random.default_rng(0).normal([0, 2, 0], 0.02, (30, 3))])
    (tmp_path / "place").mkdir()
    splatlib.write_ply(tmp_path / "place/raw.ply", make_splat(points))
    way = [{"position": [0, 1.5, 2 - i], "target": [0, 1.5, 1 - i], "fov": 60} for i in range(4)]
    (tmp_path / "place/path.json").write_text(json.dumps(way))
    (tmp_path / "place/result.json").write_text(json.dumps({"outputs": {"splat": "place/raw.ply", "path": "place/path.json"}, "metrics": {"camera": None, "model": None}}))
    from test_splats import run
    run(finish, tmp_path, "finish", params)
    return points, json.loads((tmp_path / "finish/splat.json").read_text())


def test_a_place_keeps_its_loose_things_and_its_way(tmp_path):
    points, about = finished(tmp_path, {"turn": 90.0})
    assert len(splatlib.read_ply(tmp_path / "finish/splat.ply")) == len(points)
    matrix = np.array(about["matrix"]).reshape(4, 4).T
    assert np.allclose(about["path"][0]["position"], matrix[:3, :3] @ [0, 1.5, 2] + matrix[:3, 3], atol=1e-3)
    page = export.page_settings(about)["cameras"][0]["initial"]
    assert page == about["path"][0]
    assert export.page_settings(about)["startMode"] == "animTrack"
    track = export.page_settings(about)["animTracks"][0]["keyframes"]
    assert len(track["times"]) == 4 and len(track["values"]["position"]) == 12 and track["values"]["position"][:3] == page["position"]


def test_the_walk_is_even_and_stays_on_the_way():
    x = np.concatenate([np.linspace(0, 0.5, 30), np.linspace(0.6, 4, 12)])  # slowly at first
    views = np.stack([looking([v, 1.5, 0], [v, 1.5, -1]) for v in x])
    lenses = np.broadcast_to(np.diag([500.0, 500, 1]), (len(x), 3, 3))
    keys = cameras.path(views, lenses, [500] * len(x), np.random.default_rng(1).uniform(-5, 5, (200, 3)), np.eye(4))
    about = {"path": keys, "size": [1, 1, 1], "middle": [0, 0, 0]}
    p = {"move": "walk", "reverse": False, "seconds": 4, "fps": 25}
    steps = np.diff([k["position"][0] for k in render.camera_track(p, about, 16 / 9)])
    assert (steps > 0).all() and steps.max() < 2 * steps.mean()
    back = render.camera_track({**p, "reverse": True}, about, 16 / 9)
    assert np.allclose(back[0]["position"], keys[-1]["position"]) and np.allclose(back[-1]["position"], keys[0]["position"])


def test_the_collision_mesh_of_a_place_leaves_the_background_out(tmp_path):
    near, far = room()[2], np.random.default_rng(0).normal(size=(500, 3)) * 5 + [0, 0, -300]
    splatlib.write_ply(tmp_path / "a.ply", make_splat(np.concatenate([near, far])))
    way = [{"position": [0, 1.5, z]} for z in (2, 0, -2)]
    cell = export.ground(tmp_path / "a.ply", {"path": way}, tmp_path / "b.ply")
    kept = splatlib.read_ply(tmp_path / "b.ply").points()
    assert 0.05 <= cell < 0.1 and 3000 < len(kept) <= len(near) and kept[:, 2].min() > -10


def test_one_photo_is_levelled_by_its_floor():
    rng = np.random.default_rng(6)
    level = rng.uniform([-3, 0, -8], [3, 0, -1], (3000, 3))  # a floor, with things on it, in world axes
    things = rng.uniform([-3, 0, -8], [3, 2, -4], (2000, 3))
    view = looking([0, 1.6, 0], [0, 0.6, -2.5])  # held at 1.6 m, looking down
    seen = np.concatenate([level, things]) @ view[:3, :3].T + view[:3, 3]
    matrix = one.upright(seen, np.ones(len(seen)))
    done = seen @ matrix[:3, :3].T + matrix[:3, 3]
    assert np.abs(done[:3000, 1]).max() < 0.12 and abs(matrix[1, 3] - 1.6) < 0.05
    assert np.allclose(done[:, [0, 2]], np.concatenate([level, things])[:, [0, 2]], atol=0.15)
    way = one.path(seen, 1000, (1600, 1000), matrix)
    assert way[0] == way[-1] and np.allclose(way[0]["position"], [0, matrix[1, 3], 0], atol=1e-3)
    reach = max(np.linalg.norm(np.subtract(k["position"], way[0]["position"])) for k in way)
    assert 0.1 < reach < 0.4 * np.percentile(seen[:, 2], 10)


def test_without_a_floor_one_photo_stays_as_it_was_held():
    sky = np.random.default_rng(1).normal([0, -20, 50], 5, (2000, 3))
    matrix = one.upright(sky, np.ones(2000))
    assert np.allclose(matrix[:3, :3], np.diag([1, -1, -1])) and 0.3 <= matrix[1, 3] <= 3


def test_the_made_up_way_begins_at_the_photo_and_goes_round():
    level = around.turned(0, -20)
    track = around.way("all around", level)
    assert len(track) == around.VIEWS and np.allclose(track[0][0], level) and not track[0][1].any()
    ahead = np.array([-turn[:, 2] for turn, _ in track])
    yaw = np.unwrap(np.arctan2(ahead[:, 0], -ahead[:, 2]))
    assert (np.diff(yaw) > 0).all() and abs(np.degrees(yaw[-1]) - 345) < 1
    assert abs(ahead[12, 1]) < 0.1 and abs(ahead[0, 1] + np.sin(np.radians(20))) < 1e-6
    assert all(abs(turn[1, 0]) < 1e-9 for turn, _ in track)  # never held aslant
    walk = around.way("walk ahead", level)
    assert walk[-1][1][2] == -1 and np.allclose(around.path(walk, 3, 1.5, 50)[-1]["position"], [walk[-1][1][0] * 3, 1.5, -3], atol=1e-3)
    assert len(around.path(track, 3, 1.5, 50)) == around.VIEWS + 1
    q = around.quaternion(level)  # w first
    assert np.allclose(q, [np.cos(np.radians(10)), -np.sin(np.radians(10)), 0, 0])


def test_the_lens_comes_from_the_photo_when_it_is_known():
    picture = Image.new("RGB", (1536, 1024))
    assert abs(one.lens_of(picture, {0xA405: 36}) / one.lens_of(picture, {}) - 36 / one.LENS) < 1e-6
    assert abs(one.lens_of(picture, {0xA405: 36}) - 1536) < 1


def test_colours_that_change_with_the_angle_turn_with_the_place():
    rng = np.random.default_rng(4)
    tilts, turn = rng.normal(size=(5, 3, 3)), np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))

    def seen(tilts, way):  # as every splat viewer reckons it
        return few.TILT * (-way[1] * tilts[:, 0] + way[2] * tilts[:, 1] - way[0] * tilts[:, 2])

    way = np.array([0.6, -0.48, 0.64])
    assert np.allclose(seen(few.turned(tilts, turn), turn @ way), seen(tilts, way))
    made = {"means": rng.normal(size=(5, 3)), "sh0": np.zeros((5, 1, 3)), "shN": tilts, "opacities": np.ones(5), "scales": np.zeros((5, 3)), "quats": np.tile([1.0, 0, 0, 0], (5, 1))}
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = 2 * turn, [1, 2, 3]
    splat = place.as_splat(made, matrix)
    assert np.allclose(splat.points(), 2 * made["means"] @ turn.T + [1, 2, 3], atol=1e-5)
    # In the file red comes first with all three, then green, then blue; and its y and x point the other way.
    rest = np.stack([splat.column(f"f_rest_{i}") for i in range(9)], axis=1).reshape(5, 3, 3).transpose(0, 2, 1)
    assert np.allclose(seen(rest, np.diag([-1, -1, 1]) @ turn @ way), seen(tilts, way), atol=1e-5)


def test_more_photos_than_fit_are_thinned_evenly():
    files = [f"{i:03}" for i in range(100)]
    assert few.chosen(files[:7]) == files[:7] and few.chosen(files[:few.MOST]) == files[:few.MOST]
    some = few.chosen(files)
    assert len(some) == few.MOST and some[0] == "000" and some[-1] == "099"
    assert few.needs(few.MOST) < 9500


def test_a_place_made_at_once(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    (tmp_path / "input/photos").mkdir(parents=True)
    (tmp_path / "place").mkdir()
    for i in range(3):
        Image.new("RGB", (80, 60), (50 * i, 90, 90)).save(tmp_path / f"input/photos/{i:03}.jpg")
    _, views, points = room()
    n = len(points)
    asked = {}

    def make(pictures, tell):
        asked["sizes"] = [p.size for p in pictures]
        made = {"means": points, "sh0": np.zeros((n, 1, 3)), "shN": np.ones((n, 3, 3)), "opacities": np.full(n, 2.0), "scales": np.full((n, 3), -3.0), "quats": np.tile([1.0, 0, 0, 0], (n, 1))}
        return made, views[[0, 5, 10]], np.broadcast_to([[80.0, 0, 40], [0, 80, 30], [0, 0, 1]], (3, 3, 3)), {"gpu_mib": 5}

    monkeypatch.setattr(few, "make", make)
    monkeypatch.setattr(cloud, "make", lambda made, views, lenses, pictures, sizes: (asked.update(cloud=(len(views), sizes)), (np.asarray(points, np.float32), np.full((n, 3), 7, np.uint8)))[1])
    (tmp_path / "place/params.json").write_text(json.dumps({"photos": "input/photos", "method": "at once"}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path)])
    place.main()
    result = json.loads((tmp_path / "place/result.json").read_text())
    assert asked["sizes"] == [(80, 60)] * 3
    assert result["metrics"]["model"] == "zipsplat" and result["metrics"]["placed"] == 3 and result["metrics"]["warning"] is None
    splat = splatlib.read_ply(tmp_path / "place/raw.ply")
    assert asked["cloud"] == (3, [(80, 60)] * 3)
    if n >= 1000:  # fewer are no cloud
        dots, _ = splatlib.read_points(tmp_path / result["outputs"]["points"])
        assert np.allclose(dots, splat.points(), atol=1e-4)
    assert "f_rest_8" in splat.names and abs(np.percentile(splat.points()[:, 1], 2)) < 0.1
    assert not (tmp_path / "place/_work").exists()


def test_an_unlucky_start_is_tried_again():
    class Model:
        def __init__(self, count, error):
            self.count, self.error = count, error

        def num_reg_images(self):
            return self.count

        def compute_mean_reprojection_error(self):
            return self.error

    def attempts(*results, total=100):
        seeds = []

        def fit_together(seed):
            seeds.append(seed)
            return results[seed] and Model(*results[seed])

        best = cameras.best_fit(fit_together, total)
        return best and (best.count, best.error), len(seeds)

    assert attempts((100, 0.4)) == ((100, 0.4), 1)
    assert attempts((2, 0.4), None, (97, 0.5)) == ((97, 0.5), 3)  # stuck twice
    assert attempts((100, 1.0), (98, 0.4)) == ((98, 0.4), 2)  # a bent place
    assert attempts((100, 1.0), (60, 0.4)) == ((60, 0.4), 2)  # better half of the way than a bent one
    assert attempts((100, 1.0), (98, 0.9), (100, 1.2)) == ((98, 0.9), 3)  # shaky pictures: it has to do
    assert attempts((7, 0.4), (12, 0.4), total=12) == ((12, 0.4), 2)  # half of them, but too few for a place
    assert attempts((40, 0.4), (30, 0.3), (41, 0.5)) == ((40, 0.4), 3)  # some pictures do not belong
    assert attempts(None, None, None, None, None) == (None, cameras.ATTEMPTS)
