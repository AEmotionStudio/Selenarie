import numpy as np
import pytest
from conftest import load, make_splat
from PIL import Image

import headlib
import splatlib

splat = load("splat")
RNG = np.random.default_rng(3)


def test_a_small_face_gets_a_head_of_its_own():
    face, subject = (480.0, 60.0, 70.0, 100.0), (350, 30, 700, 1000)
    box = headlib.head_box(face, subject)
    assert box == (385, 30, 645, 250)
    assert headlib.why_not(face, box, subject) is None
    assert "no face" in headlib.why_not(None, None, subject)
    assert "too small" in headlib.why_not((480, 60, 15, 20), box, subject)
    portrait = (100, 30, 900, 700)
    assert "enough" in headlib.why_not((400, 100, 250, 300), headlib.head_box((400, 100, 250, 300), portrait), portrait)


def test_no_face_in_a_plain_picture():
    pytest.importorskip("cv2")
    picture = Image.new("RGBA", (300, 700))
    picture.paste((200, 120, 40, 255), (50, 50, 250, 650))
    assert headlib.find_face(picture) is None


def test_the_crop_leaves_places_as_they_are():
    picture = Image.new("RGBA", (40, 60), (9, 8, 7, 255))
    out = headlib.cropped(picture, (10, 5, 20, 25))
    assert out.size == (40, 60) and out.getchannel("A").getbbox() == (10, 5, 20, 25)


def test_a_moved_splat_turns_and_grows():
    made = make_splat(RNG.normal(size=(50, 3)))
    turn = headlib.turn_between(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    out = headlib.moved(made, 2.0, turn, np.array([0.0, 1.0, 0.0]))
    assert np.allclose(out.points(), 2 * made.points() @ turn.T + [0, 1, 0], atol=1e-5)
    assert np.allclose(out.column("scale_0") - made.column("scale_0"), np.log(2), atol=1e-6)
    # Back again, the rotations included.
    back = headlib.moved(out, 0.5, turn.T, -0.5 * turn.T @ np.array([0.0, 1.0, 0.0]))
    assert np.allclose(np.abs(back.rows), np.abs(made.rows), atol=1e-5)


def figure(n, middle, size):
    """A coloured egg, every side with its own colours, so that there is only one way it fits a photo."""
    way = RNG.normal(size=(n, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    made = make_splat(way * np.asarray(size) + middle)
    colour = 0.5 + 0.4 * np.stack([np.sin(5 * way[:, 0]), np.sin(4 * way[:, 1] + 1), np.cos(6 * way[:, 0] * way[:, 1])], axis=1)
    for i in range(3):
        made.rows[:, made.names.index(f"f_dc_{i}")] = (colour[:, i] - 0.5) / headlib.SH0
    return made


def photo_of(made, view, size):
    xy, near = view.pixels(made.points())
    order = np.argsort(near)
    k = np.round(xy[order]).astype(int)
    out = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    for dx in (0, 1):
        for dy in (0, 1):
            out[k[:, 1] + dy, k[:, 0] + dx] = np.append(headlib.colours(made)[order] * 255, np.full((len(made), 1), 255), axis=1)
    return Image.fromarray(out, "RGBA")


def view_at(yaw, distance, zoom, middle):
    r = np.radians(yaw)
    z = np.array([np.sin(r), 0, np.cos(r)])
    axes = np.stack([np.cross([0, 1, 0], z), [0, 1, 0], z])
    return headlib.View(axes, distance * z, zoom, np.array(middle, dtype=float), 0.0)


def test_the_head_lands_where_the_photo_shows_it():
    """A body with a head, and the same head as a splat of its own: smaller, elsewhere, seen from another side."""
    pytest.importorskip("torch")
    skull = figure(40000, (0.0, 0.36, 0.0), (0.09, 0.12, 0.09))
    trunk = figure(60000, (0.0, -0.08, 0.0), (0.16, 0.38, 0.12))
    body = splatlib.Splat(skull.names, np.vstack([skull.rows, trunk.rows]))
    view = view_at(0, 3.0, 2400, (300, 500))
    photo = photo_of(body, view, (600, 1000))
    top_left, low_right = view.pixels(np.array([[-0.06, 0.44, 0.09], [0.06, 0.30, 0.09]]))[0]
    face = (*top_left, *(low_right - top_left))
    box = (200, 80, 400, 330)
    r = np.radians(90)
    quarter = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    alone = headlib.moved(skull, 3.0, quarter, np.array([0.05, -1.08, 0.02]))
    whole, fit = headlib.sharpened(body, {"yaw": 0, "pitch": 0}, alone, {"yaw": 90, "pitch": 0}, photo, face, (*box[:3], 300))
    assert whole is not None, fit
    seen, _ = view.pixels(whole.points()[-1000:])
    assert (seen[:, 1] < 300).all() and (np.abs(seen[:, 0] - 300) < 90).all()
    new = whole.points()[len(whole) - 5000:]
    egg = np.linalg.norm((new - [0, 0.36, 0]) / [0.09, 0.12, 0.09], axis=1)
    assert np.abs(egg - 1).mean() < 0.08, (np.abs(egg - 1).mean(), fit)


def test_a_wrong_head_is_refused():
    pytest.importorskip("torch")
    body = figure(30000, (0, 0, 0), (0.15, 0.45, 0.12))
    photo = photo_of(body, view_at(0, 3.0, 2400, (300, 500)), (600, 1000))
    stranger = figure(20000, (0, 0, 0), (0.3, 0.3, 0.3))
    for i in range(3):
        stranger.rows[:, stranger.names.index(f"f_dc_{i}")] *= -1
    whole, fit = headlib.sharpened(body, {"yaw": 0, "pitch": 0}, stranger, {"yaw": 0, "pitch": 0}, photo, (260, 160, 80, 110), (180, 130, 420, 380))
    assert whole is None and fit["head_colour"] > headlib.WORST_COLOUR


def test_the_head_is_made_from_its_own_picture(tmp_path, monkeypatch):
    Image.new("RGB", (8, 8), "red").save(tmp_path / "seen.png")
    Image.new("RGB", (8, 8), "blue").save(tmp_path / "head.png")
    said, asked = [], {}

    class Stage:
        out_dir = tmp_path

        def progress(self, step, fraction, message):
            said.append((fraction, message))

    def fake(picture, files, *, report, **given):
        asked.update(given, colour=picture.getpixel((0, 0)))
        report("sample", "step 1/2", 0.0)
        return figure(200, (0, 0, 0), (0.1, 0.1, 0.1)), [0.0, 1.0, 0.0, 0.0, 0.0]

    monkeypatch.setattr(splat.idollib, "make", fake)
    p = {"seed": 1, "steps": 2, "guidance": 3.0, "gaussians": 1000, "timeout_minutes": 1}
    camera = splat.make(Stage(), p, {}, "head", tmp_path / "head.ply", splat.HEAD_LABELS, (0.5, 1.0))
    assert asked == {"seed": 1, "steps": 2, "strength": 4.0, "splats": 1000, "colour": (0, 0, 255)}
    assert said == [(0.54, "Shaping the head: step 1/2")] and camera == {"yaw": 0.0, "pitch": 0.0}
    assert len(splat.read_ply(tmp_path / "head.ply")) == 200
    with pytest.raises(SystemExit, match="gave up after 0 minutes"):
        splat.make(Stage(), {**p, "timeout_minutes": 0}, {}, "head", tmp_path / "head.ply", splat.HEAD_LABELS, (0.5, 1.0))


def test_only_long_open_edges_are_rims():
    a, b = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 1, 120))
    sheet = np.stack([a.ravel(), b.ravel(), np.zeros(a.size)], axis=1)
    found = headlib.rims(sheet, 0.06, 0.5)
    assert len(found) and (np.minimum(found[:, :2], 1 - found[:, :2]).min(axis=1) < 0.03).all()
    way = RNG.normal(size=(60000, 3))
    ball = way / np.linalg.norm(way, axis=1, keepdims=True) * 0.5
    assert len(headlib.rims(ball, 0.06, 0.5)) == 0
    assert len(headlib.rims(sheet * 0.2, 0.06, 0.5)) == 0
