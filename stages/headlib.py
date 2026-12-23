"""A sharper head for a splat of a whole figure.

The splat models see one picture of about a thousand pixels. On a full-length photo the face is a small patch of
it and comes out as mush. So the head is cropped out of the photo and made into a splat of its own, and this
module puts it on the body: both splats are lined up with the same photo by their colours, which gives the
head's size and place, and the surface of the body's face tells how far away it belongs.

Only the front of the head is taken. The model guesses the back anew each time, and the body's back already
fits the body.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from splatlib import Splat, camera_at

FINDER = Path(__file__).resolve().parent / "assets" / "face_detection_yunet_2023mar.onnx"
SIDE = 1024  # the finder looks at the picture this large
SURE = 0.85  # score from which the finder's answer counts as a face; people got 0.91 to 0.94, and animals, whose heads were fine as they were, up to 0.78
SMALL = 2.0  # the head is worth making again if it is seen this many times larger alone
FEWEST_PIXELS = 24  # a face lower than this holds nothing to sharpen
WORST_COLOUR, WORST_DEPTH = 0.16, 0.12  # above these the head does not fit: mean colour error, and depth error as a share of the face's height
SH0 = 0.28209479177387814
BLURS = ((0.05, 100), (0.017, 100), (0.006, 120))  # blur of the photo as a share of the subject's height, and steps


def find_face(cutout) -> tuple[float, float, float, float] | None:
    """The largest face in the cut-out as left, top, width and height, or None."""
    import cv2
    from PIL import Image

    ground = Image.new("RGBA", cutout.size, (128, 128, 128, 255))
    ground.alpha_composite(cutout)
    share = min(1.0, SIDE / max(cutout.size))
    small = ground.convert("RGB").resize([max(32, round(v * share)) for v in cutout.size], Image.Resampling.LANCZOS)
    finder = cv2.FaceDetectorYN.create(str(FINDER), "", small.size, SURE, 0.3, 50)
    _, faces = finder.detect(np.ascontiguousarray(np.asarray(small)[:, :, ::-1]))
    if faces is None:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
    across, down = cutout.width / small.width, cutout.height / small.height
    return float(x * across), float(y * down), float(w * across), float(h * down)


def head_box(face, subject) -> tuple[int, int, int, int]:
    """Head and shoulders around a face, no further than the subject (left, top, right, bottom) reaches."""
    x, y, w, h = face
    size, middle = max(w, h), x + w / 2
    return (max(subject[0], round(middle - 1.3 * size)), max(subject[1], round(y - 0.9 * size)),
            min(subject[2], round(middle + 1.3 * size)), min(subject[3], round(y + h + 0.9 * size)))


def why_not(face, box, subject) -> str | None:
    """Why this head is not worth making again, or None when it is."""
    if face is None:
        return "no face was found"
    if face[3] < FEWEST_PIXELS:
        return "the face is too small in the photo"
    whole, head = max(subject[2] - subject[0], subject[3] - subject[1]), max(box[2] - box[0], box[3] - box[1])
    if whole < SMALL * head:
        return "the head already fills enough of the photo"
    return None


def subject_box(cutout) -> tuple[int, int, int, int]:
    return cutout.getchannel("A").point(lambda v: 255 * (v > 30)).getbbox() or (0, 0, *cutout.size)


def cropped(cutout, box):
    """The photo with everything outside the box see-through; places in it stay the same."""
    from PIL import Image

    out = Image.new("RGBA", cutout.size)
    out.paste(cutout.crop(box), box[:2])
    return out


def turn_of(r):
    import torch

    angle = r.norm() + 1e-9
    x, y, z = r / angle
    o = torch.zeros((), dtype=r.dtype, device=r.device)
    k = torch.stack([torch.stack([o, -z, y]), torch.stack([z, o, -x]), torch.stack([-y, x, o])])
    return torch.eye(3, dtype=r.dtype, device=r.device) + torch.sin(angle) * k + (1 - torch.cos(angle)) * k @ k


def turn_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest turn that takes direction ``a`` to direction ``b``."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + a @ b)


def on_top(xy: np.ndarray, near: np.ndarray, solid: np.ndarray, cell: float) -> np.ndarray:
    """For every splat, how near the nearest solid splat of its patch of the picture is."""
    k = np.floor(xy / cell).astype(np.int64)
    k -= k.min(axis=0)
    key = k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]
    top = np.full(int(key.max()) + 1, -np.inf)
    np.maximum.at(top, key[solid], near[solid])
    return top[key]


class View:
    """The camera of the photo, as found for one splat: x right, y up, z towards the camera, from the camera itself."""

    def __init__(self, axes: np.ndarray, eye: np.ndarray, zoom: float, middle: np.ndarray, error: float) -> None:
        self.axes, self.eye, self.zoom, self.middle, self.error = axes, eye, zoom, middle, error

    def inside(self, points: np.ndarray) -> np.ndarray:
        return (points - self.eye) @ self.axes.T

    def pixels(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Place in the photo, and nearness (minus the distance along the view)."""
        q = self.inside(points)
        return self.middle + self.zoom * q[:, :2] * [1, -1] / -q[:, 2:], q[:, 2]

    def ray(self, pixel) -> np.ndarray:
        x, y = (np.asarray(pixel, dtype=np.float64) - self.middle) / self.zoom
        return np.array([x, -y, -1.0])


def solid_ones(splat: Splat) -> np.ndarray:
    """The splats that make up the surface. Some splats are built from many faint ones, so half opaque is not always the measure."""
    opacity = splat.opacity()
    return opacity > np.clip(np.median(opacity), 0.1, 0.5)


def colours(splat: Splat) -> np.ndarray:
    return np.clip(0.5 + SH0 * np.stack([splat.column(f"f_dc_{i}") for i in range(3)], axis=1), 0, 1)


def find_view(splat: Splat, camera: dict[str, float], photo, device: str = "cpu") -> View:
    """The camera from which the splat covers the photo, starting from the side the model says it was taken from."""
    import torch
    from torch.nn import functional

    z = np.array(camera_at(camera["yaw"], camera["pitch"], 1.0))
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    axes = np.stack([x, np.cross(z, x), z])
    points, solid = splat.points().astype(np.float64) @ axes.T, solid_ones(splat)
    low, high = np.percentile(points[solid], [0.1, 99.9], axis=0)
    centre = (low + high) / 2
    left, top, right, bottom = subject_box(photo)
    tall = max(bottom - top, right - left)
    size = max(high[1] - low[1], high[0] - low[0])

    tensor = lambda v, grad=False: torch.tensor(v, dtype=torch.float32, device=device, requires_grad=grad)  # noqa: E731
    p, c = tensor(points - centre), tensor(colours(splat))
    # Only the subject and some room around it, at a size that is quick to blur.
    room = round(0.3 * tall)
    area = (left - room, top - room, right + room, bottom + room)
    share = min(1.0, 640 / tall)
    small = photo.crop(area).resize([round((area[2] - area[0]) * share), round((area[3] - area[1]) * share)])
    pixels = tensor(np.asarray(small, dtype=np.float32) / 255)
    pixels = torch.cat([pixels[..., :3] * pixels[..., 3:], pixels[..., 3:]], dim=-1).permute(2, 0, 1)[:, None]
    span = tensor([area[2] - area[0], area[3] - area[1]])
    corner, edges = tensor([area[0], area[1]]), tensor([left, top, right, bottom])

    turn, way = tensor([0.0, 0.0, 0.0], True), tensor(math.log(3.0 * size), True)
    zoom, shift = tensor(math.log(3.0 * tall), True), tensor([(left + right) / 2, (top + bottom) / 2], True)
    start = math.log(3.0 * size)
    rng = np.random.default_rng(0)

    def project(q):
        q = q @ turn_of(turn).T
        far = way.exp() - q[:, 2]
        return torch.stack([shift[0] + zoom.exp() * q[:, 0] / far, shift[1] - zoom.exp() * q[:, 1] / far], dim=1), -far

    def visible():
        with torch.no_grad():
            xy, near = (v.cpu().numpy() for v in project(p))
        seen = np.flatnonzero(solid & (near > on_top(xy, near, solid, tall / 150) - 0.012 * size))
        return torch.tensor(rng.choice(seen, min(8000, len(seen)), replace=False), device=device)

    for sigma, steps in BLURS:
        n = max(1, int(3 * sigma * tall * share))
        kernel = torch.exp(-(torch.arange(-n, n + 1, device=device) / (sigma * tall * share)) ** 2 / 2)
        kernel = (kernel / kernel.sum())[None, None]
        soft = functional.conv2d(functional.conv2d(pixels, kernel[..., None], padding=(n, 0)), kernel[:, :, None], padding=(0, n)).transpose(0, 1)
        fine = 1.0 if sigma > 0.02 else 0.35
        optimiser = torch.optim.Adam([{"params": [turn, way], "lr": 0.005 * fine}, {"params": [zoom], "lr": 0.004 * fine},
                                      {"params": [shift], "lr": 0.0015 * fine * tall}])
        for step in range(steps):
            if step % 40 == 0:
                chosen = visible()
            xy, _ = project(p[chosen])
            found = functional.grid_sample(soft, ((xy + 0.5 - corner) / span * 2 - 1)[None, None], align_corners=False)[0, :, 0].T
            error = (found[:, :3] - c[chosen]).abs().mean()
            # Colours alone would let the splat shrink into the middle of the photo, so it has to reach the edges too.
            reach = torch.cat([torch.quantile(xy, 0.003, dim=0), torch.quantile(xy, 0.997, dim=0)])
            # The distance is hard to tell from the width of the view, so it is held near the start.
            loss = error + (1 - found[:, 3]).mean() + (reach - edges).abs().mean() / tall * 2 + 0.02 * (way - start) ** 2 + 0.5 * (turn**2).sum()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        found_axes = turn_of(turn).cpu().numpy().astype(np.float64) @ axes
        eye = centre @ axes + float(way.exp()) * found_axes[2]
        return View(found_axes, eye, float(zoom.exp()), shift.cpu().numpy().astype(np.float64), float(error))


def moved(splat: Splat, scale: float, turn: np.ndarray, shift: np.ndarray) -> Splat:
    """The splat at ``scale * turn @ point + shift``, in world axes."""
    from scipy.spatial.transform import Rotation

    flip = np.diag([-1.0, -1.0, 1.0])  # a PLY has its y pointing down
    rows, at = splat.rows.copy(), splat.names.index
    rows[:, [at(k) for k in "xyz"]] = (scale * splat.points() @ turn.T + shift) @ flip
    spin = [at(f"rot_{i}") for i in range(4)]
    x, y, z, w = Rotation.from_matrix(flip @ turn @ flip).as_quat()
    a, b, c, d = rows[:, spin].T.astype(np.float64)
    rows[:, spin] = np.stack([w * a - x * b - y * c - z * d, w * b + x * a + y * d - z * c, w * c - x * d + y * a + z * b, w * d + x * c - y * b + z * a], axis=1)
    rows[:, [at(f"scale_{i}") for i in range(3)]] += math.log(scale)
    return Splat(splat.names, rows, splat.comments)


def surface(splat: Splat, view: View, box, cells: int = 14) -> np.ndarray:
    """How near the front of the splat is, over a grid on a box of the photo; NaN where there is nothing."""
    xy, near = view.pixels(splat.points())
    left, top, width, height = box
    k = np.floor((xy - [left, top]) / [width, height] * cells).astype(int)
    ok = solid_ones(splat) & (k >= 0).all(axis=1) & (k < cells).all(axis=1)
    out = np.full(cells * cells, -np.inf)
    np.maximum.at(out, k[ok, 1] * cells + k[ok, 0], near[ok])
    out[np.isinf(out)] = np.nan
    return out


def placed(body: Splat, body_view: View, head: Splat, head_view: View, face) -> tuple[Splat, float]:
    """The head where the photo shows it on the body, and how far their faces are apart as a share of the face's height."""
    middle = (face[0] + face[2] / 2, face[1] + face[3] / 2)
    theirs, ours = head_view.ray(middle), body_view.ray(middle)
    turn = turn_between(theirs, ours)
    here, there = surface(body, body_view, face), surface(head, head_view, face)
    both = ~np.isnan(here) & ~np.isnan(there)
    if both.sum() < 20:
        return head, math.inf
    far, near = -float(np.median(here[both])), -float(np.median(there[both]))
    for _ in range(3):
        scale = (far / body_view.zoom) / (near / head_view.zoom)
        # From the head's camera to the body's, so that the middle of the face stays on its pixel.
        shift = far * ours - scale * turn @ (near * theirs)
        whole = body_view.axes.T @ turn @ head_view.axes
        there_now = moved(head, scale, whole, body_view.eye + body_view.axes.T @ (shift - scale * turn @ head_view.axes @ head_view.eye))
        off = here - surface(there_now, body_view, face)
        off = off[~np.isnan(off)]
        far -= float(np.median(off))
    return there_now, float(np.median(np.abs(off - np.median(off)))) / (face[3] * far / body_view.zoom)


def faded(splat: Splat, share: np.ndarray) -> np.ndarray:
    """The rows of the splat with their opacity eased from none at 0 to all of it at 1."""
    rows, at, share = splat.rows.copy(), splat.names.index("opacity"), np.clip(share, 0.0, 1.0)
    opacity = np.clip(splat.opacity() * share * share * (3 - 2 * share), 1e-4, 1 - 1e-4)
    rows[:, at] = np.where(share < 1, np.log(opacity / (1 - opacity)), rows[:, at])
    return rows


def rims(points: np.ndarray, reach: float, shortest: float) -> np.ndarray:
    """Points on the long open edges of a surface: their neighbours all lie to one side. Ears and spots have short ones."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    cells = np.unique(np.floor(points / (reach / 4)).astype(np.int64), axis=0)
    centres = (cells + 0.5) * (reach / 4)  # evenly spread, whatever the splats are
    around = cKDTree(centres).query_ball_point(centres, reach, workers=4)
    lean = np.array([np.linalg.norm(centres[near].mean(axis=0) - c) for near, c in zip(around, centres)])
    edge = centres[lean > 0.33 * reach]
    # A rim once around the head and twice as wide as these cells has fewer points than this. More of them is a rough surface.
    if len(edge) > 27 * shortest / reach * 4:
        return edge[:0]
    if not len(edge):
        return edge
    pairs = cKDTree(edge).query_pairs(reach, output_type="ndarray")
    _, line = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(edge), len(edge))), directed=False)
    long = [i for i in np.unique(line) if np.linalg.norm(np.ptp(edge[line == i], axis=0)) >= shortest]
    return edge[np.isin(line, long)]


def joined(body: Splat, head: Splat, view: View, face, box) -> Splat:
    """The front of the head above the neck, and the body everywhere the head does not cover it."""
    from scipy.spatial import cKDTree

    (bxy, bz), (hxy, hz) = view.pixels(body.points()), view.pixels(head.points())
    solid_b, solid_h = solid_ones(body), solid_ones(head)
    left, top, width, height = face
    size = max(width, height)
    on_face = solid_b & (np.abs(bxy - [left + width / 2, top + height / 2]) < size / 2).all(axis=1)
    if not on_face.any():
        return body
    front = float(np.percentile(bz[on_face], 98))
    size *= -front / view.zoom  # from here on in the units of the splat
    pixel = -front / view.zoom
    neck = top + height * 1.22
    behind = front - 0.95 * size  # behind the ears
    band = 0.12 * size

    def depth_in(xy, z):
        """0 on the seam, 1 a band inside the part the head replaces."""
        return np.minimum.reduce([(neck - xy[:, 1]) * pixel, (xy[:, 0] - box[0]) * pixel - band / 2, (box[2] - xy[:, 0]) * pixel - band / 2, z - behind]) / band

    inb, inh = depth_in(bxy, bz), depth_in(hxy, hz)
    keep = inh > 0
    points_b, points_h = body.points(), head.points()
    # A lock of hair that the seam would cut off in mid-air, away from the body, is left out.
    edge = np.flatnonzero(keep & (inh < 4))
    if len(edge) and solid_b.any():
        keep[edge[cKDTree(points_b[solid_b]).query(points_h[edge], workers=4)[0] > 0.10 * size]] = False
    # The model often makes the front of the head as an open shell, with a beaded rim. The head ends before it.
    share = inh.copy()
    side = np.flatnonzero(keep & solid_h & (hz < front - 0.45 * size))
    edges = rims(points_h[side], 0.06 * size, 0.5 * size) if len(side) else side
    if len(edges):
        # The surface was cut at 0.45 and at the seam to look at it; that is no rim of its own.
        edge_at = view.pixels(edges)
        edges = edges[(edge_at[1] < front - 0.52 * size) & (edge_at[0][:, 1] < top + height) & (depth_in(*edge_at) > 0.5)]
    if len(edges):
        some = np.flatnonzero(keep & (hz < front - 0.40 * size))
        share[some] = np.minimum(share[some], (cKDTree(edges).query(points_h[some], workers=4)[0] / size - 0.015) / 0.025)
    keep &= share > 0
    cover = keep & solid_h & (share > 0.8)
    if cover.sum() < 500:
        return body
    away = np.full(len(body), np.inf)
    close = np.flatnonzero(inb > -1)
    away[close] = cKDTree(points_h[cover]).query(points_b[close], workers=4)[0]
    # What lies before the new face or just under its skin would show through, so that goes too.
    # Not near the seam, where the surface runs along the view and the patches would leave a dotted line.
    cell = 0.05 * size / pixel
    grid = {}
    for k, z in zip(map(tuple, np.floor(hxy[cover] / cell).astype(int)), hz[cover]):
        grid[k] = max(grid.get(k, -np.inf), z)
    hiding = np.array([z > grid.get(tuple(k), np.inf) - 0.15 * size for k, z in zip(np.floor(bxy[close] / cell).astype(int), bz[close])])
    gone = np.zeros(len(body), dtype=bool)
    gone[close] = (inb[close] > 0.9) & ((away[close] < 0.07 * size) | (hiding & (inb[close] > 2.5)))

    # Across the seam the head comes in gradually over the body, and only then does the body go. Splats lie in rows, so a plain cut looks beaded.
    rows, rest = faded(head, share), faded(body, np.where(gone, 2.0 - inb, 1.0))
    gone &= inb > 2
    # There it also takes on the colour of the body, measured broadly, so that an ear does not turn the colour of the hair beside it.
    dc = [body.names.index(f"f_dc_{i}") for i in range(3)]
    rng = np.random.default_rng(0)
    seam_b, seam_h = (np.flatnonzero((np.abs(depth - 0.5) < 1.5) & solid) for depth, solid in ((inb, solid_b), (inh, solid_h)))
    q = np.flatnonzero(keep & (inh < 3))
    if min(len(seam_b), len(seam_h)) > 100:
        seam_b, seam_h = (rng.choice(v, min(4000, len(v)), replace=False) for v in (seam_b, seam_h))
        far, i = cKDTree(points_b[seam_b]).query(points_h[q], k=64, workers=4)
        _, j = cKDTree(points_h[seam_h]).query(points_h[q], k=64, workers=4)
        change = np.clip(body.rows[seam_b][:, dc][i].mean(axis=1) - head.rows[seam_h][:, dc][j].mean(axis=1), -0.5, 0.5)
        weight = np.clip(1 - inh[q] / 3, 0, 1) * np.exp(-((far.mean(axis=1) / (1.5 * band)) ** 2))
        rows[np.ix_(q, dc)] += (change * weight[:, None]).astype(rows.dtype)
    return Splat(body.names, np.vstack([rest[~gone], rows[keep]]), body.comments)


def sharpened(body: Splat, body_camera, head: Splat, head_camera, cutout, face, box, device: str = "cpu") -> tuple[Splat | None, dict[str, float]]:
    """The body with the new head on it, or None when the two do not fit; and how well they fit."""
    view, alone = find_view(body, body_camera, cutout, device), find_view(head, head_camera, cropped(cutout, box), device)
    new, apart = placed(body, view, head, alone, face)
    fit = {"body_colour": round(view.error, 4), "head_colour": round(alone.error, 4), "depth": round(min(apart, 9.0), 4)}
    if head.names != body.names or alone.error > WORST_COLOUR or view.error > WORST_COLOUR or apart > WORST_DEPTH:
        return None, fit
    return joined(body, new, view, face, box), fit
