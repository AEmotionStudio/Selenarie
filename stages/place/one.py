"""A place from one photo, with SHARP: what the photo shows, with its depth. Behind things and beside the photo there is little."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from splatlib import film_shape

STAGE_DIR = Path(__file__).resolve().parent
CODE = STAGE_DIR / "vendor/ml-sharp/src"
WEIGHTS = STAGE_DIR.parents[1] / "models/place/sharp.safetensors"
SIDE = 1536  # pixels: the model looks at a square of this size
LENS = 30.0  # millimetres on 35 mm film: a phone or a wide lens, when the photo does not say
SWAY = 0.2  # how far the camera moves aside, as a share of the distance to the nearest things


def lens_of(picture, exif: dict) -> float:
    """The focal length in pixels."""
    film = exif.get(0xA405)  # as on 35 mm film
    film = float(film) if film and 5 < float(film) < 1000 else LENS
    return film / math.hypot(36, 24) * math.hypot(*picture.size)


def read(folder: Path):
    from PIL import Image, ImageOps

    file = min(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    with Image.open(file) as opened:
        exif = dict(opened.getexif().get_ifd(0x8769))
        picture = ImageOps.exif_transpose(opened).convert("RGB")
    picture.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    return picture, lens_of(picture, exif)


def look(picture, lens: float) -> tuple[dict[str, np.ndarray], dict]:
    """The splats as the camera sees them: x right, y down, z forward, in metres."""
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(CODE))
    from sharp.models import PredictorParams, create_predictor
    from sharp.utils.color_space import linearRGB2sRGB
    from sharp.utils.gaussians import unproject_gaussians

    with torch.device("meta"):
        model = create_predictor(PredictorParams())
    model.load_state_dict(load_file(WEIGHTS), assign=True)
    model.eval().cuda()
    wide, high = picture.size
    seen = torch.from_numpy(np.array(picture)).cuda().float().permute(2, 0, 1)[None] / 255
    square = torch.nn.functional.interpolate(seen, (SIDE, SIDE), mode="bilinear", align_corners=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        made = model(square, torch.tensor([lens / wide], device="cuda"))
    made = type(made)(*(v.float() for v in made))
    camera = torch.tensor([[lens * SIDE / wide, 0, SIDE / 2, 0], [0, lens * SIDE / high, SIDE / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]], device="cuda")
    made = unproject_gaussians(made, torch.eye(4, device="cuda"), camera, (SIDE, SIDE))
    colour = linearRGB2sRGB(made.colors[0]).clamp(0, 1)
    out = {"means": made.mean_vectors[0], "quats": made.quaternions[0], "scales": made.singular_values[0].clamp_min(1e-9).log(),
           "opacities": made.opacities[0].flatten().clamp(1e-6, 1 - 1e-6).logit(), "sh0": ((colour - 0.5) / 0.28209479177387814)[:, None]}
    return {k: v.cpu().numpy() for k, v in out.items()}, {"gpu_mib": torch.cuda.max_memory_reserved() // 2**20}


def floor(means: np.ndarray, opacities: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The plane that most of the things under the camera lie on, as its way up and the camera's height above it."""
    chance = np.random.default_rng(0)
    points = means[opacities > 0]
    points = points[chance.permutation(len(points))[:20000]].astype(np.float64)
    if len(points) < 100:
        return None
    away = np.linalg.norm(points, axis=1)
    best, found = 0.1, None  # a tenth of the picture has to be floor
    for a, b, c in points[chance.integers(0, len(points), (3000, 3))]:
        up = np.cross(b - a, c - a)
        length = np.linalg.norm(up)
        if length < 1e-9:
            continue
        up *= -np.sign(up[1]) / length
        height = -float(up @ a)
        if up[1] > -math.cos(math.radians(50)) or height <= 0:
            continue
        off = points @ up + height
        share = (np.abs(off) < 0.015 * away).mean() - 3 * (off < -0.04 * away).mean()  # nothing lies under a floor
        if share > best:
            best, found = share, (up, height)
    return found


def upright(means: np.ndarray, opacities: np.ndarray) -> np.ndarray:
    """The matrix into world axes: the floor level at 0, the camera above it looking away from us."""
    ground = floor(means, opacities)
    up, height = ground or (np.array([0.0, -1.0, 0.0]), float(np.clip(np.percentile(means[:, 1], 99), 0.3, 3.0)))
    back = np.array([0.0, 0.0, -1.0])
    back = back - (back @ up) * up
    back /= np.linalg.norm(back)
    out = np.eye(4)
    out[:3, :3] = np.stack([np.cross(up, back), up, back])
    out[1, 3] = height
    return out


def path(means: np.ndarray, lens: float, size: tuple[int, int], matrix: np.ndarray) -> list[dict]:
    """A small round past the place of the photo, no further than one photo can bear. It begins and ends there."""
    near, far = (float(np.percentile(means[:, 2], q)) for q in (10, 50))
    wide, high = size
    high *= float(np.clip(wide / high / film_shape(wide / high)[1], 0.6, 1))  # a film is wider than most photos, and beside a photo there is nothing
    fov = float(np.clip(math.degrees(2 * math.atan(high / 2 / lens)) * 0.92, 1, 100))
    aside = near * min(SWAY, 0.7 * math.tan(math.radians(fov / 2)))  # through a long lens, near things soon leave the picture
    round_ = [(0, 0, 0), (-0.7, -0.1, 0.3), (-1, 0, 0.8), (0, 0.1, 1.4), (1, 0, 0.8), (0.7, -0.1, 0.3), (0, 0, 0)]
    place = lambda v: [round(float(x), 4) for x in matrix[:3, :3] @ np.array(v, dtype=float) + matrix[:3, 3]]  # noqa: E731
    return [{"position": place([aside * x, aside * y, aside * z]), "target": place([0, 0, far]), "fov": round(fov, 2)} for x, y, z in round_]
