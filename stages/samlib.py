"""Objects from one photo with SAM 3D Objects: what stages/splat does around it. The model itself runs in
stages/sam3d, in its own environment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import headlib
import makerlib
import reconlib
from splatlib import Splat, camera_at, write_ply

HERE = Path(__file__).resolve().parent / "sam3d"
SIDE = 1920  # the photo's longer side at most; the model reads it at 518
NEEDS = 6000  # MiB on the graphics card
PLAIN = 225  # the grey behind an object whose own background is not known
LIES = 0.2  # the model stands things up by itself; below this share of "up" the photo says that one lies on its side
LIGHT = np.array([0.299, 0.587, 0.114])
FILE_TO_WORLD = np.diag([-1.0, -1.0, 1.0])  # the model's axes, read as a splat file


def shown(cutout, own_transparency: bool):
    """The whole photo with the object's outline as its alpha, or None when the cut-out is empty."""
    from PIL import Image

    outline = cutout.getchannel("A").point(lambda v: 255 * (v > 127))
    if outline.getbbox() is None:
        return None
    # A cut-out keeps the photo behind its see-through parts. A picture that came without background may hold anything there.
    photo = Image.new("RGBA", cutout.size, (PLAIN,) * 3 + (255,))
    photo.alpha_composite(cutout)
    photo = photo.convert("RGB") if own_transparency else cutout.convert("RGB")
    small = min(1.0, SIDE / max(cutout.size))
    size = [max(1, round(v * small)) for v in cutout.size]
    photo = photo.resize(size, Image.Resampling.LANCZOS)
    photo.putalpha(outline.resize(size, Image.Resampling.NEAREST))
    return photo


def faded(picture):
    """What the model saw, with all but the object pale, to look at."""
    from PIL import Image

    rgb = picture.convert("RGB")
    return Image.composite(rgb, Image.blend(rgb, Image.new("RGB", rgb.size, "white"), 0.7), picture.getchannel("A"))


def upright(pose: dict) -> np.ndarray:
    """The turn from the model's file to world axes: standing, and with the side that the photo shows to the front."""
    turn, shift = np.array(pose["turn"]), np.array(pose["shift"])
    camera, over = -(shift @ turn.T) / pose["scale"], turn[:, 1]  # where the camera is, and what is up for it
    up = np.array([0.0, 0.0, 1.0])
    if over @ up < LIES:
        most = int(np.abs(over).argmax())
        up = np.eye(3)[most] * np.sign(over[most])
    front = camera - (camera @ up) * up
    if np.linalg.norm(front) < 1e-3 * max(np.linalg.norm(camera), 1e-9):  # seen from right above
        front = -over + (over @ up) * up
    front /= max(np.linalg.norm(front), 1e-9)
    return np.stack([np.cross(up, front), up, front]) @ FILE_TO_WORLD


def toned(colour: np.ndarray, gain: float, power: float, strong: float) -> np.ndarray:
    """``gain * light ** power``, with the colours ``strong`` times as far from grey."""
    light = np.maximum(colour @ LIGHT, 0.02)[:, None]
    grey = light * np.clip(gain * light ** (power - 1), 0.5, 2.0)
    return np.clip(grey + strong * (colour * grey / light - grey), 0, 1)


def spread(colour: np.ndarray) -> np.ndarray:
    """How much there is of each channel, of light, and of colour as such, from the least to the most."""
    kinds = np.column_stack([colour, colour @ LIGHT, np.ptp(colour, axis=1)])
    return np.percentile(kinds, np.arange(5, 96, 5), axis=0)


def tone(have: np.ndarray, want: np.ndarray) -> tuple[float, float, float]:
    """What ``toned`` needs to bring the first colours closest to the second."""
    a, b = (np.log(np.maximum(np.percentile(c @ LIGHT, np.arange(5, 96, 5)), 0.02)) for c in (have, want))
    slope = float(np.clip(np.polyfit(a, b, 1)[0], 0.75, 1.25)) if np.ptp(a) > 0.2 else 1.0
    goal, best = spread(want), None
    for power in (1.0, (1 + slope) / 2, slope):
        full = float((b - power * a).mean())
        for part in (0.0, 0.25, 0.5, 0.75, 1.0):  # all of it makes strong colours glow
            for strong in np.arange(0.6, 1.01, 0.05):
                curve = (float(np.exp(part * full)), power, float(strong))
                off = float(np.abs(spread(toned(have, *curve)) - goal).mean())
                if best is None or off < best[0]:
                    best = (off, curve)
    return best[1]


def like_the_photo(splat: Splat, cutout, camera: dict[str, float]) -> tuple[Splat, dict]:
    """The splat as light as the photo. The model makes many things darker than they are in it, and some not at all."""
    solid = headlib.solid_ones(splat)
    colour = headlib.colours(splat)
    front, seen = reconlib.seen_along(splat.points()[solid], colour[solid], reconlib.axes_of(camera["yaw"], camera["pitch"]))
    photo = reconlib.small(cutout).reshape(-1, 4)
    inside = photo[:, 3] > 0.9
    if seen.sum() < 50 or inside.sum() < 50:
        return splat, {}
    gain, power, strong = tone(front[seen], photo[inside, :3])
    colour = toned(np.clip(colour, 0, 1), gain, power, strong)
    rows = splat.rows.copy()
    for i in range(3):
        rows[:, splat.names.index(f"f_dc_{i}")] = (colour[:, i] - 0.5) / headlib.SH0
    return Splat(splat.names, rows, splat.comments), {"gain": round(gain, 3), "power": round(power, 3), "strong": round(strong, 2)}


def make(stage, picture, cutout, seed: int, match: bool, out: Path, minutes: int) -> dict:
    """Runs SAM 3D Objects on the prepared photo and writes the splat at ``out``."""
    made, facts = makerlib.make(stage, "SAM 3D Objects", HERE, [picture], [str(seed)], minutes)
    splat = headlib.moved(made, 1.0, upright(facts["pose"]), np.zeros(3))
    # The model tells well from which side the photo was taken, but not from how high.
    camera = reconlib.front(splat, [cutout], [np.eye(3)], range(-24, 25, 12))
    splat, curve = like_the_photo(splat, cutout, camera) if match else (splat, {})
    write_ply(out, splat)
    return {"camera": camera, "splats": len(splat), "colours": curve or None, "gpu_mib": facts.get("gpu_mib")}
