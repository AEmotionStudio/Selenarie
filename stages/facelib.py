"""Heads that can move their face: what stages/splat does when UIKA makes the splat. UIKA itself runs from stages/face."""

from __future__ import annotations

from pathlib import Path

import makerlib
from headlib import find_face
from splatlib import Splat

HERE = Path(__file__).resolve().parent / "face"
PYTHON = HERE.parent / "people/.venv/bin/python"  # LHM++'s environment has what UIKA needs as well
MOST = 8  # photos; more did not fit in the memory of a 12 GB card
SIDE = 512  # the picture UIKA looks at
ROOM, HIGHER = 2.3, 0.1  # the side of the picture and how far its middle lies above the face's, by the face's longer side
NO_FACE = "splat: no face was found in the photo. A talking head needs one that looks roughly towards the camera"


def needs(photos: int) -> int:
    """MiB on the graphics card: 6600 were used for up to three photos, 7500 for four and 9900 for ten."""
    return 6900 + 400 * max(0, photos - 3)


def shown(cutout):
    """The head in the middle of a square, as large as UIKA was shown them, or None when no face is found."""
    from PIL import Image

    cutout = cutout.convert("RGBA")
    face = find_face(cutout)
    if face is None:
        return None
    x, y, width, height = face
    size = max(width, height)
    left, top, side = round(x + width / 2 - ROOM / 2 * size), round(y + height / 2 - (HIGHER + ROOM / 2) * size), round(ROOM * size)
    return cutout.crop((left, top, left + side, top + side)).resize((SIDE, SIDE), Image.Resampling.LANCZOS)


def on_white(picture):
    from PIL import Image

    out = Image.new("RGBA", picture.size, "white")
    out.alpha_composite(picture)
    return out.convert("RGB")


def make(stage, pictures: list, out: Path, minutes: int) -> tuple[Splat, dict]:
    """Runs UIKA on the prepared pictures; writes face.npz beside ``out`` and returns the splat."""
    made, facts = makerlib.make(stage, "UIKA", HERE, pictures, [], minutes, beside={".face.npz": out.with_name("face.npz")}, python=PYTHON)
    return made, {"gpu_mib": facts.get("gpu_mib")}
