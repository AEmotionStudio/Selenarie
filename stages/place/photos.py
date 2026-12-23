"""The pictures a place is made from: photos made ready, or the best frames of a video of walking through it."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import videolib

SIDE = 1600  # pixels along the longest side; more is slower and showed no more detail
TAKEN = 3  # frames looked at for every one that is used


def prepare(folder: Path, out: Path) -> int:
    """The photos upright and of a workable size. Those from one lens go in one folder, which is how COLMAP is told."""
    from PIL import Image, ImageOps

    lenses: dict[tuple, str] = {}
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    for file in files:
        with Image.open(file) as opened:
            zoom = opened.getexif().get_ifd(0x8769).get(0x920A)
            picture = ImageOps.exif_transpose(opened).convert("RGB")
        share = min(1.0, SIDE / max(picture.size))
        size = tuple(max(1, round(v * share)) for v in picture.size)
        lens = lenses.setdefault((size, round(float(zoom), 1) if zoom else None), f"lens{len(lenses) + 1}")
        (out / lens).mkdir(parents=True, exist_ok=True)
        picture.resize(size, Image.Resampling.LANCZOS).save(out / lens / f"{file.stem}.jpg", quality=95)
    return len(files)


def picked(sharpness: np.ndarray, moved: np.ndarray, wanted: int) -> list[int]:
    """The sharpest frame of each of ``wanted`` stretches in which the camera moved equally far."""
    if len(sharpness) <= wanted:
        return list(range(len(sharpness)))
    way = np.cumsum(moved + 0.05 * max(float(moved.mean()), 1e-9))
    part = np.minimum(((way - way[0]) / (way[-1] - way[0] + 1e-12) * wanted).astype(int), wanted - 1)
    return [int(max(np.flatnonzero(part == k), key=lambda i: sharpness[i])) for k in np.unique(part)]


def from_video(video: Path, work: Path, out: Path, wanted: int) -> tuple[int, str | None]:
    """Frames for a place (``wanted`` 0: as many as its length asks for), and a warning when not all of the video was looked at."""
    from PIL import Image

    seconds = videolib.length(video, "place")
    wanted = wanted or int(min(max(3 * seconds, 100), 200))
    rate = max(1, min(30, math.ceil(TAKEN * wanted / max(seconds, 1.0))))
    most = max(TAKEN * wanted, 900)
    frames = videolib.frames(video, work, "place", fps=rate, most=most)
    sharp, moved, before = [], [], None
    for frame in frames:
        with Image.open(frame) as opened:
            grey = opened.convert("L")
            grey.thumbnail((480, 480), Image.Resampling.BOX)
            now = np.asarray(grey, dtype=np.float32)
        edges = 4 * now[1:-1, 1:-1] - now[:-2, 1:-1] - now[2:, 1:-1] - now[1:-1, :-2] - now[1:-1, 2:]
        sharp.append(float(edges.var()))
        moved.append(0.0 if before is None else float(np.abs(now - before).mean()))
        before = now
    chosen = picked(np.array(sharp), np.array(moved), wanted)
    (out / "lens1").mkdir(parents=True)
    for i in chosen:
        with Image.open(frames[i]) as opened:
            opened.convert("RGB").save(out / "lens1" / f"{i + 1:05d}.jpg", quality=95)
    late = seconds > (len(frames) + 1) / rate + 1
    return len(chosen), f"Only the first {len(frames) / rate / 60:.0f} minutes of the video were used." if late else None
