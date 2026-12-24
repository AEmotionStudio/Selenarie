"""For stages/export/run.py: the files of a splat that moves."""

from __future__ import annotations

import base64
import gzip
import html
import json
import re
import shutil
import sys
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "motion"))
from movelib import at_frame, length_of  # noqa: E402
from rig import Moments, Rig  # noqa: E402
from splatlib import SPZ_TURN, Splat, convert, write_ply  # noqa: E402

# What the movement came from, by the `follow` setting of the motion stage, and under which terms.
MADE = {
    "film": ("ActionMeshV2", "FAIR Noncommercial Research License"),
    "skeleton": ("LHM++ and SMPL-X", "SMPL-X licence"),
    "face": ("UIKA and FLAME", "FLAME licence"),
    "moments": ("NeoVerse", None),
    "filmed": ("4DAnyone", "CC BY-NC-SA 4.0"),  # moments too, of a person
}
SOUND = "sound.m4a"


def made_with(follow: str) -> str:
    who, licence = MADE[follow]
    return f"Made with {who}" if licence is None else f"Made with {who}, {licence}: for non-commercial use"

ENDINGS = {"ply": ".ply", "compressed ply": ".compressed.ply", "spz": ".spz"}
HOW = {
    "ply": """SuperSplat: drop the folder "splat" onto the page; it plays the files as one movement.
Unreal Engine with OpenSplat4D: Import PLY Sequence, and choose the folder "splat".
The splats come in the same order in every file, so a program can blend from one to the next.""",
    "compressed ply": """SuperSplat: drop the folder "splat" onto the page; it plays the files as one movement.
The splats come in another order in every file. For programs that blend from one file to the next, export ply instead.""",
    "spz": """Blender 5.3 or newer: add any mesh object, give it a Geometry Nodes modifier with a new tree, and join these nodes:
  Scene Time (Frame) -> Format String -> Import SPZ -> Group Output
Give Format String an integer input called frame, and as its format the full path: /where/it/is/splat/frame_{frame:04}.spz
Set the frame rate of the scene to the one above, and its last frame to the number of frames.
Unity 6 with UnityGaussianSplatting 2.0 opens each file, but does not play them by itself. Set the scale of the object to 1, 1, -1.
SuperSplat plays only ply and compressed ply.
The splats come in the same order in every file.""",
}


@contextmanager
def workshop(out: Path) -> Iterator[Path]:
    """A folder for what is only needed on the way. Its name is always the same, so that run.py finds what a cancelled run left."""
    folder = out.parent / "_moving"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# A scene that moves has other splats in every frame, so nothing can be blended from one file to the next.
SAME_ORDER = re.compile(r"\n(The splats come in|SuperSplat: |For programs )[^\n]*order in every file[^\n]*")
OTHERS = "\nEvery file holds what stands still and what moves in that frame, so the number of splats differs from file to file."

AXES = {
    False: """Axes: y points down, as is usual for these files. If it stands on its head, turn it by 180 degrees around z.
In a program where z points up, turn it by -90 degrees around x and then by 180 degrees around z.""",
    True: "Axes: y points up and the front faces along z, as is the rule for SPZ. Blender turns that upright by itself.",
}
SHINY = """
The colours of this splat change with the direction you look from. They do not turn along with the moving parts,
so highlights can look wrong where a part turns far.
"""
TALKS = f"""
What it says is in {SOUND}. Start it together with the first frame.
"""


def notes(kind: str, frames: int, fps: float, shiny: bool = False, follow: str = "film", talks: bool = False) -> str:
    """What about.txt in the zip says: all that a program or a person cannot see from the files."""
    how = SAME_ORDER.sub("", HOW[kind]) + OTHERS if follow in ("moments", "filmed") else HOW[kind]
    return f"""A splat that moves: one file for every frame, in the folder "splat".

Frames: {frames}
Frames per second: {fps:g} (set this in the program; the files do not hold it)
{AXES[kind == "spz"]}
{SHINY if shiny else ""}{TALKS if talks else ""}
How to open it
{how}

{made_with(follow)}
"""


def without_normals(splat: Splat) -> Splat:
    """Splats have no normals; the empty columns are a fifth of the file."""
    keep = [i for i, name in enumerate(splat.names) if name not in ("nx", "ny", "nz")]
    return Splat([splat.names[i] for i in keep], splat.rows[:, keep], splat.comments)


def sequence(out: Path, kind: str, splat: Splat, rig: Rig | Moments, fps: float, spz_version: str, tell: Callable[[int], None],
             follow: str = "film", sound: Path | None = None) -> None:
    """A zip with a numbered file for every frame, made one after the other. Zipping would hardly make them smaller."""
    splat, count = without_normals(splat), length_of(rig)
    with workshop(out) as held, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as bundle:
        plain, made = held / "frame.ply", held / f"made{ENDINGS[kind]}"
        bundle.writestr("about.txt", notes(kind, count, fps, any(name.startswith("f_rest_") and splat.column(name).any() for name in splat.names),
                                              follow, sound is not None))
        if sound:
            bundle.write(sound, SOUND)
        for t in range(count):
            tell(t)
            write_ply(plain, at_frame(splat, rig, t))
            if kind != "ply":
                if kind == "spz":
                    convert("--spz-version", spz_version, plain, *SPZ_TURN, made)
                else:
                    convert(plain, made)
            bundle.write(plain if kind == "ply" else made, f"splat/frame_{t + 1:04d}{ENDINGS[kind]}")


def page(out: Path, template: Path, player: Path, splat: Path, motion: Path, title: str, follow: str = "film", sound: Path | None = None,
         way: list[dict] | None = None) -> None:
    """One HTML file with the splat, its movement and a viewer."""
    text = lambda data: base64.b64encode(data).decode()  # noqa: E731
    with workshop(out) as held:
        small = held / "splat.spz"
        convert("--spz-version", "3", splat, small)  # keeps the order of the splats; SOG and compressed PLY do not
        parts = {
            "WAY": json.dumps(way or []), "TITLE": html.escape(title), "MADE": made_with(follow), "WHO": MADE[follow][0] + (", for non-commercial use" if MADE[follow][1] else ""),
            "SOUND": text(sound.read_bytes()) if sound else "", "SPLAT": text(small.read_bytes()), "MOTION": text(gzip.compress(motion.read_bytes(), 9)),
            # Inside a script these would end it, or hide its end. They only occur in its texts, where \x3C is the same as <.
            "CODE": re.sub(r"<(?=/script|script|!--)", r"\\x3C", player.read_text(), flags=re.IGNORECASE),
        }
    out.write_text(re.sub(r"\{\{(\w+)\}\}", lambda found: parts[found[1]], template.read_text()))
