"""People: what stages/splat does when LHM++ makes the splat. LHM++ itself runs in stages/people, in its own environment."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

from splatlib import Splat, read_ply, write_ply

HERE = Path(__file__).resolve().parent / "people"
PICTURE = (504, 840)  # width and height LHM++ was shown people at
MOST = 8  # photos; the authors' limit
FILLED = 0.98  # of the picture, by the person
FAINT = 30  # of 255: a shadow this thin is not part of the person's outline
NEEDS = 8500  # MiB on the graphics card, with eight photos


def shown(cutout):
    """The person on white, as large as fits, or None when the cut-out is empty."""
    from PIL import Image

    cutout = cutout.convert("RGBA")
    box = cutout.getchannel("A").point(lambda v: 255 * (v > FAINT)).getbbox()
    if box is None:
        return None
    person, (width, height) = cutout.crop(box), PICTURE
    scale = min(width / person.width, height / person.height) * FILLED
    person = person.resize((max(1, round(person.width * scale)), max(1, round(person.height * scale))), Image.Resampling.LANCZOS)
    out = Image.new("RGB", PICTURE, "white")
    out.paste(person, ((width - person.width) // 2, (height - person.height) // 2), person)
    return out


def side_by_side(pictures: list):
    from PIL import Image

    out = Image.new("RGB", (sum(p.width for p in pictures), pictures[0].height), "white")
    left = 0
    for picture in pictures:
        out.paste(picture, (left, 0))
        left += picture.width
    return out


def upright(splat: Splat) -> Splat:
    """LHM++ writes y pointing up; splat files have it pointing down. Half a turn around z."""
    at = splat.names.index
    rows = splat.rows.copy()
    rows[:, [at("x"), at("y")]] *= -1
    turns = [at(f"rot_{i}") for i in range(4)]
    w, x, y, z = splat.rows[:, turns].T
    rows[:, turns] = np.stack([-z, -y, x, w], axis=1)
    return Splat(list(splat.names), rows, splat.comments)


def make(stage, pictures: list, stance: str, out: Path, minutes: int) -> dict:
    """Runs LHM++ on the prepared pictures and writes the splat at ``out``."""
    work = stage.out_dir / "_people"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    files = []
    for i, picture in enumerate(pictures):
        files.append(work / f"{i}.png")
        picture.save(files[-1])
    raw, log, facts = work / "person.ply", stage.out_dir / "people.log", {}
    with open(log, "w") as fh:
        run = subprocess.Popen([str(HERE / ".venv/bin/python"), str(HERE / "maker.py"), str(raw), stance, *map(str, files)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        late = threading.Event()

        def stop() -> None:
            late.set()
            run.kill()

        clock = threading.Timer(minutes * 60, stop)
        clock.start()
        try:
            for line in run.stdout:
                if line.startswith("@@"):
                    facts = json.loads(line[2:])
                    stage.progress(facts["step"], facts["fraction"], facts["message"])
                else:
                    fh.write(line)
            code = run.wait()
        finally:
            clock.cancel()
            if run.poll() is None:
                run.kill()
                run.wait()
    if late.is_set():
        raise SystemExit(f"splat: LHM++ was not done after {minutes} minutes")
    if code or not raw.is_file():
        text = log.read_text(errors="replace")
        if "OutOfMemoryError" in text:
            raise SystemExit("splat: the graphics card ran out of memory. Close other programs that use it, or give fewer photos.")
        last = (text.strip().splitlines() or ["it gave no reason"])[-1]
        raise SystemExit(f"splat: LHM++ stopped: {last[:300]}; see people.log")
    write_ply(out, upright(read_ply(raw)))
    shutil.rmtree(work, ignore_errors=True)
    return {"gpu_mib": facts.get("gpu_mib")}
