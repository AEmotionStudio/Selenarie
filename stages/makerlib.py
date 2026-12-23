"""Runs a splat model that lives in an environment of its own: stages/people (LHM++), stages/recon (ReconViaGen) and
stages/face (UIKA).

Each has a ``maker.py <out.ply> [options] <picture.png> ...``. Lines it prints that start with "@@" are JSON with
its progress; the rest goes to a log.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path

from splatlib import Splat, read_ply


def make(stage, title: str, home: Path, pictures: list, options: list[str], minutes: int,
         beside: dict[str, Path] | None = None, python: Path | None = None) -> tuple[Splat, dict]:
    """The splat ``home``'s maker makes of the pictures, and the last facts it told. ``beside``: what else it writes
    next to the splat, by its ending, and where that is to go. ``python``: when the environment is not its own."""
    work = stage.out_dir / f"_{home.name}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    files = []
    for i, picture in enumerate(pictures):
        files.append(work / f"{i}.png")
        picture.save(files[-1])
    raw, log, facts = work / "made.ply", stage.out_dir / f"{home.name}.log", {}
    with open(log, "w") as fh:
        run = subprocess.Popen([str(python or home / ".venv/bin/python"), str(home / "maker.py"), str(raw), *options, *map(str, files)],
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
        raise SystemExit(f"splat: {title} was not done after {minutes} minutes")
    if code or not raw.is_file():
        text = log.read_text(errors="replace")
        if "OutOfMemoryError" in text:
            raise SystemExit("splat: the graphics card ran out of memory. Close other programs that use it, or give fewer photos.")
        last = (text.strip().splitlines() or ["it gave no reason"])[-1]
        raise SystemExit(f"splat: {title} stopped: {last[:300]}; see {log.name}")
    made = read_ply(raw)
    for ending, target in (beside or {}).items():
        shutil.move(raw.with_suffix(ending), target)
    shutil.rmtree(work, ignore_errors=True)
    return made, facts
