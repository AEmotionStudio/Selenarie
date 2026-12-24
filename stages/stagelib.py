"""Shared helpers for stage entry points. Standard library only.

Stage contract
--------------
Every stage is started as::

    <stage python> run.py --job <job dir> [--params <params.json>]

* Inputs are read from the job folder (earlier stages' ``result.json`` files
  and ``<job>/input/``).
* Outputs are written to ``<job>/<stage name>/``.
* Settings come from ``--params`` or ``<job>/<stage name>/params.json``;
  missing keys fall back to the defaults in the stage's ``stage.toml``.
* Progress is reported as one JSON object per line on stdout.
* On success ``<job>/<stage name>/result.json`` is written and the exit code
  is 0. Any other exit code means failure; ``result.json`` is not written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Callable

# How often to look again whether other programs have given back what a stage needs.
WAIT_SECONDS = 10


class Stage:
    def __init__(self, stage_dir: Path, argv: list[str] | None = None) -> None:
        self.stage_dir = stage_dir.resolve()
        with open(self.stage_dir / "stage.toml", "rb") as fh:
            self.manifest = tomllib.load(fh)
        self.name: str = self.manifest["name"]

        parser = argparse.ArgumentParser(description=self.manifest.get("title", self.name))
        parser.add_argument("--job", required=True, type=Path, help="job folder")
        parser.add_argument("--params", type=Path, help="settings JSON (default: <job>/<stage>/params.json)")
        args = parser.parse_args(argv)

        self.job_dir: Path = args.job.resolve()
        if not self.job_dir.is_dir():
            parser.error(f"job folder does not exist: {self.job_dir}")
        self.out_dir = self.job_dir / self.name
        self.out_dir.mkdir(parents=True, exist_ok=True)

        params_path = args.params or (self.out_dir / "params.json")
        given: dict[str, Any] = {}
        if params_path.is_file():
            given = json.loads(params_path.read_text())
        self.params = self._resolve_params(given)
        self._started = time.monotonic()
        self._timings: dict[str, float] = {}

    def _resolve_params(self, given: dict[str, Any]) -> dict[str, Any]:
        known = {s["key"]: s for s in self.manifest.get("settings", [])}
        unknown = sorted(set(given) - set(known))
        if unknown:
            raise SystemExit(f"{self.name}: unknown settings: {', '.join(unknown)}")
        resolved: dict[str, Any] = {}
        for key, spec in known.items():
            value = given.get(key, spec.get("default"))
            if value is not None:
                lo, hi = spec.get("min"), spec.get("max")
                if lo is not None and value < lo or hi is not None and value > hi:
                    raise SystemExit(f"{self.name}: setting {key}={value} is outside {lo}..{hi}")
                choices = spec.get("choices")
                if choices and value not in choices:
                    raise SystemExit(f"{self.name}: setting {key}={value!r} is not one of {choices}")
            resolved[key] = value
        return resolved

    def model_choice(self, key: str) -> str:
        """The model a setting names. The server replaces "auto" before it starts a stage; by hand it has to be named."""
        if self.params[key] == "auto":
            choices = next(s["choices"] for s in self.manifest["settings"] if s["key"] == key)
            raise SystemExit(f"{self.name}: started by hand, the setting {key} must name a model: {', '.join(choices[1:])}")
        return self.params[key]

    # -- reporting ---------------------------------------------------------

    def emit(self, event: str, **fields: Any) -> None:
        print(json.dumps({"event": event, "stage": self.name, **fields}), flush=True)

    def progress(self, step: str, fraction: float | None = None, message: str | None = None) -> None:
        now = time.monotonic()
        self._timings[step] = now
        self.emit("progress", step=step, fraction=fraction, message=message, elapsed=round(now - self._started, 1))

    def log(self, message: str) -> None:
        print(f"[{self.name}] {message}", file=sys.stderr, flush=True)

    def require_free_gpu(self, step: str, needed_mib: int = 9500) -> None:
        """Wait until this much of the graphics card is free.

        The GPU stages need most of a 12 GB card. Starting anyway ends in an
        out-of-memory error minutes later, after the weights have been loaded.
        """
        needed_mib = int(os.environ.get("STUDIO_MIN_FREE_GPU_MIB", needed_mib))

        def look() -> tuple[int, int] | None:
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=20, check=True,
                ).stdout.splitlines()[0]
                used, total = (int(x) for x in out.split(","))
                return total - used, total
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                self.log("could not read GPU memory; continuing without the check")
                return None

        self._wait_for("the graphics card", step, needed_mib, look, "gpu_busy")

    def require_free_memory(self, step: str, needed_mib: int) -> None:
        """Wait until loading a model would not push other programs out of memory."""
        needed_mib = int(os.environ.get("STUDIO_MIN_FREE_MEMORY_MIB", needed_mib))

        def look() -> tuple[int, int] | None:
            try:
                lines = Path("/proc/meminfo").read_text().splitlines()
                free, total = [next(int(x.split()[1]) // 1024 for x in lines if x.startswith(f"{key}:")) for key in ("MemAvailable", "MemTotal")]
                return free, total
            except (OSError, StopIteration):
                return None

        self._wait_for("memory", step, needed_mib, look, "memory_low")

    def _wait_for(self, what: str, step: str, needed: int, look: Callable[[], tuple[int, int] | None], reason: str) -> None:
        """Other programs give back what they hold sooner or later, a chat model after some minutes. Failing at once would
        fail every job in the queue within seconds. ``look`` tells the MiB free and in all, or None when it cannot."""
        patience = 60 * float(os.environ.get("STUDIO_WAIT_MINUTES", 12 * 60))
        began, waited = time.monotonic(), False
        while (found := look()) and found[0] < needed:
            free, total = found
            enough = total >= needed
            if not enough or time.monotonic() - began >= patience:
                self.emit("error", step=step, reason=reason, free_mib=free, needed_mib=needed)
                raise SystemExit(
                    f"{self.name}: other programs are using {what} ({free} MiB free, about {needed} needed). Close them and run this stage again."
                    if enough else f"{self.name}: this step needs about {needed} MiB of {what}, and this computer has only {total} in all."
                )
            if not waited:
                self.log(f"waiting for {what}: {free} MiB free, about {needed} needed")
            waited = True
            self.progress(step, message=f"Waiting for {what}: {free / 1024:.1f} GB free, {needed / 1024:.1f} needed. Other programs are using it.")
            time.sleep(WAIT_SECONDS)
        if waited:
            self.progress(step)

    # -- inputs and outputs -------------------------------------------------

    def previous_result(self, stage_name: str) -> dict[str, Any]:
        path = self.job_dir / stage_name / "result.json"
        if not path.is_file():
            raise SystemExit(f"{self.name}: missing {path}; run the {stage_name} stage first")
        return json.loads(path.read_text())

    def optional_result(self, stage_name: str) -> dict[str, Any] | None:
        """Like previous_result, but None when that stage is switched off or never ran."""
        path = self.job_dir / stage_name / "result.json"
        result = json.loads(path.read_text()) if path.is_file() else None
        return None if result is None or result["metrics"].get("skipped") else result

    def earlier(self, name: str, key: str) -> Path | None:
        """A costly file this stage made before, in this version of the job or the one before the last rerun.
        ``key`` names all it depends on; ``keep`` wrote it beside the file."""
        for folder in (self.out_dir, self.job_dir / "previous" / self.name, self.job_dir / "undo" / self.name):
            note = folder / f"{name}.key"
            if (folder / name).is_file() and note.is_file() and note.read_text() == key:
                if folder != self.out_dir:
                    self.out_dir.mkdir(exist_ok=True)
                    part = self.out_dir / f"{name}.tmp"
                    shutil.copy(folder / name, part)
                    self.forget(name)
                    part.replace(self.out_dir / name)
                    self.keep(name, key)
                return self.out_dir / name
        return None

    def keep(self, name: str, key: str) -> None:
        """Note what a costly file was made from, once it is complete."""
        (self.out_dir / f"{name}.key").write_text(key)

    def forget(self, name: str) -> None:
        """To be called before such a file is written anew, so that half a file never passes for a whole one."""
        (self.out_dir / f"{name}.key").unlink(missing_ok=True)

    @staticmethod
    def key_of(*parts: Any) -> str:
        """A checksum of settings and of the contents of files."""
        whole = hashlib.sha256()
        for part in parts:
            if isinstance(part, Path):
                with open(part, "rb") as fh:
                    part = hashlib.file_digest(fh, "sha256").hexdigest()
            whole.update(json.dumps(part, sort_keys=True).encode() + b"\n")
        return whole.hexdigest()

    def job_path(self, relative: str) -> Path:
        """Resolve a path stored relative to the job folder, refusing escapes."""
        path = (self.job_dir / relative).resolve()
        if not path.is_relative_to(self.job_dir):
            raise SystemExit(f"{self.name}: path escapes the job folder: {relative}")
        return path

    def relative(self, path: Path) -> str:
        return str(path.resolve().relative_to(self.job_dir))

    def finish(self, outputs: dict[str, str], metrics: dict[str, Any] | None = None) -> None:
        result = {
            "stage": self.name,
            "params": self.params,
            "outputs": outputs,
            "metrics": metrics or {},
            "seconds": round(time.monotonic() - self._started, 1),
        }
        tmp = self.out_dir / "result.json.tmp"
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(self.out_dir / "result.json")
        self.emit("done", outputs=outputs, seconds=result["seconds"])
