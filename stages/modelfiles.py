"""Where the model files are.

Selenarie keeps its models the way ComfyUI does, in a folder for each kind, and also uses those of a ComfyUI on this
computer, which are only read. The server writes the list of those (app/server/src/folders.rs). `present` in
app/server/src/manifest.rs searches the same way, so that the page and the steps agree on what is there.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST = ROOT / "models" / "folders.txt"
OWN = ROOT / "models" / "comfy"
KINDS = ("diffusion_models", "text_encoders", "vae", "loras", "clip_vision", "background_removal", "sharp")
# The same file under the name another publisher gave it (compared by its sha256). stages/models.toml names both.
OTHER_NAMES = {"dino_v3_vit_h.safetensors": ("dino_v3_vit_h_bf16.safetensors",)}
DEPTH = 4  # folders below the one of its kind


def places(kind: str) -> list[Path]:
    """The folders to search for a kind of model. Ours comes first."""
    lines = LIST.read_text(encoding="utf-8").split("\n") if LIST.is_file() else []
    return [OWN / kind, *(Path(line.removeprefix(f"{kind}: ")) for line in lines if line.startswith(f"{kind}: "))]


def _look(folder: Path, name: str) -> Path | None:
    # Follows links to folders, as ComfyUI does; the depth keeps a link to a folder above from going round for ever.
    for here, folders, files in os.walk(folder, followlinks=True):
        if name in files and (Path(here) / name).is_file():
            return Path(here) / name
        folders.sort()
        if len(Path(here).relative_to(folder).parts) >= DEPTH:
            folders.clear()
    return None


def _found(kind: str, name: str) -> tuple[Path, Path] | None:
    for known_as in (name, *OTHER_NAMES.get(name, ())):
        for folder in places(kind):
            if path := _look(folder, known_as):
                return path, path.relative_to(folder)
    return None


def find_model_path(kind: str, name: str) -> Path | None:
    """Where a model file is, in the first of the folders that has it, or None."""
    found = _found(kind, name)
    return found[0] if found else None


def find_model(kind: str, name: str) -> str | None:
    """The same as the name ComfyUI knows the file by: it may sit in a folder of its own."""
    found = _found(kind, name)
    return str(found[1]) if found else None


def _need(stage_name: str, kind: str, name: str, source: str) -> tuple[Path, Path]:
    found = _found(kind, name)
    if found is None:
        raise SystemExit(f"{stage_name}: {name} was not found in any {kind} folder. It is part of {source}; "
                         "run `scripts/studio.sh models` to download it.")
    return found


def need_path(stage_name: str, kind: str, name: str, source: str) -> Path:
    """Like find_model_path, but stops the stage with a plain message when the file is missing."""
    return _need(stage_name, kind, name, source)[0]


def need_model(stage_name: str, kind: str, name: str, source: str) -> str:
    """Like find_model, but stops the stage when the file is missing."""
    return str(_need(stage_name, kind, name, source)[1])
