"""Concept stage: a description -> a picture (FLUX.2 klein 4B, MOSS-Image or Qwen-Image 2.1).

The splat models take only a picture. A job started from words gets its picture here,
and every later stage treats it like a photo.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(STAGE_DIR.parent))
import kleinlib  # noqa: E402
import mosslib  # noqa: E402
import qwenlib  # noqa: E402
from stagelib import Stage  # noqa: E402

# What the splat models do best with.
FRAMING = ("Shown as one whole object, centred and fully in frame, seen from the front, on a plain white "
           "background, in soft even light with no cast shadows. No text, no other objects.")
POSE = ("The character stands upright in a neutral pose, legs straight and slightly apart, feet flat on the "
        "ground, both arms held out to the sides, well away from the body. Anything it carries is in its hand, clear of the body.")
# Each with the share of the time that passes before it draws.
MODELS = {"flux-klein-4b": (kleinlib, "Klein", 0.7), "moss-image": (mosslib, "Moss", 0.2), "qwen-image": (qwenlib, "Qwen", 0.4)}


def full_prompt(p: dict) -> str:
    text = " ".join(str(p.get("prompt") or "").split())
    if not text:
        raise SystemExit("concept: the description is empty")
    added = [POSE] * (p["pose"] == "neutral") + [FRAMING] * bool(p["framing"])
    return f"{text.rstrip('.')}. {' '.join(added)}" if added else text


def drawn(stage: Stage, choice: str, prompt: str, out_path: Path) -> dict[str, str]:
    """Draws the picture. Returns the names of the model's files."""
    p = stage.params
    lib, painter, before = MODELS[choice]
    files = lib.files("concept")
    stage.require_free_gpu("start", lib.needs(int(p["resolution"]), prompt))
    end = time.monotonic() + 60 * int(p["timeout_minutes"])

    def report(word: str, share: float) -> None:
        if time.monotonic() > end:
            raise SystemExit(f"concept: gave up after {p['timeout_minutes']} minutes")
        stage.progress("work", round(share, 3), word)

    draw = getattr(lib, painter)("concept", [prompt], files, lambda word, share: report(word, before * share))
    draw(prompt, int(p["seed"]), int(p["resolution"]), last=True, report=lambda word, share: report(
        f"Drawing the picture{word and ': ' + word}", before + (1 - before) * share)).save(out_path)
    return {key: path.name for key, path in files.items()}


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.log("not enabled; the job has a photo")
        stage.finish({}, {"skipped": True})
        return

    prompt = full_prompt(p)
    choice = stage.model_choice("model")
    out_path = stage.out_dir / "image.png"
    stage.log(f"prompt: {prompt}")
    models = drawn(stage, choice, prompt, out_path)
    stage.finish({"image": stage.relative(out_path)}, {"prompt": prompt, "seed": int(p["seed"]), "model": choice, "models": models})


if __name__ == "__main__":
    main()
