"""What the models that Selenarie draws with itself have in common: kleinlib.py, mosslib.py, qwenlib.py and wanlib.py."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Callable

import numpy as np

Report = Callable[[str, float], None]


@contextlib.contextmanager
def plainly(stage_name: str):
    """Work on the card, which says in plain words when its memory was not enough."""
    import torch

    try:
        with torch.inference_mode():
            yield
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(f"{stage_name}: the graphics card ran out of memory. Was another program using it?") from None


def start(stage_name: str, device: str) -> None:
    """Before a file is opened, so that no file gets the blame when the card does not answer."""
    import torch

    if device == "cuda":
        try:
            torch.cuda.init()
        except (RuntimeError, AssertionError) as error:
            raise SystemExit(f"{stage_name}: the graphics card could not be started: {str(error)[:200]}. "
                             "If its driver was updated, restart the computer.") from None


def half(stage_name: str, kind, path: Path, device: str, dtype):
    """One half of a VAE, which knows how to read its file."""
    import torch
    from safetensors import SafetensorError

    try:
        with torch.device("meta"):
            made = kind()
        made.load_safetensors(str(path))
    except (KeyError, RuntimeError, OSError, SafetensorError) as error:
        raise SystemExit(f"{stage_name}: {path} is not the file this model needs: {str(error)[:200]}") from None
    return made.to(device, dtype).eval()


def vae(stage_name: str, kind, path: Path, device: str):
    """One half of FLUX.2's VAE: ``Flux2VAEEncoder`` or ``Decoder``."""
    import torch

    from native import flux2

    made = flux2.sparing(half(stage_name, kind, path, device, torch.float16))  # a hundredth of a shade from 32 bits, and half the memory
    made.bn.float()
    return made


def picture(made):
    """1 x 3 x rows x columns, from -1 to 1."""
    from PIL import Image

    return Image.fromarray(((made[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().movedim(0, -1).cpu().numpy())


def pixels(shown, device: str):
    import torch

    return torch.from_numpy(np.asarray(shown.convert("RGB")).astype(np.float32) / 127.5 - 1).movedim(-1, 0)[None].to(device, torch.float16)
