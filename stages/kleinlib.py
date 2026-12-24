"""FLUX.2 klein 4B, run by Selenarie itself: draws a picture from words, or redraws one as the words ask.

The networks are in stages/native/flux2.py. The way from noise to picture is the one of ComfyUI (GPL-3.0): the same
noise for a seed and the same four steps. The reader of the words leaves the card before the drawing begins, and the
numbers stay packed as they are in the files, so a card needs to hold about half of what the files unpack to.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Callable

import numpy as np

from modelfiles import need_path

FILES = {"unet": ("diffusion_models", "flux-2-klein-4b-fp8.safetensors"),
         "clip": ("text_encoders", "qwen_3_4b_fp4_flux2.safetensors"),
         "vae": ("vae", "flux2-vae.safetensors")}
MERGES = Path(__file__).resolve().parent / "assets" / "qwen_merges.txt"
ASKED = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
FILL, LEAST = 151643, 512  # shorter texts are filled up to this many tokens
STEPS = 4
Report = Callable[[str, float], None]


def files(stage_name: str) -> dict[str, Path]:
    return {key: need_path(stage_name, kind, name, "FLUX.2 klein 4B") for key, (kind, name) in FILES.items()}


def needs(size: int) -> int:
    """MiB of the card. With its memory capped, a picture of 1024 was drawn and redrawn within 5750, and one of 2048 drawn
    within 8000; PyTorch itself comes on top."""
    return round(5600 + 900 * (size / 1024) ** 2)


def sigmas(size: int, steps: int = STEPS) -> list[float]:
    """How much noise is left before each step, and 0 at the end. A larger picture stays longer with much noise."""
    tokens = (size // 16) ** 2
    many, few = 0.00016927 * tokens + 0.45666666, 8.73809524e-05 * tokens + 1.89833333  # for 200 steps, and for 10
    slope = (many - few) / 190
    shift = many if tokens > 4300 else slope * steps + many - 200 * slope
    return [math.exp(shift) / (math.exp(shift) + 1 / (1 - i / steps) - 1) for i in range(steps)] + [0.0]


@contextlib.contextmanager
def _plainly(stage_name: str):
    import torch

    try:
        with torch.inference_mode():
            yield
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(f"{stage_name}: the graphics card ran out of memory. Was another program using it?") from None


class Klein:
    """Reads all the texts at once, then draws after any of them."""

    def __init__(self, stage_name: str, texts: list[str], where: dict[str, Path], report: Report = lambda *_: None, device: str = "cuda"):
        import torch
        from safetensors import SafetensorError

        from native import flux2, packed
        from native.triposplat import Flux2VAEEncoder

        if device == "cuda":  # before a file is opened, so that no file gets the blame
            try:
                torch.cuda.init()
            except (RuntimeError, AssertionError) as error:
                raise SystemExit(f"{stage_name}: the graphics card could not be started: {str(error)[:200]}. "
                                 "If its driver was updated, restart the computer.") from None
        self.stage_name, self.device = stage_name, device
        with _plainly(stage_name):
            report("Loading the text encoder", 0.0)
            reader = packed.load(stage_name, flux2.Reader, where["clip"], device, torch.float32)
            report("Reading the description", 0.4)
            cut = flux2.tokenizer(MERGES)
            self.read = {}
            for text in dict.fromkeys(texts):
                tokens = cut.encode(ASKED.format(text)).ids
                row = torch.tensor([tokens + [FILL] * (LEAST - len(tokens))], device=device)
                self.read[text] = reader(row, len(tokens))
            del reader
            packed.free()
            report("Loading the drawing model", 0.5)
            self.network = packed.load(stage_name, flux2.Klein, where["unet"], device, torch.bfloat16)
            self.coders = []
            for kind in (Flux2VAEEncoder, flux2.Decoder):
                try:
                    with torch.device("meta"):
                        coder = kind()
                    coder.load_safetensors(str(where["vae"]))
                except (KeyError, RuntimeError, OSError, SafetensorError) as error:
                    raise SystemExit(f"{stage_name}: {where['vae']} is not the file this model needs: {str(error)[:200]}") from None
                coder = flux2.sparing(coder.to(device, torch.float16).eval())  # a hundredth of a shade from 32 bits, and half the memory
                coder.bn.float()
                self.coders.append(coder)

    def __call__(self, text: str, seed: int, size: int, after=None, report: Report = lambda *_: None, last: bool = False):
        """A square picture. ``after`` is one to redraw; its sides must be multiples of 16. After the ``last`` nothing more can be
        drawn: the network makes room for a large picture."""
        import torch
        from PIL import Image

        from native import packed

        encoder, decoder = self.coders
        side = size // 16
        with _plainly(self.stage_name):
            seen = []
            if after is not None:
                pixels = torch.from_numpy(np.asarray(after.convert("RGB")).astype(np.float32) / 127.5 - 1).movedim(-1, 0)[None].to(self.device, torch.float16)
                seen = [encoder.encode(pixels).transpose(1, 2).unflatten(2, (after.height // 16, after.width // 16))]
            # Drawn on the processor, so that a seed means the same on every card.
            now = torch.randn(1, 128, side, side, generator=torch.Generator().manual_seed(seed)).to(self.device)
            levels = sigmas(size)
            for i, (level, following) in enumerate(zip(levels, levels[1:])):
                report(f"step {i + 1}/{STEPS}", i / (STEPS + 1))
                now = now + self.network([now, *seen], self.read[text], level) * (following - level)
            report("", STEPS / (STEPS + 1))
            if last:
                self.network = None
            packed.free()  # the last step wants its memory in large pieces
            made = decoder(now)[0].float().clamp(-1, 1)
            return Image.fromarray(((made + 1) * 127.5).round().byte().movedim(0, -1).cpu().numpy())

    def close(self) -> None:
        """Gives the card back to whoever is next."""
        from native import packed

        self.network = self.coders = self.read = None
        packed.free()
