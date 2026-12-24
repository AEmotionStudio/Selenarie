"""MOSS-Image, run by Selenarie itself: draws a picture from words.

The networks are in stages/native/moss.py. The way from noise to picture is the one of ComfyUI (GPL-3.0) and its template
for this model: the same noise for a seed, 25 steps of the same solver, and the picture is pushed away from what the
network draws for a list of faults; for the first half of the way it draws those without its layer 22, which makes them worse.
The reader is three times as large as the network that draws. Only one of its layers is on the card at a time.
"""

from __future__ import annotations

import math
from pathlib import Path

import picturelib
from modelfiles import need_path
from picturelib import Report

FILES = {"unet": ("diffusion_models", "moss_image_sft_int8_convrot.safetensors"),
         "clip": ("text_encoders", "qwen3.5_9b_int8_convrot.safetensors"),
         "vae": ("vae", "flux2-vae.safetensors")}
ASKED = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
FAULTS = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"
STEPS, SHIFT = 25, 5.0
AWAY, WITHOUT, UNTIL = 2.5, (22,), 0.5  # how far from the faults, and what they are drawn without for how much of the way


def files(stage_name: str) -> dict[str, Path]:
    return {key: need_path(stage_name, kind, name, "MOSS-Image") for key, (kind, name) in FILES.items()}


def needs(size: int, text: str = "") -> int:
    """MiB of the card. With its memory capped, a picture of 1024 was drawn within 6100, and one of 2048 within 8000; PyTorch
    itself comes on top."""
    return round(6200 + 650 * (size / 1024) ** 2)


def shifted(share: float) -> float:
    """More steps where the shape is decided."""
    return SHIFT * share / (1 + (SHIFT - 1) * share)


def sigmas(steps: int = STEPS) -> list[float]:
    """How much noise is left before each step, and 0 at the end. Taken from a table of a thousand, as ComfyUI does."""
    return [shifted((1000 - int(i * 1000 / steps)) / 1000) for i in range(steps)] + [0.0]


def solve(clean, now, levels: list[float], noise):
    """ER-SDE-Solver-3 (https://arxiv.org/abs/2309.06169): each step looks back at the two before it, and puts some new
    noise in. ``clean(now, level)`` guesses the finished picture, ``noise()`` draws noise of its shape."""

    def scaled(x: float) -> float:
        return x * (math.exp(x**0.3) + 10.0)

    levels = [min(levels[0], shifted(1 - 1e-4)), *levels[1:]]  # all noise would be infinitely far from the picture
    ratio = [level / (1 - level) for level in levels]
    guesses, slopes = [], []
    for i, (level, following) in enumerate(zip(levels, levels[1:])):
        guess = clean(now, level)
        if following == 0:
            return guess
        here, there = ratio[i], ratio[i + 1]
        kept, step = scaled(there) / scaled(here), there - here
        now = (1 - following) / (1 - level) * kept * now + (1 - following) * (1 - kept) * guess
        if guesses:
            points = [there + n * -step / 200 for n in range(200)]
            slope = (guess - guesses[-1]) / (here - ratio[i - 1])
            area = sum(1 / scaled(p) for p in points) * -step / 200
            now = now + (1 - following) * (step + area * scaled(there)) * slope
            if slopes:
                bend = (slope - slopes[-1]) / ((here - ratio[i - 2]) / 2)
                area = sum((p - here) / scaled(p) for p in points) * -step / 200
                now = now + (1 - following) * (step**2 / 2 + area * scaled(there)) * bend
            slopes.append(slope)
        now = now + (1 - following) * noise() * math.sqrt(max(0.0, there**2 - here**2 * kept**2))
        guesses.append(guess)
    return now


class Moss:
    """Reads all the texts at once, then draws after any of them."""

    def __init__(self, stage_name: str, texts: list[str], where: dict[str, Path], report: Report = lambda *_: None, device: str = "cuda"):
        import torch

        from native import flux2, moss, packed, words

        self.stage_name, self.device = stage_name, device
        picturelib.start(stage_name, device)
        with picturelib.plainly(stage_name):
            report("Reading the description", 0.0)
            cut = words.qwen35()
            texts = list(dict.fromkeys([*texts, FAULTS]))
            file = packed.File(stage_name, where["clip"], device, torch.float32)
            read = [file.rows("model.language_model.embed_tokens", cut.encode(ASKED.format(text.strip())).ids)[None].to(device) for text in texts]
            for i in range(moss.READ_LAYERS):
                report("Reading the description", 0.7 * i / moss.READ_LAYERS)
                layer = file.part(lambda: moss.ReaderLayer(i), f"model.language_model.layers.{i}.")
                read = [layer(x) for x in read]
                del layer  # before the next is read
            norm = file.part(lambda: moss.Norm(moss.READ), "model.language_model.norm.")
            self.read = {text: norm(x) for text, x in zip(texts, read)}
            del norm, file, read
            packed.free()
            report("Loading the drawing model", 0.7)
            self.network = packed.load(stage_name, moss.Moss, where["unet"], device, torch.bfloat16)
            self.decoder = picturelib.vae(stage_name, flux2.Decoder, where["vae"], device)

    def __call__(self, text: str, seed: int, size: int, report: Report = lambda *_: None, last: bool = False):
        """A square picture. After the ``last`` nothing more can be drawn: the network makes room for a large picture."""
        import torch

        from native import packed

        shape = (1, 128, size // 16, size // 16)
        with picturelib.plainly(self.stage_name):
            levels, done = sigmas(), 0

            def clean(now, level: float):
                nonlocal done
                report(f"step {done + 1}/{STEPS}", done / (STEPS + 1))
                done += 1
                wanted = self.network(now, self.read[text], level)
                faulty = self.network(now, self.read[FAULTS], level, WITHOUT if level >= shifted(1 - UNTIL) else ())
                return now - level * (faulty + (wanted - faulty) * AWAY)

            # The first noise is drawn on the processor and the rest on the card, each from the seed, as ComfyUI does.
            now = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(self.device)
            dice = torch.Generator(self.device).manual_seed(seed)
            now = solve(clean, now, levels, lambda: torch.randn(shape, generator=dice, device=self.device))
            report("", STEPS / (STEPS + 1))
            if last:
                self.network = None
            packed.free()  # the last step wants its memory in large pieces
            return picturelib.picture(self.decoder(now))
