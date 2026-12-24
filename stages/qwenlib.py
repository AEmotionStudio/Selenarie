"""Qwen-Image 2.1, run by Selenarie itself: draws a picture from words.

The networks are in stages/native/qwen.py. The way from noise to picture is the one of ComfyUI (GPL-3.0) and its template for
the quick version of this model ("Turbo"): the same noise for a seed, and the same eight steps.
The reader is larger than the network that draws. Only one of its layers is on the card at a time.
"""

from __future__ import annotations

from pathlib import Path

import picturelib
from modelfiles import need_path
from picturelib import Report

FILES = {"unet": ("diffusion_models", "qwen_image_2.1_turbo_int8_convrot.safetensors"),
         "clip": ("text_encoders", "qwen3vl_8b_int8_convrot.safetensors"),
         "vae": ("vae", "qwen_image_2.1_vae_bf16.safetensors")}
TASK = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"  # read, but not passed on
ASKED = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
# How much noise is left before each step, and 0 at the end.
SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]


def files(stage_name: str) -> dict[str, Path]:
    return {key: need_path(stage_name, kind, name, "Qwen-Image 2.1") for key, (kind, name) in FILES.items()}


def needs(size: int, text: str = "") -> int:
    """MiB of the card. With its memory capped, a picture of 1024 was drawn within 8150, and one of 2048 within 9900; PyTorch
    itself comes on top. What is kept of the words takes half a MiB for each token, up to 1000 for a long text in Hindi."""
    from native import words

    return round(7900 + 600 * (size / 1024) ** 2 + 0.5 * len(words.qwen3().encode(text).ids))


class Qwen:
    """Reads all the texts at once, then draws after any of them."""

    def __init__(self, stage_name: str, texts: list[str], where: dict[str, Path], report: Report = lambda *_: None, device: str = "cuda"):
        import torch

        from native import flux2, packed, qwen, words

        self.stage_name, self.device = stage_name, device
        picturelib.start(stage_name, device)
        with picturelib.plainly(stage_name):
            report("Reading the description", 0.0)
            cut = words.qwen3()
            before = len(cut.encode(TASK).ids)
            file = packed.File(stage_name, where["clip"], device, torch.float32)
            texts = list(dict.fromkeys(texts))
            read = [file.rows("model.embed_tokens", cut.encode(TASK + ASKED.format(text)).ids)[None].to(device) for text in texts]
            turns = [flux2.reader_places(x.shape[1], qwen.READ_THETA, x) for x in read]
            masks = [torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=device).tril() for x in read]
            for i in range(qwen.READ_LAYERS):
                report("Reading the description", 0.7 * i / qwen.READ_LAYERS)
                layer = file.part(lambda: flux2.ReaderLayer(qwen.READ, qwen.READ_INNER), f"model.layers.{i}.")
                read = [layer(x, *turn, mask) for x, turn, mask in zip(read, turns, masks)]
                del layer  # before the next is read
            del file
            packed.free()
            report("Loading the drawing model", 0.7)
            self.network = packed.load(stage_name, qwen.Qwen, where["unet"], device, torch.bfloat16)
            self.words = {text: self.network.words(x[:, before:]) for text, x in zip(texts, read)}
            self.decoder = picturelib.half(stage_name, qwen.Decoder, where["vae"], device, torch.bfloat16)

    def __call__(self, text: str, seed: int, size: int, report: Report = lambda *_: None, last: bool = False):
        """A square picture. After the ``last`` nothing more can be drawn: the network makes room for a large picture."""
        import torch

        from native import packed

        steps = len(SIGMAS) - 1
        with picturelib.plainly(self.stage_name):
            now = torch.randn((1, 64, size // 16, size // 16), generator=torch.Generator().manual_seed(seed)).to(self.device)
            for i, (level, following) in enumerate(zip(SIGMAS, SIGMAS[1:])):
                report(f"step {i + 1}/{steps}", i / (steps + 1))
                now = now + self.network(now, self.words[text], level) * (following - level)
            report("", steps / (steps + 1))
            if last:
                self.network = self.words = None
            packed.free()  # the last step wants its memory in large pieces
            return picturelib.picture(self.decoder(now))
