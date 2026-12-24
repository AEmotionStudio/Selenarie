"""Wan 2.2 14B, run by Selenarie itself: goes on from a picture as words say, for up to five seconds.

The networks are in stages/native/wan.py. The way from noise to a film is the one of ComfyUI (GPL-3.0) and its template for
this model: the same noise for a seed, two steps with the network for coarse movement and two with the one for detail, each
with the small change (LoRA) that lets it do with so few.
Each network is 14 GB, more than most cards hold. Its 40 blocks pass through the card one after another, and while one
works, the next ones are read from the disk, or from the memory where the system still has them.
"""

from __future__ import annotations

import contextlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import picturelib
from modelfiles import need_path
from picturelib import Report

FILES = {"clip": ("text_encoders", "umt5_xxl_int8_convrot.safetensors"),
         "vae": ("vae", "wan_2.1_vae.safetensors"),
         "coarse": ("diffusion_models", "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"),
         "coarse_change": ("loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"),
         "fine": ("diffusion_models", "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"),
         "fine_change": ("loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors")}
STEPS, SHIFT = {"coarse": 2, "fine": 2}, 5.0
# MiB of the card, and of the computer's memory. With the card's capped, five seconds were made within 3400; PyTorch itself
# comes on top.
NEEDS, MEMORY = 4200, 5000
AHEAD = 2  # blocks that wait, 370 MB each


def files(stage_name: str) -> dict[str, Path]:
    return {key: need_path(stage_name, kind, name, "Wan 2.2") for key, (kind, name) in FILES.items()}


def sigmas() -> list[float]:
    """How much noise is left before each step, and 0 at the end."""
    count = sum(STEPS.values())
    return [SHIFT * share / (1 + (SHIFT - 1) * share) for share in ((count - i) / count for i in range(count))] + [0.0]


def one_by_one(read, wanted, device: str):
    """What ``read`` makes of each of the ``wanted``, on the card, while the next ones are being read."""
    todo, waiting = iter(wanted), deque()
    with ThreadPoolExecutor(1) as helper:
        for one in todo:
            waiting.append(helper.submit(read, one))
            if len(waiting) > AHEAD:
                yield waiting.popleft().result().to(device, non_blocking=True)
        while waiting:
            yield waiting.popleft().result().to(device, non_blocking=True)


class Wan:
    """One film: reads the words, looks at the picture, draws."""

    def __init__(self, stage_name: str, where: dict[str, Path], device: str = "cuda"):
        import torch

        self.stage_name, self.where, self.device = stage_name, where, device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        picturelib.start(stage_name, device)

    def read(self, words: str):
        import torch

        from native import packed, wan
        from native import words as pieces

        file = packed.File(self.stage_name, self.where["clip"], self.device, torch.float32)
        with file.named():
            cut = pieces.umt5(bytes(file.file.get_tensor("spiece_model").cpu().numpy().tobytes()))
        x = file.rows("shared", cut.encode(words).ids)[None].to(self.device)
        for i in range(wan.READ_BLOCKS):
            x = file.part(wan.ReaderBlock, f"encoder.block.{i}.")(x)
        x = file.part(lambda: torch.nn.RMSNorm(wan.READ, eps=1e-6), "encoder.final_layer_norm.")(x)
        return torch.nn.functional.pad(x, (0, 0, 0, max(0, wan.WORDS - x.shape[1])))

    def half_of_vae(self, kind):
        import torch

        from native import packed

        return packed.load(self.stage_name, kind, self.where["vae"], self.device, torch.bfloat16 if self.device == "cuda" else torch.float32)

    def look(self, picture, count: int):
        """What is given: which frames, and the picture followed by nothing but grey."""
        import torch

        from native import wan

        film = torch.zeros(1, 3, count, *picture.shape[2:], dtype=torch.bfloat16 if self.device == "cuda" else torch.float32, device=self.device)
        film[:, :, 0] = picture
        given = self.half_of_vae(wan.Encoder)(film)
        which = torch.zeros(1, 4, *given.shape[2:], device=self.device)
        which[:, :, 0] = 1
        return torch.cat([which, given], dim=1)

    def network(self, which: str):
        """The ends of one of the two that draw, and what reads its block of a number."""
        import torch

        from native import packed, wan

        file = packed.File(self.stage_name, self.where[which], "cpu", self.dtype)
        change = packed.File(self.stage_name, self.where[f"{which}_change"], "cpu", self.dtype)

        def read(i: int):
            block = file.part(wan.Block, f"blocks.{i}.")
            with change.named():
                for name, layer in list(block.named_modules()):
                    if isinstance(layer, (packed.Packed, torch.nn.Linear)):
                        at = f"diffusion_model.blocks.{i}.{name}."
                        down, up = (change.file.get_tensor(f"{at}lora_{way}.weight") for way in ("down", "up"))
                        up = up * (float(change.file.get_tensor(f"{at}alpha")) / down.shape[0])
                        block.set_submodule(name, wan.Leaning(layer, down.to(self.dtype), up.to(self.dtype)))
            # In memory that the card can fetch from by itself.
            return block._apply(lambda x: x.pin_memory()) if self.device == "cuda" else block

        return file.part(wan.Ends).to(self.device), read

    def __call__(self, words: str, picture, seed: int, count: int, report: Report = lambda *_: None):
        """The frames, as pictures. ``picture`` is the first; its sides can be divided by 16. ``count`` is 1 and a multiple of 4."""
        import torch

        from native import packed, wan

        with picturelib.plainly(self.stage_name):
            report("Reading your words", 0.0)
            text = self.read(words)
            packed.free()
            report("Looking at the picture", 0.08)
            given = self.look(picturelib.pixels(picture, self.device), count)
            packed.free()
            now = torch.randn((1, 16, *given.shape[2:]), generator=torch.Generator().manual_seed(seed)).to(self.device)
            levels, step, all_steps = sigmas(), 0, sum(STEPS.values())
            for which, steps in STEPS.items():
                ends, read = self.network(which)
                # Closed here in any case, also when a step fails: the helper has to end before its files do.
                with contextlib.closing(one_by_one(read, list(range(wan.BLOCKS)) * steps, self.device)) as blocks:
                    for _ in range(steps):
                        word = f"{'Making the movement' if which == 'coarse' else 'Adding detail'}: step {step + 1}/{all_steps}"

                        def told():
                            for i in range(wan.BLOCKS):
                                report(word, 0.1 + 0.8 * (step + i / wan.BLOCKS) / all_steps)
                                yield next(blocks)

                        way = ends(torch.cat([now, given], dim=1), text, levels[step], told())
                        now = now + way * (levels[step + 1] - levels[step])
                        step += 1
                del ends, read, blocks
                packed.free()
            report("Turning it into pictures", 0.9)
            frames = [picturelib.picture(piece[:, :, i]) for piece in self.half_of_vae(wan.Decoder)(now) for i in range(piece.shape[2])]
            packed.free()  # the frames are cut out next, by a model that asks first how much of the card is free
            return frames
