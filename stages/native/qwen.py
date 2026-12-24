"""The networks of Qwen-Image 2.1: the one that draws, and the one that makes a picture of it. The reader of the words,
Qwen3 VL 8B, is made of the same layers as FLUX.2 klein's, only larger; they are in flux2.py.

Written after ComfyUI v0.48.2 (comfy/ldm/qwen_image21/model.py and wan/vae2_2.py, GPL-3.0). The drawing network there is
from diffusers (Apache-2.0): Copyright 2025 Qwen-Image Team, The InstantX Team and The HuggingFace Team. The other is laid
out like the VAE of Wan 2.2 (Apache-2.0): Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved. The text of
the Apache licence is in flux2.LICENSE beside this file.
Changed here:
- only what drawing from words uses is left, on PyTorch alone, under the names the parts have in the files;
- the words go through the drawing network once for a picture, and what the picture looks up of them is kept;
- the VAE has no time, and works in strips.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from native.flux2 import level_waves, linear, places, rope
from native.moss import Norm

WIDTH, HEADS, INNER, BLOCKS = 4096, 32, 12288, 32
AXES, THETA = (16, 56, 56), 10000  # how many of the 128 numbers of a head turn with the order, the row and the column
READ, READ_INNER, READ_LAYERS, READ_THETA = 4096, 12288, 36, 5e6
AT_ONCE = 1024  # tokens whose numbers are spread out at a time: they become six times as many
STRIP = 2**24  # numbers that a layer of the VAE makes at a time


# --- The one that draws ----------------------------------------------------------------------------------------------


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q, self.to_k, self.to_v = (linear(WIDTH, WIDTH) for _ in range(3))
        self.to_out = nn.ModuleList([linear(WIDTH, WIDTH)])
        self.norm_q, self.norm_k = nn.RMSNorm(WIDTH // HEADS, eps=1e-6), nn.RMSNorm(WIDTH // HEADS, eps=1e-6)

    def forward(self, x, pe, words):
        """``words`` is what to look up in the words, for the picture. Without it these are the words themselves: each sees
        only those before it. Returns also what there is to look up here."""
        q, k, v = (part(x).unflatten(-1, (HEADS, -1)).transpose(1, 2) for part in (self.to_q, self.to_k, self.to_v))
        q, k = rope(self.norm_q(q), pe), rope(self.norm_k(k), pe)
        mine = k, v
        if words:
            k, v = (torch.cat(pair, dim=2) for pair in zip(words, mine))
        seen = F.scaled_dot_product_attention(q, k, v, is_causal=not words)
        return self.to_out[0](seen.transpose(1, 2).flatten(2)), mine


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up, self.out = linear(WIDTH, 2 * INNER), linear(INNER, WIDTH)

    def forward(self, x):
        out = torch.empty_like(x)
        for part, place in zip(x.split(AT_ONCE, dim=1), out.split(AT_ONCE, dim=1)):
            gate, up = self.gate_up(part).chunk(2, dim=-1)
            place.copy_(self.out(F.silu(gate) * up))
        return out


def scaled(x, scale):
    return F.layer_norm(x, x.shape[-1:], eps=1e-6) * (1 + scale)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn, self.img_mlp = Attention(), Dense()

    def forward(self, x, mod, pe, words=None):
        seen, mine = self.attn(scaled(x, mod[0]), pe, words)
        x = x + seen * mod[1]
        return x + self.img_mlp(scaled(x, mod[2])) * mod[3], mine


class Qwen(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.time_text_embed = nn.ModuleDict({"timestep_embedder": nn.ModuleDict({"linear_1": linear(256, WIDTH), "linear_2": linear(WIDTH, WIDTH)})})
        self.txt_in = nn.ModuleDict({"text_norm": Norm(READ), "in_layer": linear(READ, WIDTH), "out_layer": linear(WIDTH, WIDTH)})
        self.img_in = linear(channels, WIDTH)
        self.modulation = nn.Sequential(nn.SiLU(), linear(WIDTH, 4 * WIDTH))
        self.transformer_blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.norm_out, self.proj_out = nn.ModuleDict({"linear": linear(WIDTH, WIDTH)}), linear(WIDTH, channels)

    def _at(self, level: float):
        """How much noise there is, as the network takes it, and what each block is moved by for it."""
        weight = self.img_in.weight
        # Rounded as the network was trained: first the thousandths, then the level.
        level = float((torch.tensor(level * 1000).to(weight.dtype) / 1000).to(weight.dtype))
        embed = self.time_text_embed["timestep_embedder"]
        vec = embed["linear_2"](F.silu(embed["linear_1"](level_waves(level, weight.device).to(weight.dtype))))
        scale1, gate1, scale2, gate2 = self.modulation(vec)[:, None].chunk(4, dim=-1)
        return vec, (scale1, gate1.tanh(), scale2, gate2.tanh())

    def words(self, text: torch.Tensor) -> list:
        """What a picture looks up of the words, in each block. It is the same for every step."""
        x = self.txt_in["text_norm"](text).to(self.img_in.weight.dtype)
        x = self.txt_in["out_layer"](F.gelu(self.txt_in["in_layer"](x), approximate="tanh"))
        _, mod = self._at(0.0)
        pe = places(torch.arange(x.shape[1], device=x.device)[:, None].expand(-1, 3), THETA, AXES)
        kept = []
        for block in self.transformer_blocks:
            x, mine = block(x, mod, pe)
            kept.append(mine)
        return kept

    def forward(self, now: torch.Tensor, words: list, level: float) -> torch.Tensor:
        """Which way the picture (1 x 64 x rows x columns) goes from noise. ``level`` is how much of it is noise, from 1 to 0."""
        rows, columns = (torch.arange(n, device=now.device) - (n - n // 2) for n in now.shape[2:])
        after = torch.tensor([words[0][0].shape[2]], device=now.device)
        pe = places(torch.cartesian_prod(after, rows, columns), THETA, AXES)
        x = self.img_in(now.flatten(2).transpose(1, 2).to(self.img_in.weight.dtype))
        vec, mod = self._at(level)
        for block, seen in zip(self.transformer_blocks, words):
            x, _ = block(x, mod, pe, seen)
        x = self.proj_out(scaled(x, self.norm_out["linear"](F.silu(vec))[:, None]))
        return x.transpose(1, 2).reshape(now.shape).float()


# --- The one that makes a picture of it ------------------------------------------------------------------------------


def in_strips(layer, x: torch.Tensor, beside: int, times: int = 1) -> torch.Tensor:
    """What ``layer`` makes of ``x``, a few rows at a time, with as many rows ``beside`` them as it looks at. The result has
    ``times`` as many rows."""
    rows = x.shape[2]
    each = max(1, rows * STRIP // (x.numel() * times**2))
    if rows <= each:
        return layer(x)
    out = None
    for a in range(0, rows, each):
        b, first = min(rows, a + each), max(0, a - beside)
        made = layer(x[:, :, first:b + beside])[:, :, (a - first) * times:(b - first) * times]
        if out is None:
            out = made.new_empty(*made.shape[:2], rows * times, made.shape[3])
        out[:, :, a * times:b * times] = made
    return out


class Even(nn.Module):
    """Each spot's numbers are brought to the same length."""

    def __init__(self, width: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width, 1, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * len(self.gamma) ** 0.5 * self.gamma


class Residual(nn.Module):
    def __init__(self, inside: int, outside: int):
        super().__init__()
        self.residual = nn.Sequential(Even(inside), nn.SiLU(), nn.Conv2d(inside, outside, 3, padding=1),
                                      Even(outside), nn.SiLU(), nn.Identity(), nn.Conv2d(outside, outside, 3, padding=1))
        self.shortcut = nn.Conv2d(inside, outside, 1) if inside != outside else nn.Identity()

    def forward(self, x):
        return in_strips(lambda part: self.residual(part) + self.shortcut(part), x, 2)


class Look(nn.Module):
    """Each spot looks at all the others."""

    def __init__(self, width: int):
        super().__init__()
        self.norm, self.to_qkv, self.proj = Even(width), nn.Conv2d(width, 3 * width, 1), nn.Conv2d(width, width, 1)

    def forward(self, x):
        q, k, v = (part.flatten(2).transpose(1, 2)[:, None] for part in self.to_qkv(self.norm(x)).chunk(3, dim=1))
        return x + self.proj(F.scaled_dot_product_attention(q, k, v)[:, 0].transpose(1, 2).reshape(x.shape))


class Larger(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.resample = nn.Sequential(nn.Upsample(scale_factor=2.0, mode="nearest-exact"), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return in_strips(self.resample, x, 1, 2)


class Up(nn.Module):
    """Three layers, and twice the rows and columns if ``larger``. What came in is then added, its channels dealt out to the
    four spots that each becomes. The network was made for films: with ``time`` they are dealt to two frames, the second counts."""

    def __init__(self, inside: int, outside: int, larger: bool, time: bool):
        super().__init__()
        layers = [Residual(inside if i == 0 else outside, outside) for i in range(3)]
        self.upsamples = nn.Sequential(*layers, *([Larger(outside)] if larger else []))
        frames = 2 if time else 1
        self.dealt = [((channel * frames + frames - 1) * 4 + spot) * inside // (outside * frames * 4)
                      for channel in range(outside) for spot in range(4)] if larger else None

    def forward(self, x):
        made = self.upsamples(x)
        return made if self.dealt is None else made.add_(in_strips(lambda part: F.pixel_shuffle(part[:, self.dealt], 2), x, 0, 2))


class Decoder(nn.Module):
    # From what the drawing network sees to what the file holds: times the spread, plus the mean, for each channel.
    MEAN = (0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
            2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
            -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
            -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304)
    SPREAD = (3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
              3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
              3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
              3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959, 3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161)

    def __init__(self, width: int = 144):
        super().__init__()
        channels, most = len(self.MEAN), 8 * width
        self.conv2 = nn.Conv2d(channels, channels, 1)
        sizes = [most, most, most, 4 * width, 2 * width, width]
        self.decoder = nn.ModuleDict({
            "conv1": nn.Conv2d(channels, most, 3, padding=1), "middle": nn.Sequential(Residual(most, most), Look(most), Residual(most, most)),
            "upsamples": nn.Sequential(*(Up(a, b, larger=i < 4, time=i < 3) for i, (a, b) in enumerate(zip(sizes, sizes[1:])))),
            "head": nn.Sequential(Even(width), nn.SiLU(), nn.Conv2d(width, 4, 3, padding=1))})

    def load_safetensors(self, path: str) -> None:
        """The file has a place for time everywhere, of length 1."""
        from safetensors import safe_open

        with safe_open(path, "pt") as file:
            self.load_state_dict({name: file.get_tensor(name).reshape(wanted.shape) for name, wanted in self.state_dict().items()}, strict=True, assign=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """1 x 64 x rows x columns -> 1 x 3 x 16 rows x 16 columns, from -1 to 1. The network also makes a fourth channel, how solid
        the picture is; it is noise around solid."""
        mean, spread = (x.new_tensor(v).view(1, -1, 1, 1) for v in (self.MEAN, self.SPREAD))
        x = self.conv2((x * spread + mean).to(self.conv2.weight.dtype))
        for name in ("conv1", "middle", "upsamples"):
            x = self.decoder[name](x)
        return in_strips(self.decoder["head"], x, 1)[:, :3]
