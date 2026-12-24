"""The networks of Wan 2.2 14B, which goes on from a picture as the words say: the reader, UMT5 XXL, the one that draws
(two files of one kind, for coarse movement and for detail), and the VAE of Wan 2.1, between pictures and what is drawn.

Written after ComfyUI v0.48.2 (comfy/ldm/wan/model.py and vae.py, comfy/text_encoders/t5.py, GPL-3.0). The drawing network
and the VAE there are from Wan 2.1 (https://github.com/Wan-Video/Wan2.1, Apache-2.0): Copyright 2024-2025 The Alibaba Wan
Team Authors. All rights reserved. The text of the Apache licence is in flux2.LICENSE beside this file.
Changed here:
- only what goes on from one picture is left, on PyTorch alone, under the names the parts have in the files;
- the reader and the drawing network are made of single blocks, so that they can pass through the card one at a time;
- what makes the network draw in four steps (a LoRA) works beside the packed matrices instead of being mixed into them;
- each layer of the VAE that looks back keeps what it has seen itself, so a film goes through in pieces of any length.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from native.flux2 import level_waves, linear

WIDTH, HEADS, INNER, BLOCKS = 5120, 40, 13824, 40
READ, READ_HEADS, READ_INNER, READ_BLOCKS = 4096, 64, 10240, 24
WORDS = 512  # the drawing network always sees this many, the missing ones as zeros


# --- The reader ------------------------------------------------------------------------------------------------------


def buckets(words: int, device) -> torch.Tensor:
    """How far each word is from each other one, in 32 groups: 16 to each side, single words first, then wider and wider."""
    place = torch.arange(words, device=device)
    away = place[None] - place[:, None]
    far = away.abs()
    wide = 8 + (torch.log(far.clamp(min=1).float() / 8) / math.log(128 / 8) * 8).long()
    return torch.where(far < 8, far, wide.clamp(max=15)) + 16 * (away > 0)


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (linear(READ, READ) for _ in range(4))
        self.relative_attention_bias = nn.Embedding(32, READ_HEADS)

    def forward(self, x):
        q, k, v = (part(x).unflatten(-1, (READ_HEADS, -1)).transpose(1, 2) for part in (self.q, self.k, self.v))
        near = self.relative_attention_bias(buckets(x.shape[1], x.device)).permute(2, 0, 1)[None]
        return self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=near.to(q.dtype), scale=1.0).transpose(1, 2).flatten(2))


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.wi_0, self.wi_1, self.wo = linear(READ, READ_INNER), linear(READ, READ_INNER), linear(READ_INNER, READ)

    def forward(self, x):
        return self.wo(F.gelu(self.wi_0(x), approximate="tanh") * self.wi_1(x))


class ReaderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.ModuleList([
            nn.ModuleDict({"SelfAttention": SelfAttention(), "layer_norm": nn.RMSNorm(READ, eps=1e-6)}),
            nn.ModuleDict({"DenseReluDense": Dense(), "layer_norm": nn.RMSNorm(READ, eps=1e-6)})])

    def forward(self, x):
        x = x + self.layer[0]["SelfAttention"](self.layer[0]["layer_norm"](x))
        return x + self.layer[1]["DenseReluDense"](self.layer[1]["layer_norm"](x))


# --- The one that draws ----------------------------------------------------------------------------------------------


def places(frames: int, rows: int, columns: int, device) -> torch.Tensor:
    """How far the numbers of a head turn for each spot of the film, as cosines and sines."""
    each = WIDTH // HEADS
    side = 2 * (each // 6)
    turns = []
    for count, size in zip((frames, rows, columns), (each - 2 * side, side, side)):
        speed = 1.0 / 10000 ** torch.linspace(0, (size - 2) / size, size // 2, dtype=torch.float64, device=device)
        turns.append(torch.arange(count, dtype=torch.float64, device=device)[:, None] * speed)
    turn = torch.cat([turns[0][:, None, None].expand(-1, rows, columns, -1), turns[1][None, :, None].expand(frames, -1, columns, -1),
                      turns[2][None, None].expand(frames, rows, -1, -1)], dim=-1).flatten(0, 2)
    return torch.stack([turn.cos(), turn.sin()]).float()


def _rope(x, pe):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack([a * pe[0] - b * pe[1], a * pe[1] + b * pe[0]], dim=-1).flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(WIDTH, WIDTH) for _ in range(4))
        self.norm_q, self.norm_k = nn.RMSNorm(WIDTH, eps=1e-6), nn.RMSNorm(WIDTH, eps=1e-6)

    def forward(self, x, other=None, pe=None):
        """Looks at ``other``, or at ``x`` itself."""
        def heads(made, turned: bool):
            made = made.unflatten(-1, (HEADS, -1)).transpose(1, 2)
            return _rope(made, pe) if turned else made

        other = x if other is None else other
        q, k = heads(self.norm_q(self.q(x)), pe is not None), heads(self.norm_k(self.k(other)), pe is not None)
        return self.o(F.scaled_dot_product_attention(q, k, heads(self.v(other), False)).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.cross_attn, self.norm3 = Attention(), Attention(), nn.LayerNorm(WIDTH, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, INNER), nn.GELU(approximate="tanh"), nn.Linear(INNER, WIDTH))
        self.modulation = nn.Parameter(torch.empty(1, 6, WIDTH))

    def forward(self, x, mod, text, pe):
        mod = (self.modulation + mod).chunk(6, dim=1)
        x = torch.addcmul(x, self.self_attn(moved(x, mod[0], mod[1]), pe=pe), mod[2])
        x = x + self.cross_attn(self.norm3(x), text)
        return torch.addcmul(x, self.ffn(moved(x, mod[3], mod[4])), mod[5])


def moved(x, shift, scale):
    return torch.addcmul(shift, F.layer_norm(x, (x.shape[-1],), eps=1e-6), 1 + scale)


class Head(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.head, self.modulation = nn.Linear(WIDTH, 4 * channels), nn.Parameter(torch.empty(1, 2, WIDTH))

    def forward(self, x, level):
        return self.head(moved(x, *(self.modulation + level).chunk(2, dim=1)))


class Ends(nn.Module):
    """What comes before the blocks and after them."""

    def __init__(self, seen: int = 36, channels: int = 16):
        super().__init__()
        self.patch_embedding = nn.Conv3d(seen, WIDTH, (1, 2, 2), stride=(1, 2, 2))
        self.text_embedding = nn.Sequential(nn.Linear(READ, WIDTH), nn.GELU(approximate="tanh"), nn.Linear(WIDTH, WIDTH))
        self.time_embedding = nn.Sequential(nn.Linear(256, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(WIDTH, 6 * WIDTH))
        self.head = Head(channels)

    def forward(self, seen: torch.Tensor, text: torch.Tensor, level: float, blocks) -> torch.Tensor:
        """Which way each number of the film goes from noise. ``seen`` (1 x channels x frames x rows x columns) is the film,
        which frames are given, and the given ones; ``level`` is how much of it is noise. ``blocks`` gives one after another."""
        dtype = self.head.modulation.dtype
        x = F.conv3d(seen.float(), self.patch_embedding.weight.float(), self.patch_embedding.bias.float(), stride=(1, 2, 2)).to(dtype)
        size = x.shape[2:]
        x, pe, text = x.flatten(2).transpose(1, 2), places(*size, x.device), self.text_embedding(text.to(dtype))
        level = self.time_embedding(level_waves(level, x.device).to(dtype))[:, None]
        mod = self.time_projection(level).unflatten(-1, (6, WIDTH))[:, 0]
        for block in blocks:
            x = block(x, mod, text, pe)
            del block  # its room is for the next
        x = self.head(x, level).float().unflatten(-1, (2, 2, -1)).unflatten(1, size)
        return x.permute(0, 6, 1, 2, 4, 3, 5).flatten(5, 6).flatten(3, 4)


class Leaning(nn.Module):
    """A matrix with a small change beside it, which passes through few numbers."""

    def __init__(self, layer: nn.Module, down: torch.Tensor, up: torch.Tensor):
        super().__init__()
        self.layer = layer
        self.register_buffer("down", down)
        self.register_buffer("up", up)

    def forward(self, x):
        return self.layer(x).add_(F.linear(F.linear(x, self.down), self.up))


# --- The VAE ---------------------------------------------------------------------------------------------------------


class Causal(nn.Conv3d):
    """Sees the two frames before each, and never one after it. Before the first there is nothing."""

    def __init__(self, inside: int, outside: int, size: int | tuple[int, int, int], sides: int = 0):
        super().__init__(inside, outside, size, padding=(0, sides, sides))
        self.past = None

    def forward(self, x):
        back = self.kernel_size[0] - 1
        if back:
            past = x.new_zeros(*x.shape[:2], back, *x.shape[3:]) if self.past is None else self.past
            x = torch.cat([past, x], dim=2)
            self.past = x[:, :, -back:].clone()
        return super().forward(x)


class Norm(nn.Module):
    def __init__(self, width: int, dims: int = 3):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width, *[1] * dims))

    def forward(self, x):
        return F.normalize(x, dim=1) * len(self.gamma)**0.5 * self.gamma


class Residual(nn.Module):
    def __init__(self, inside: int, outside: int):
        super().__init__()
        self.residual = nn.Sequential(Norm(inside), nn.SiLU(), Causal(inside, outside, 3, 1),
                                      Norm(outside), nn.SiLU(), nn.Identity(), Causal(outside, outside, 3, 1))
        self.shortcut = Causal(inside, outside, 1) if inside != outside else nn.Identity()

    def forward(self, x):
        return self.residual(x) + self.shortcut(x)


def each_frame(layer, x):
    made = layer(x.transpose(1, 2).flatten(0, 1))
    return made.unflatten(0, (x.shape[0], -1)).transpose(1, 2)


class Look(nn.Module):
    """Each spot of a frame looks at all the others of that frame."""

    def __init__(self, width: int):
        super().__init__()
        self.norm, self.to_qkv, self.proj = Norm(width, 2), nn.Conv2d(width, 3 * width, 1), nn.Conv2d(width, width, 1)

    def _frames(self, x):
        q, k, v = (part.flatten(2).transpose(1, 2)[:, None] for part in self.to_qkv(self.norm(x)).chunk(3, dim=1))
        return self.proj(F.scaled_dot_product_attention(q, k, v)[:, 0].transpose(1, 2).reshape(x.shape))

    def forward(self, x):
        return x + each_frame(self._frames, x)


class Smaller(nn.Module):
    """Half the rows and columns, and with ``time`` half the frames too; the very first one stays on its own."""

    def __init__(self, width: int, time: bool):
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(width, width, 3, stride=2))
        self.time_conv = nn.Conv3d(width, width, (3, 1, 1), stride=(2, 1, 1)) if time else None
        self.past = None

    def forward(self, x):
        x = each_frame(self.resample, x)
        if self.time_conv is None:
            return x
        past, self.past = self.past, x[:, :, -1:].clone()
        return x if past is None else self.time_conv(torch.cat([past, x], dim=2))


class Larger(nn.Module):
    """Twice the rows and columns, and with ``time`` twice the frames too; the very first one stays on its own."""

    def __init__(self, width: int, time: bool):
        super().__init__()
        self.resample = nn.Sequential(nn.Upsample(scale_factor=2.0, mode="nearest-exact"), nn.Conv2d(width, width // 2, 3, padding=1))
        self.time_conv = Causal(width, 2 * width, (3, 1, 1)) if time else None
        self.past = None  # whether the first frame has been here

    def forward(self, x):
        if self.time_conv is not None and self.past:
            x = self.time_conv(x).unflatten(1, (2, -1)).movedim(1, 3).flatten(2, 3)
        self.past = True
        return each_frame(self.resample, x)


class Half(nn.Module):
    """What the two halves of the VAE share: a film goes through piece by piece."""

    def __init__(self):
        super().__init__()
        # From what the files hold to what the drawing network sees: less the mean, over the spread, for each channel.
        self.mean = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                     0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
        self.spread = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                       3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]

    def forget(self) -> None:
        """Before another film, and after it to free the memory."""
        for part in self.modules():
            if hasattr(part, "past"):
                part.past = None

    def scales(self, like):
        return (like.new_tensor(v, dtype=torch.float32).view(1, -1, 1, 1, 1) for v in (self.mean, self.spread))


class Encoder(Half):
    def __init__(self, width: int = 96, channels: int = 16):
        super().__init__()
        steps, now = [], width
        for i, wide in enumerate((width, 2 * width, 4 * width, 4 * width)):
            steps += [Residual(now, wide), Residual(wide, wide), *([Smaller(wide, i > 0)] if i < 3 else [])]
            now = wide
        self.encoder = nn.ModuleDict({
            "conv1": Causal(3, width, 3, 1), "downsamples": nn.Sequential(*steps),
            "middle": nn.Sequential(Residual(now, now), Look(now), Residual(now, now)),
            "head": nn.Sequential(Norm(now), nn.SiLU(), Causal(now, 2 * channels, 3, 1))})
        self.conv1 = Causal(2 * channels, 2 * channels, 1)

    def forward(self, film):
        """1 x 3 x frames x rows x columns, from -1 to 1: one frame, then groups of four."""
        self.forget()
        made = []
        for piece in (film[:, :, max(0, end - 4):end] for end in range(1, film.shape[2] + 1, 4)):
            for part in self.encoder.values():
                piece = part(piece)
            made.append(self.conv1(piece).chunk(2, dim=1)[0])
        self.forget()
        mean, spread = self.scales(film)
        return (torch.cat(made, dim=2).float() - mean) / spread


class Decoder(Half):
    def __init__(self, width: int = 96, channels: int = 16):
        super().__init__()
        now = 4 * width
        steps = []
        for i, wide in enumerate((4 * width, 4 * width, 2 * width, width)):
            steps += [Residual(now, wide), Residual(wide, wide), Residual(wide, wide), *([Larger(wide, i < 2)] if i < 3 else [])]
            now = wide // 2
        self.conv2 = Causal(channels, channels, 1)
        self.decoder = nn.ModuleDict({
            "conv1": Causal(channels, 4 * width, 3, 1), "middle": nn.Sequential(Residual(4 * width, 4 * width), Look(4 * width), Residual(4 * width, 4 * width)),
            "upsamples": nn.Sequential(*steps), "head": nn.Sequential(Norm(width), nn.SiLU(), Causal(width, 3, 3, 1))})

    def forward(self, made):
        """Gives the frames as they come: one, then four for each further step in time."""
        self.forget()
        mean, spread = self.scales(made)
        for piece in (made.float() * spread + mean).to(self.conv2.weight.dtype).split(1, dim=2):
            piece = self.conv2(piece)
            for part in self.decoder.values():
                piece = part(piece)
            yield piece
        self.forget()
