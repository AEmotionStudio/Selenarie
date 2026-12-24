"""The networks of MOSS-Image: the reader of the words, and the one that draws. What makes a picture of it is FLUX.2's.

Written after ComfyUI v0.48.2 (comfy/ldm/moss_image/model.py, comfy/text_encoders/qwen35.py, GPL-3.0). The drawing network
there is from MOSS-Image by the OpenMOSS Team (Apache-2.0), the reader, Qwen3.5 9B, from transformers (Apache-2.0):
Copyright 2018- The Hugging Face team, and Copyright 2025 The Qwen Team and The HuggingFace Inc. team, all rights
reserved. The text of the Apache licence is in flux2.LICENSE beside this file.
Changed here:
- only what drawing from words uses is left, on PyTorch alone, under the names the parts have in the files;
- the reader is made of single layers, so that they can be on the card one at a time;
- its memory goes from word to word, not in blocks of 64, which gives the same numbers;
- packed matrices are multiplied by packed.py.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from native.flux2 import level_waves, linear, places

WIDTH, HEADS, INNER = 3072, 24, 8192
READ, READ_INNER, READ_LAYERS = 4096, 12288, 32


class Norm(nn.RMSNorm):
    """RMSNorm whose numbers are kept as what they are more than 1."""

    def __init__(self, size: int):
        super().__init__(size, eps=1e-6)

    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype) + 1, self.eps)


# --- The reader: Qwen3.5 9B. Three of four layers have a memory they rewrite word by word, the fourth looks back at all ---


class Memory(nn.Module):
    """A gated delta net: for each head a matrix, which fades, and in which each word corrects what is stored under its key."""

    def __init__(self, heads: int = 32, key_heads: int = 16, each: int = 128):
        super().__init__()
        self.heads, self.each, self.keys, self.values = heads, each, key_heads * each, heads * each
        everything = 2 * self.keys + self.values
        self.in_proj_qkv, self.in_proj_z, self.out_proj = linear(READ, everything), linear(READ, self.values), linear(self.values, READ)
        self.in_proj_b, self.in_proj_a = linear(READ, heads), linear(READ, heads)
        self.dt_bias, self.A_log = nn.Parameter(torch.empty(heads)), nn.Parameter(torch.empty(heads))
        self.conv1d = nn.Conv1d(everything, everything, 4, groups=everything, padding=3, bias=False)
        self.norm = nn.RMSNorm(each, eps=1e-6)

    def forward(self, x, *_):
        mixed = F.silu(self.conv1d(self.in_proj_qkv(x).transpose(1, 2))[:, :, :x.shape[1]]).transpose(1, 2)
        q, k, v = (part[0].unflatten(-1, (-1, self.each)) for part in mixed.split([self.keys, self.keys, self.values], dim=-1))
        q, k = (F.normalize(part, dim=-1).repeat_interleave(self.heads // part.shape[1], dim=1) for part in (q, k))
        write = self.in_proj_b(x)[0].sigmoid()[..., None, None]
        keep = (-self.A_log.exp() * F.softplus(self.in_proj_a(x)[0] + self.dt_bias)).exp()[..., None, None]
        stored, read = x.new_zeros(self.heads, self.each, self.each), []
        for t in range(x.shape[1]):
            key = k[t, :, None]
            stored = stored * keep[t]
            stored = stored + key.transpose(1, 2) * (write[t] * (v[t, :, None] - key @ stored))
            read.append(q[t, :, None] @ stored)
        out = self.norm(torch.stack(read)[:, :, 0] * self.each**-0.5) * F.silu(self.in_proj_z(x)[0].unflatten(-1, (-1, self.each)))
        return self.out_proj(out.flatten(1)[None])


class LookBack(nn.Module):
    def __init__(self, heads: int = 16, groups: int = 4, each: int = 256):
        super().__init__()
        self.each, self.repeat = each, heads // groups
        self.q_proj, self.o_proj = linear(READ, heads * each * 2), linear(heads * each, READ)
        self.k_proj, self.v_proj = linear(READ, groups * each), linear(READ, groups * each)
        self.q_norm, self.k_norm = Norm(each), Norm(each)

    def forward(self, x, cos, sin):
        q, gate = self.q_proj(x).unflatten(-1, (-1, self.each * 2)).chunk(2, dim=-1)
        k, v = (part(x).unflatten(-1, (-1, self.each)) for part in (self.k_proj, self.v_proj))
        q, k, v = (part.transpose(1, 2) for part in (self.q_norm(q), self.k_norm(k), v))
        q, k = _partly_turned(q, cos, sin), _partly_turned(k, cos, sin)
        k, v = (part.repeat_interleave(self.repeat, dim=1) for part in (k, v))
        seen = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)
        return self.o_proj((seen * gate.sigmoid()).flatten(2))


def _partly_turned(x, cos, sin):
    a, b, rest = x.split([cos.shape[-1], cos.shape[-1], x.shape[-1] - 2 * cos.shape[-1]], dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos, rest], dim=-1)


class ReaderMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = linear(READ, READ_INNER), linear(READ, READ_INNER), linear(READ_INNER, READ)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ReaderLayer(nn.Module):
    def __init__(self, number: int):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm, self.mlp = Norm(READ), Norm(READ), ReaderMLP()
        self.kind = "self_attn" if number % 4 == 3 else "linear_attn"
        self.add_module(self.kind, LookBack() if number % 4 == 3 else Memory())

    def forward(self, x):
        speed = 1.0 / 1e7 ** (torch.arange(0, 64, 2, device=x.device).float() / 64)
        turn = torch.arange(x.shape[1], device=x.device).float()[:, None] * speed
        x = x + self.get_submodule(self.kind)(self.input_layernorm(x), turn.cos(), turn.sin())
        return x + self.mlp(self.post_attention_layernorm(x))


# --- The one that draws ----------------------------------------------------------------------------------------------


def situ(x, gate):
    """A gate whose two sides are softly held below 4 and 25."""
    return torch.tanh(gate / 4).mul_(torch.sigmoid(gate)).mul_((x / 25).tanh_()).mul_(100)


def attention(q, k, v, q_norm, k_norm, pe):
    def rope(x):
        a, b = x.float().chunk(2, dim=-1)
        return torch.cat([a * pe[0] - b * pe[1], a * pe[1] + b * pe[0]], dim=-1).type_as(x)

    q, k, v = (x.unflatten(-1, (HEADS, -1)).transpose(1, 2) for x in (q, k, v))
    return F.scaled_dot_product_attention(rope(q_norm(q)), rope(k_norm(k)), v).transpose(1, 2).flatten(2)


def norm(size: int) -> nn.RMSNorm:
    return nn.RMSNorm(size, eps=1e-6)


class TextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2, self.q_norm, self.k_norm = norm(WIDTH), norm(WIDTH), norm(WIDTH // HEADS), norm(WIDTH // HEADS)
        self.qkv, self.proj = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.ffn_gate, self.ffn_up, self.ffn_down = nn.Linear(WIDTH, INNER), nn.Linear(WIDTH, INNER), nn.Linear(INNER, WIDTH)

    def forward(self, x, pe):
        x = x + self.proj(attention(*self.qkv(self.norm1(x)).chunk(3, dim=-1), self.q_norm, self.k_norm, pe))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj, self.blocks = nn.Linear(READ, WIDTH), nn.ModuleList(TextBlock() for _ in range(2))

    def forward(self, x, pe):
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, pe)
        return x


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2, self.q_norm, self.k_norm = norm(WIDTH), norm(WIDTH), norm(WIDTH // HEADS), norm(WIDTH // HEADS)
        self.proj = nn.ModuleDict({"qkv": linear(WIDTH, 3 * WIDTH), "o": linear(WIDTH, WIDTH),
                                   "ffn_up_gate": linear(WIDTH, 2 * INNER), "ffn_down": linear(INNER, WIDTH)})

    def forward(self, x, mod, pe):
        y = self.norm1(x) * (1 + mod[1]) + mod[0]
        x = x + self.proj["o"](attention(*self.proj["qkv"](y).chunk(3, dim=-1), self.q_norm, self.k_norm, pe)) * mod[2]
        y = self.norm2(x) * (1 + mod[4]) + mod[3]
        return x + self.proj["ffn_down"](situ(*self.proj["ffn_up_gate"](y).chunk(2, dim=-1))) * mod[5]


class Moss(nn.Module):
    def __init__(self, channels: int = 128, layers: int = 42):
        super().__init__()
        self.video_embedder, self.text_embedder = nn.Linear(channels, WIDTH), TextEmbedder()
        self.time_embedding = nn.Sequential(nn.Linear(256, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.shared_block_modulation, self.video_head_modulation = nn.Linear(WIDTH, 6 * WIDTH), nn.Linear(WIDTH, 2 * WIDTH)
        self.layers = nn.ModuleList(Block() for _ in range(layers))
        self.final_norm_video, self.final_linear_video = norm(WIDTH), linear(WIDTH, channels)

    def forward(self, picture: torch.Tensor, text: torch.Tensor, level: float, without: tuple[int, ...] = ()) -> torch.Tensor:
        """Which way ``picture`` (1 x 128 x rows x columns) goes from noise. ``level`` is how much of it is noise, from 1
        to 0. The layers ``without`` are left out."""
        dtype, device = self.video_embedder.weight.dtype, text.device
        rows, columns, words = *picture.shape[2:], text.shape[1]
        # The picture stands after the last word, its rows and columns counted from its middle.
        line = torch.arange(words, device=device).double()
        down, over = (torch.arange(n, device=device).double() - (n - 1) / 2 for n in (rows, columns))
        nothing = torch.zeros(1, device=device).double()
        pe = places(torch.cat([torch.cartesian_prod(nothing, nothing + words, down, over), torch.cartesian_prod(nothing, line, nothing, nothing)]), 10000)
        vec = self.time_embedding(level_waves(level, device).to(dtype))
        mod = self.shared_block_modulation(vec)[:, None].chunk(6, dim=-1)
        text = self.text_embedder(text.to(dtype), pe[:, rows * columns:])
        x = torch.cat([self.video_embedder(picture.flatten(2).transpose(1, 2).to(dtype)), text], dim=1)
        for i, layer in enumerate(self.layers):
            if i not in without:
                x = layer(x, mod, pe)
        shift, scale = self.video_head_modulation(vec)[:, None].chunk(2, dim=-1)
        x = self.final_linear_video(self.final_norm_video(x[:, :rows * columns]) * (1 + scale) + shift)
        return x.transpose(1, 2).reshape(picture.shape).float()
