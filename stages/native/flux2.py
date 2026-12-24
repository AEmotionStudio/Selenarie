"""The networks of FLUX.2 klein 4B: the reader of the words, the one that draws, and the one that makes a picture of it.

Written after ComfyUI v0.48.2 (comfy/ldm/flux, comfy/text_encoders/flux.py and llama.py, GPL-3.0). The drawing network
there is from Black Forest Labs (https://github.com/black-forest-labs/flux2, Apache-2.0). The reader, Qwen3 4B, is from
transformers (Apache-2.0): Copyright 2018- The Hugging Face team, and Copyright 2025 The Qwen team, Alibaba Group and the
HuggingFace Inc. team, all rights reserved. The text of the Apache licence is in flux2.LICENSE beside this file.
Changed here:
- only what klein uses is left, on PyTorch alone, under the names the parts have in the files;
- the reader ends after layer 27, the last whose thoughts are taken;
- packed matrices are unpacked when they are used (packed.py);
- the VAE can work in strips, which takes less memory.
"""

from __future__ import annotations

import math
import re
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from native.triposplat import Flux2Attention, Flux2ResnetBlock, diffusers_name

WIDTH, HEADS = 3072, 24
AXES, THETA = 32, 2000  # each of the four numbers of a place turns 32 of the 128 numbers of a head
READ, READ_AT = 2560, (9, 18, 27)  # the reader's width, and after how many layers its thoughts are taken


STRIP = 1024 * 128  # pixels that the VAE works on at a time


def linear(inside: int, outside: int) -> nn.Linear:
    return nn.Linear(inside, outside, bias=False)


# --- The reader: Qwen3 4B, without the layers that come after the last thought taken ---------------------------------


def _turned(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class ReaderAttention(nn.Module):
    def __init__(self, heads: int = 32, groups: int = 8, each: int = 128):
        super().__init__()
        self.each = each
        self.q_proj, self.o_proj = linear(READ, heads * each), linear(heads * each, READ)
        self.k_proj, self.v_proj = linear(READ, groups * each), linear(READ, groups * each)
        self.q_norm, self.k_norm = nn.RMSNorm(each, eps=1e-6), nn.RMSNorm(each, eps=1e-6)
        self.repeat = heads // groups

    def forward(self, x, cos, sin, mask):
        def split(y):
            return y.unflatten(-1, (-1, self.each))

        q, k, v = self.q_norm(split(self.q_proj(x))), self.k_norm(split(self.k_proj(x))), split(self.v_proj(x))
        q, k, v = (y.transpose(1, 2) for y in (q, k, v))
        q, k = _turned(q, cos, sin), _turned(k, cos, sin)
        k, v = (y.repeat_interleave(self.repeat, dim=1) for y in (k, v))
        return self.o_proj(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2))


class ReaderMLP(nn.Module):
    def __init__(self, inner: int = 9728):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = linear(READ, inner), linear(READ, inner), linear(inner, READ)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ReaderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = nn.RMSNorm(READ, eps=1e-6), nn.RMSNorm(READ, eps=1e-6)
        self.self_attn, self.mlp = ReaderAttention(), ReaderMLP()

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Reader(nn.Module):
    def __init__(self, words: int = 151936):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(words, READ)
        self.model.layers = nn.ModuleList(ReaderLayer() for _ in range(READ_AT[-1]))

    def forward(self, tokens: torch.Tensor, real: int) -> torch.Tensor:
        """``tokens`` is one row of numbers, of which the first ``real`` are text and the rest fill it up."""
        length = tokens.shape[1]
        x = self.model.embed_tokens(tokens)
        speed = 1.0 / 1e6 ** (torch.arange(0, 128, 2, device=x.device).float() / 128)
        turn = (torch.arange(length, device=x.device).float()[:, None] * speed).repeat(1, 2)
        mask = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        mask[:, real:] = False
        thoughts = []
        for i, layer in enumerate(self.model.layers, 1):
            x = layer(x, turn.cos().to(x.dtype), turn.sin().to(x.dtype), mask)
            if i in READ_AT:
                thoughts.append(x)
        return torch.cat(thoughts, dim=-1)


def tokenizer(merges: Path):
    """Text to Qwen's numbers. Its list of words follows from the list of what is joined to what: the 256 bytes, every
    joined pair in its order, and then the marks."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

    pairs = [tuple(line.split(" ")) for line in merges.read_text(encoding="utf-8").split("\n") if line and not line.startswith("#version")]
    shown = [*range(33, 127), *range(161, 173), *range(174, 256)]  # bytes that stand for themselves; the others get a sign from 256 on
    signs = [chr(b) for b in shown] + [chr(256 + i) for i in range(256 - len(shown))]
    words = {word: i for i, word in enumerate([*signs, *("".join(pair) for pair in pairs)])}
    made = Tokenizer(models.BPE(vocab=words, merges=pairs))
    made.normalizer = normalizers.NFC()
    pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    made.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern), "isolated"),
                                                  pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    made.decoder = decoders.ByteLevel()
    marks = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
             "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
             "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>",
             "<|file_sep|>", "<tool_response>", "</tool_response>", "<think>", "</think>"]
    made.add_tokens([AddedToken(mark, normalized=False, special=mark.startswith("<|")) for mark in marks])
    return made


# --- The one that draws ----------------------------------------------------------------------------------------------


class Scaled(nn.Module):
    """RMSNorm whose numbers are called ``scale``."""

    def __init__(self, size: int):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(size))

    def forward(self, x):
        return F.rms_norm(x, self.scale.shape, self.scale, 1e-6)


class QKNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_norm, self.key_norm = Scaled(WIDTH // HEADS), Scaled(WIDTH // HEADS)


class Gate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


class Modulation(nn.Module):
    def __init__(self, times: int):
        super().__init__()
        self.times, self.lin = times, linear(WIDTH, times * 3 * WIDTH)

    def forward(self, vec):
        return self.lin(F.silu(vec))[:, None].chunk(self.times * 3, dim=-1)


def moved(x, shift, scale):
    return F.layer_norm(x, x.shape[-1:], eps=1e-6) * (1 + scale) + shift


def places(ids: torch.Tensor) -> torch.Tensor:
    """How far the numbers of a head turn for tokens at these places (tokens x 4), as cosines and sines."""
    speed = 1.0 / THETA ** torch.linspace(0, (AXES - 2) / AXES, AXES // 2, dtype=torch.float64, device=ids.device)
    turn = (ids.double()[..., None] * speed).flatten(1)
    return torch.stack([turn.cos(), turn.sin()]).float()


def _rope(x, pe):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack([a * pe[0] - b * pe[1], a * pe[1] + b * pe[0]], dim=-1).flatten(-2).type_as(x)


def qkv_of(x, norm: QKNorm):
    q, k, v = x.unflatten(-1, (3, HEADS, -1)).permute(2, 0, 3, 1, 4)
    return norm.query_norm(q), norm.key_norm(k), v


def attention(q, k, v, pe):
    return F.scaled_dot_product_attention(_rope(q, pe), _rope(k, pe), v).transpose(1, 2).flatten(2)


class StreamAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.proj, self.norm = linear(WIDTH, WIDTH * 3), linear(WIDTH, WIDTH), QKNorm()


class DoubleBlock(nn.Module):
    """Words and picture each have their own numbers here, and look at each other."""

    def __init__(self):
        super().__init__()
        self.img_attn, self.txt_attn = StreamAttention(), StreamAttention()
        self.img_mlp, self.txt_mlp = (nn.Sequential(linear(WIDTH, WIDTH * 6), Gate(), linear(WIDTH * 3, WIDTH)) for _ in range(2))

    def forward(self, img, txt, img_mod, txt_mod, pe):
        of_txt = qkv_of(self.txt_attn.qkv(moved(txt, *txt_mod[:2])), self.txt_attn.norm)
        of_img = qkv_of(self.img_attn.qkv(moved(img, *img_mod[:2])), self.img_attn.norm)
        seen = attention(*(torch.cat(pair, dim=2) for pair in zip(of_txt, of_img)), pe)
        seen_txt, seen_img = seen.split([txt.shape[1], img.shape[1]], dim=1)
        img = img + self.img_attn.proj(seen_img) * img_mod[2]
        img = img + self.img_mlp(moved(img, *img_mod[3:5])) * img_mod[5]
        txt = txt + self.txt_attn.proj(seen_txt) * txt_mod[2]
        txt = txt + self.txt_mlp(moved(txt, *txt_mod[3:5])) * txt_mod[5]
        return img, txt


class SingleBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1, self.linear2, self.norm, self.act = linear(WIDTH, WIDTH * 9), linear(WIDTH * 4, WIDTH), QKNorm(), Gate()

    def forward(self, x, mod, pe):
        qkv, inner = self.linear1(moved(x, *mod[:2])).split([WIDTH * 3, WIDTH * 6], dim=-1)
        seen = attention(*qkv_of(qkv, self.norm), pe)
        return x + self.linear2(torch.cat([seen, self.act(inner)], dim=-1)) * mod[2]


class LastLayer(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.linear, self.adaLN_modulation = linear(WIDTH, channels), nn.Sequential(nn.SiLU(), linear(WIDTH, 2 * WIDTH))

    def forward(self, x, vec):
        return self.linear(moved(x, *self.adaLN_modulation(vec)[:, None].chunk(2, dim=-1)))


class TimeIn(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_layer, self.out_layer = linear(256, WIDTH), linear(WIDTH, WIDTH)

    def forward(self, level: float, like: torch.Tensor):
        speed = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32, device=like.device) / 128)
        turn = 1000.0 * level * speed
        return self.out_layer(F.silu(self.in_layer(torch.cat([turn.cos(), turn.sin()])[None].to(like.dtype))))


class Klein(nn.Module):
    def __init__(self, channels: int = 128, doubles: int = 5, singles: int = 20):
        super().__init__()
        self.img_in, self.txt_in, self.time_in = linear(channels, WIDTH), linear(READ * len(READ_AT), WIDTH), TimeIn()
        self.double_stream_modulation_img, self.double_stream_modulation_txt = Modulation(2), Modulation(2)
        self.single_stream_modulation = Modulation(1)
        self.double_blocks = nn.ModuleList(DoubleBlock() for _ in range(doubles))
        self.single_blocks = nn.ModuleList(SingleBlock() for _ in range(singles))
        self.final_layer = LastLayer(channels)

    def forward(self, pictures: list[torch.Tensor], text: torch.Tensor, level: float) -> torch.Tensor:
        """Which way the first of ``pictures`` (1 x 128 x rows x columns) goes from noise; the others are what it is drawn
        after. ``level`` is how much of it is noise, from 1 to 0."""
        dtype, device = self.img_in.weight.dtype, text.device
        ids = [torch.cartesian_prod(*(torch.arange(n, device=device) for n in (1, 1, 1, text.shape[1])))]
        for i, picture in enumerate(pictures):
            rows, columns = (torch.arange(n, device=device) for n in picture.shape[2:])
            ids.append(torch.cartesian_prod(torch.tensor([10 * i], device=device), rows, columns, torch.zeros(1, dtype=torch.long, device=device)))
        pe = places(torch.cat(ids))
        img = self.img_in(torch.cat([picture.flatten(2).transpose(1, 2) for picture in pictures], dim=1).to(dtype))
        txt, vec = self.txt_in(text.to(dtype)), self.time_in(level, img)
        img_mod, txt_mod = self.double_stream_modulation_img(vec), self.double_stream_modulation_txt(vec)
        for block in self.double_blocks:
            img, txt = block(img, txt, img_mod, txt_mod, pe)
        x, mod, before = torch.cat([txt, img], dim=1), self.single_stream_modulation(vec), txt.shape[1]
        for block in self.single_blocks:
            x = block(x, mod, pe)
        first = pictures[0]
        x = self.final_layer(x[:, before:before + first.shape[2] * first.shape[3]], vec)
        return x.transpose(1, 2).reshape(first.shape).float()


# --- The one that makes a picture of it ------------------------------------------------------------------------------


class Up(nn.Module):
    def __init__(self, inside: int, outside: int, larger: bool):
        super().__init__()
        self.resnets = nn.ModuleList(Flux2ResnetBlock(inside if i == 0 else outside, outside, i == 0 and inside != outside) for i in range(3))
        self.upsamplers = nn.ModuleList()
        if larger:
            self.upsamplers.append(nn.Module())
            self.upsamplers[0].conv = nn.Conv2d(outside, outside, 3, 1, 1)

    def forward(self, x):
        for block in self.resnets:
            x = block(x)
        for up in self.upsamplers:
            x = up.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))
        return x


def in_strips(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """A 3 x 3 convolution a few rows at a time, with the row next to them on both sides: the same result, but the card
    needs no room to work on the whole picture at once."""
    rows, each = x.shape[2], max(1, STRIP // x.shape[3])
    if rows <= each:
        return F.conv2d(x, conv.weight, conv.bias, padding=1)
    out = x.new_empty(x.shape[0], conv.out_channels, rows, x.shape[3])
    for a in range(0, rows, each):
        b = min(rows, a + each)
        strip = F.pad(x[:, :, max(0, a - 1):b + 1], (0, 0, int(a == 0), int(b == rows)))
        out[:, :, a:b] = F.conv2d(strip, conv.weight, conv.bias, padding=(0, 1))
    return out


def sparing(network: nn.Module) -> nn.Module:
    """The network with every convolution that keeps the size of the picture done in strips."""
    for part in network.modules():
        if isinstance(part, nn.Conv2d) and (part.kernel_size, part.stride, part.padding) == ((3, 3), (1, 1), (1, 1)):
            part.forward = partial(in_strips, part)
    return network


class Decoder(nn.Module):
    """The second half of the VAE; the first is Flux2VAEEncoder. The names are the ones of diffusers."""

    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(128, eps=1e-4, affine=False)
        self.post_quant_conv = nn.Conv2d(32, 32, 1)
        self.decoder = nn.Module()
        self.decoder.conv_in = nn.Conv2d(32, 512, 3, 1, 1)
        self.decoder.mid_block = nn.Module()
        self.decoder.mid_block.resnets = nn.ModuleList(Flux2ResnetBlock(512, 512) for _ in range(2))
        self.decoder.mid_block.attentions = nn.ModuleList([Flux2Attention(512)])
        self.decoder.up_blocks = nn.ModuleList([Up(512, 512, True), Up(512, 512, True), Up(512, 256, True), Up(256, 128, False)])
        self.decoder.conv_norm_out, self.decoder.conv_out = nn.GroupNorm(32, 128, eps=1e-6), nn.Conv2d(128, 3, 3, 1, 1)

    def load_safetensors(self, path: str) -> None:
        from safetensors.torch import load_file

        named = (diffusers_name(name, value) for name, value in load_file(path).items() if not re.match(r"encoder\.|quant_conv\.", name))
        self.load_state_dict(dict(named), strict=True, assign=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """1 x 128 x rows x columns -> 1 x 3 x 16 rows x 16 columns, from -1 to 1."""
        mean, spread = (v.view(1, -1, 1, 1).to(x.dtype) for v in (self.bn.running_mean, torch.sqrt(self.bn.running_var + self.bn.eps)))
        x = F.pixel_shuffle(x * spread + mean, 2)
        net = self.decoder
        x = net.conv_in(self.post_quant_conv(x.to(self.post_quant_conv.weight.dtype)))
        x = net.mid_block.resnets[1](net.mid_block.attentions[0](net.mid_block.resnets[0](x)))
        for block in net.up_blocks:
            x = block(x)
        return net.conv_out(F.silu(net.conv_norm_out(x)))
