"""Turns 4DAnyone's downloads into the files the place stage reads. Used once, by scripts/setup-filmed.sh.

    filmed_files.py network <4DAnyone> <its four-step part> <out>    the two worked into one, so that a view takes 4 rounds and not 24
    filmed_files.py film <Wan2.2_VAE.pth> <out>                      the half that reads films, as safetensors
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor/4DAnyone"))


def network(base: str, change: str, out: str) -> None:
    """Written number by number, so that little memory is needed."""
    from fdanyone.model import turbo_lora as turbo

    whole, small = safe_open(base, "pt"), safe_open(change, "pt")
    names = list(whole.keys())
    changes: dict[str, list[str]] = {}
    for key in small.keys():
        if key.endswith(turbo._UP):
            continue
        if key.endswith(turbo._DOWN):
            target = turbo._stem(key, turbo._DOWN) + ".weight"
        elif key.endswith(turbo._BIAS_DIFF):
            target = turbo._stem(key, turbo._BIAS_DIFF) + ".bias"
        else:
            target = turbo._direct_target(dict.fromkeys(names), turbo._stem(key, turbo._TENSOR_DIFF))
        changes.setdefault(target, []).append(key)
    if not changes or set(changes) - set(names):
        raise SystemExit("The four-step part does not fit 4DAnyone.")
    head, end = {}, 0
    for name in names:
        shape = whole.get_slice(name).get_shape()
        begin, end = end, end + 2 * torch.Size(shape).numel()
        head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [begin, end]}
    text = json.dumps({**head, "__metadata__": {"format": "pt", "turbo": "fused"}}).encode()
    text += b" " * (-len(text) % 8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(out, "wb") as file:
        file.write(struct.pack("<Q", len(text)) + text)
        for name in names:
            value = whole.get_tensor(name).to(torch.bfloat16)
            for key in changes.get(name, []):
                exact, more = value.to(device).float(), small.get_tensor(key).to(device).float()
                if key.endswith(turbo._DOWN):
                    exact.addmm_(small.get_tensor(key[: -len(turbo._DOWN)] + turbo._UP).to(device).float(), more)
                else:
                    exact.add_(more)
                value = exact.to(torch.bfloat16).cpu()
            file.write(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        file.flush()
        os.fsync(file.fileno())


def film(given: str, out: str) -> None:
    state = torch.load(given, map_location="cpu", weights_only=True, mmap=True)
    save_file({f"model.{k}": v.to(torch.bfloat16).contiguous().clone() for k, v in state.items() if k.startswith(("encoder.", "conv1."))}, out)


if __name__ == "__main__":
    {"network": network, "film": film}[sys.argv[1]](*sys.argv[2:])
