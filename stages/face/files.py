"""Run by scripts/setup-face.sh: weights that come as pickle files, which can run code when they are opened, as safetensors.
Only the numbers in them are read, once.

    files.py voice  <LAM-A2E checkpoint> <out.safetensors>
    files.py speech <kokoro .pth> <folder with voices> <out folder>
"""

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def numbers(path):
    return torch.load(path, map_location="cpu", weights_only=True)


kind, source, *rest = sys.argv[1:]
if kind == "voice":
    # The word head and the GRU are in the file, but the model does not use them.
    state = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in numbers(source)["state_dict"].items()}
    save_file({k: v.contiguous().clone() for k, v in state.items() if "lm_head" not in k and ".grus." not in k}, rest[0])
else:
    voices, out = Path(rest[0]), Path(rest[1])
    save_file({f"{part}/{k}": v.contiguous().clone() for part, state in numbers(source).items() for k, v in state.items()}, out / "model.safetensors")
    save_file({p.stem: numbers(p).contiguous().clone() for p in sorted(voices.glob("*.pt"))}, out / "voices.safetensors")
