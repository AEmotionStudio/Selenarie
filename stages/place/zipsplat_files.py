"""Run by scripts/setup/zipsplat.sh: python zipsplat_files.py zipsplat.tar zipsplat.safetensors

Takes the numbers out of the pickle file ZipSplat comes in. The network that looks at the photos goes from 32 to 16 bits,
in which it is used anyway; the part for cameras that are known already is left out."""

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

source, out = Path(sys.argv[1]), Path(sys.argv[2])
sheet = torch.load(source, map_location="cpu", weights_only=True, mmap=True)  # only numbers, no code
if sheet["conf"]["data"]["preprocessing"]["resize"] != 504:
    raise SystemExit("This is not the ZipSplat for pictures of any shape.")
state = {}
for name, value in sheet["model"].items():
    if name.startswith("backbone.cam_enc."):
        continue
    small = name.startswith("backbone.backbone.") and value.ndim >= 2 and name.endswith(".weight")
    state[name] = value.to(torch.bfloat16 if small else value.dtype).contiguous().clone()
state["gaussian_head.gaussians"] = torch.tensor(sheet["conf"]["model"]["gaussians_per_token"])
part = out.with_suffix(".part")
save_file(state, part)
part.rename(out)
