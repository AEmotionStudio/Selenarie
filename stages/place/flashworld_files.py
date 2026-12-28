"""Run by scripts/setup/flashworld.sh: turns the files FlashWorld comes in into the smaller ones the place stage reads.

    flashworld_files.py model.ckpt <folder>        the model, from 32 to 16 bits
    flashworld_files.py vae.safetensors <folder>   of Wan's picture model only the half that reads pictures
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

source, folder = Path(sys.argv[1]), Path(sys.argv[2])


def write(name: str, state: dict) -> None:
    save_file({k: v.to(torch.bfloat16).contiguous().clone() for k, v in state.items()}, folder / f"{name}.part")
    (folder / f"{name}.part").rename(folder / f"{name}.safetensors")


if source.suffix == ".ckpt":
    # A pickle file: only numbers are taken from it, no code.
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    write("splats", state["recon_decoder"])
    write("transformer", state["transformer"])
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor/FlashWorld"))
    from models import AutoencoderKLWan
    from models.autoencoder_kl_wan import WanCausalConv3d

    model = AutoencoderKLWan(**{k: v for k, v in json.loads((folder / "vae.json").read_text()).items() if not k.startswith("_")})
    model.load_state_dict(load_file(source))
    for m in model.modules():  # it reads single pictures here, so the part for earlier frames is not used
        if isinstance(m, WanCausalConv3d):
            m.weight = torch.nn.Parameter(m.weight[:, :, m._padding[4]:].clone())
    write("pictures", {k: v for k, v in model.state_dict().items() if k.startswith(("encoder.", "quant_conv."))})
