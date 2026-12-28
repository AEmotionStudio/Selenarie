"""Run by scripts/setup/body.sh: the weights of GEM-X as safetensors. A .ckpt or .pth is a pickle, which can run code when
it is opened; only the numbers in it are read, once.

    gem_files.py <original> <converted.safetensors>
"""

import sys

import torch
from safetensors.torch import save_file

state = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
extra = {k: type(v).__name__ for k, v in state.items() if k != "state_dict"} if "state_dict" in state else {}
print("left out:", extra)
state = state.get("state_dict", state)
# Numbers shared between two names would be refused; each gets its own copy.
save_file({k: v.contiguous().clone() for k, v in state.items() if isinstance(v, torch.Tensor)}, sys.argv[2])
