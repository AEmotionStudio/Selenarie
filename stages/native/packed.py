"""Matrices stored in 8 or 4 bits a number, unpacked only for the moment they are used.

A network keeps the small numbers of its file in the memory of the card, about a quarter or an eighth of what they
would take as 32 bits, and works with them in full. No card needs to know these formats for that.
The formats are NVIDIA's, in the way ComfyUI writes them to its files:
- float8_e4m3fn: 8 bits a number, and one scale for the matrix;
- nvfp4: 4 bits a number, two in a byte with the first in the high half, a scale of 8 bits for every 16 numbers of a
  row, and one for the matrix. The scales of the sixteens lie in the order that cuBLAS wants: in tiles of 128 rows by 4,
  and in a tile 32 rows by 4 groups of rows.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

FP8, NVFP4 = "float8_e4m3fn", "nvfp4"
FOUR_BITS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


class Packed(nn.Module):
    """Takes the place of nn.Linear without a bias."""

    def __init__(self, kind: str, weight: torch.Tensor, scale: torch.Tensor, sixteens: torch.Tensor | None = None):
        super().__init__()
        self.kind = kind
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale.float())
        self.register_buffer("sixteens", sixteens)

    def unpacked(self, dtype: torch.dtype) -> torch.Tensor:
        """The matrix before its one scale. Exact, also in bfloat16: there are at most six bits to a number."""
        if self.kind == FP8:
            return self.weight.to(dtype)
        rows, half = self.weight.shape
        across = half // 8
        table = torch.tensor(FOUR_BITS + [-v for v in FOUR_BITS], dtype=dtype, device=self.weight.device)
        numbers = torch.stack([table[(self.weight >> 4).int()], table[(self.weight & 15).int()]], dim=-1)
        scales = self.sixteens.reshape(rows // 128, across // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(rows, across, 1)
        return (numbers.reshape(rows, across, 16) * scales.to(dtype)).reshape(rows, half * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.unpacked(x.dtype)) * self.scale.to(x.dtype)


def _formats(file) -> dict[str, str]:
    """The packed layers of a file. It says so in its header or beside each layer."""
    listed = json.loads((file.metadata() or {}).get("_quantization_metadata", "{}")).get("layers", {})
    beside = {name.removesuffix(".comfy_quant"): json.loads(bytes(file.get_tensor(name).tolist()))
              for name in file.keys() if name.endswith(".comfy_quant")}
    return {name: about["format"] for name, about in {**listed, **beside}.items()}


def load(stage_name: str, build, path: Path, device: str, dtype: torch.dtype) -> nn.Module:
    """The network that ``build`` makes, with the numbers of a file under the same names. What is packed stays packed, the
    rest becomes ``dtype``. Numbers the network has no place for are left out; one that is missing is an error."""
    from safetensors import SafetensorError, safe_open

    with torch.device("meta"):
        network = build()
    try:
        with safe_open(str(path), framework="pt", device=device) as file:
            formats = _formats(file)
            for name, layer in list(network.named_modules()):
                kind = formats.get(name)
                if kind is None or not isinstance(layer, nn.Linear):
                    continue
                if kind not in (FP8, NVFP4):
                    raise KeyError(f"{name} is packed as {kind}")
                weight = file.get_tensor(f"{name}.weight")
                four = kind == NVFP4
                if (weight.shape[0], weight.shape[1] * (1 + four)) != (layer.out_features, layer.in_features):
                    raise KeyError(f"{name} has the shape {tuple(weight.shape)}")
                scale = file.get_tensor(f"{name}.weight_scale_2" if four else f"{name}.weight_scale")
                packed = Packed(kind, weight, scale, file.get_tensor(f"{name}.weight_scale") if four else None)
                network.set_submodule(name, packed)
            plain = [name for name, value in network.state_dict().items() if value.is_meta]
            network.load_state_dict({name: file.get_tensor(name).to(dtype) for name in plain}, strict=False, assign=True)
    except (KeyError, RuntimeError, ValueError, OSError, SafetensorError) as error:
        if isinstance(error, torch.cuda.OutOfMemoryError):
            raise
        raise SystemExit(f"{stage_name}: {path} is not the file this model needs: {str(error)[:200]}") from None
    return network.eval().requires_grad_(False)


def free() -> None:
    """Gives the memory of what was deleted back to the card."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
