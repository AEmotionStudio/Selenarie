"""Cutting a subject out of a picture, with BEN3 or BiRefNet. For stages that run in the shared environment (stages/core).

BiRefNet's network is in stages/native/birefnet.py. BEN3 is loaded with its authors' code, which scripts/setup-ben3.sh fetches.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEN3 = ROOT / "stages" / "cutout" / "vendor"
# A picture counts as already cut out when at least this share of it is see-through.
# A few soft pixels are not enough: Qwen-Image writes a noisy, nearly solid alpha channel.
OWN_TRANSPARENCY_SHARE = 0.01
# Alpha this low cannot be seen, but it would still count when the object is framed. BEN3 leaves single pixels of
# 1 or 2 (of 255) far from the object, which would make it come out too small.
FAINT = 8
CUT_SHARE = 0.05  # of an edge's length; an ear tip or a blade just touching it does no harm

os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "models" / "hf" / "hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # nothing is downloaded during a job

from modelfiles import find_model_path  # noqa: E402


def own_transparency(picture) -> bool:
    """True when an RGBA picture has a transparent background of its own."""
    import numpy as np

    return float((np.asarray(picture)[:, :, 3] < 128).mean()) >= OWN_TRANSPARENCY_SHARE


def cut_off(alpha) -> list[str]:
    """The edges of the picture that the object runs into over at least CUT_SHARE of their length."""
    edges = {"top": alpha[:2], "bottom": alpha[-2:], "left": alpha[:, :2], "right": alpha[:, -2:]}
    return [name for name, edge in edges.items() if float((edge > 0.5).mean()) > CUT_SHARE]


class Cutter:
    """A loaded background remover: takes an RGB picture, gives it back with a transparent background."""

    NEEDS = {"ben3": 2500, "birefnet": 4500}  # MiB on the graphics card

    def __init__(self, model: str, who: str) -> None:
        self.cut = _ben3() if model == "ben3" else _birefnet(who)

    def __call__(self, picture):
        return self.cut(picture)


def _ben3(device: str = "cuda"):
    from transformers import DINOv3ViTModel

    # BEN3's code uses the name that transformers 4 gave this part; version 5 calls it rotary_emb.
    if not hasattr(DINOv3ViTModel, "rope_embeddings"):

        def rope_embeddings(self):
            try:
                return self._modules["rope_embeddings"]
            except KeyError:
                return self.rotary_emb

        DINOv3ViTModel.rope_embeddings = property(rope_embeddings)
    sys.path.insert(0, str(BEN3 / "ben3" / "src"))
    from ben3 import BEN3 as Model

    model = Model(str(BEN3 / "ben3_model" / "ben3.safetensors"), device=device)
    return lambda picture: model.inference(picture)[0]


def _birefnet(who: str):
    path = find_model_path("background_removal", "birefnet.safetensors")
    if path is None:
        raise SystemExit(f"{who}: BiRefNet was not found; run `scripts/studio.sh models` to download it")
    model = birefnet(path, who)

    def cut(picture):
        import numpy as np
        from PIL import Image

        out = picture.convert("RGBA")
        out.putalpha(Image.fromarray((mask_of(model, np.asarray(picture)) * 255).round().astype(np.uint8)))
        return out

    return cut


def birefnet(path: Path, who: str, device: str = "cuda"):
    import torch
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    from native.birefnet import BiRefNet

    with torch.device("meta"):
        model = BiRefNet(operations=torch.nn)
    try:
        model.load_state_dict(load_file(path), assign=True)
    except (RuntimeError, SafetensorError) as error:
        raise SystemExit(f"{who}: {path} is not the BiRefNet that Selenarie knows: {str(error)[:200]}") from None
    return model.to(device=device, dtype=torch.float32).eval()


def mask_of(model, pixels):
    """How solid each pixel of an RGB picture (height, width, 3; 0 to 255) is, from 0 to 1. The network looks at 1024 x 1024."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    with torch.inference_mode():
        picture = torch.from_numpy(pixels[:, :, :3].astype(np.float32) / 255.0).to(device).movedim(-1, 0)[None]
        height, width = picture.shape[2:]
        if (height, width) != (1024, 1024):
            picture = F.interpolate(picture, size=(1024, 1024), mode="bicubic", antialias=True)
        picture = (picture * 255).clip(0, 255).round() / 255
        mean, spread = (torch.tensor(v, device=device).view(3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        mask = F.interpolate(model(pixel_values=(picture - mean) / spread).float(), size=(height, width), mode="bicubic")
    return mask.sigmoid()[0, 0].cpu().numpy()
