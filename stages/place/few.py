"""A place from two to 48 photos at once, with ZipSplat, which works out the cameras by itself. Good where COLMAP finds no hold:
few photos, bare walls. What no photo shows stays blurred."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
CODE = STAGE_DIR / "vendor/ZipSplat"
WEIGHTS = STAGE_DIR.parents[1] / "models/place/zipsplat.safetensors"
MOST = 48  # photos; these need 8.3 GB on the graphics card
BASE, EACH = 4600, 95  # MiB for the network, and for every photo
SOLID = 0.3  # splats less solid than this say nothing about where the floor is
TILT = 0.4886025119029199  # of the colours that change with the angle


def needs(photos: int) -> int:
    return BASE + EACH * photos


def chosen(files: list[Path], most: int = MOST) -> list[Path]:
    """All photos, or as many as fit, evenly spread."""
    return [files[i] for i in np.unique(np.linspace(0, len(files) - 1, min(most, len(files))).round().astype(int))]


def load():
    """The model, on the processor. The network that looks at the photos works in 16 bits, the rest in 32."""
    import torch
    from safetensors.torch import load_file

    for name in ("matplotlib", "matplotlib.pyplot", "imageio", "imageio.v2"):  # for pictures and films of its own
        sys.modules.setdefault(name, ModuleType(name))
    sys.modules["imageio"].v2, sys.modules["matplotlib"].pyplot = sys.modules["imageio.v2"], sys.modules["matplotlib.pyplot"]
    sys.path.insert(0, str(CODE))
    from zipsplat import predictor

    state = load_file(WEIGHTS)
    each = state["gaussian_head.gaussians"].item()
    with torch.device("meta"):
        inner = predictor.Model(gaussians_per_token=int(each))
    del state["gaussian_head.gaussians"]
    inner.backbone.cam_enc = None  # for cameras that are known already
    fixed = {name for name, _ in inner.named_buffers()} - set(inner.state_dict())
    inner.load_state_dict(state, assign=True)
    for name, shape in (("_img_mean", (0.485, 0.456, 0.406)), ("_img_std", (0.229, 0.224, 0.225))):
        setattr(inner, name, torch.tensor(shape).view(1, 1, 3, 1, 1))
        fixed.discard(name)
    if fixed:
        raise SystemExit(f"place: ZipSplat has parts that were not loaded: {sorted(fixed)[:5]}")
    model = predictor.ZipSplat.__new__(predictor.ZipSplat)
    torch.nn.Module.__init__(model)
    model.model, model.input_sizes, model.amp = inner, predictor.TRAIN_SIZES[504], torch.bfloat16
    return model.eval()


def make(pictures: list, tell) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict]:
    """The splats in the axes of the first camera, the way from there to each camera, their lenses, and facts."""
    import torch

    tell("look", 0.05, "Loading the model for few photos")
    model = load().cuda()
    seen = [torch.from_numpy(np.array(p)).permute(2, 0, 1).float() / 255 for p in pictures]
    tell("look", 0.3, f"Looking at {len(seen)} photos together")
    with torch.no_grad():
        found = model(seen, ba=False)
    most = torch.cuda.max_memory_reserved()
    model.model.backbone.cpu()  # done with the largest part; what follows needs the room
    torch.cuda.empty_cache()
    tell("fit", 0.5, "Making the splats fit the photos")
    found = model.refine(found)
    splats, number = found["gaussians"], lambda v: v.detach().float().cpu().numpy()
    solid = splats.opacities.clamp(1e-6, 1 - 1e-6)
    made = {"means": number(splats.means), "scales": number(splats.scales.clamp_min(1e-9).log()), "quats": number(splats.quats),
            "opacities": number(torch.logit(solid)), "sh0": number(splats.sh0), "shN": number(splats.shN)}
    views, lenses = number(found["poses"].Rt_inv).astype(np.float64), number(found["cameras"].K).astype(np.float64)
    return made, views, lenses, {"gpu_mib": max(most, torch.cuda.max_memory_reserved()) // 2**20}


def turned(tilts: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """The part of the colours that changes with the angle (splats by 3 by colour), for splats turned by ``turn``."""
    along = TILT * np.stack([-tilts[:, 2], -tilts[:, 0], tilts[:, 1]], axis=1)  # towards x, y and z
    along = np.einsum("ij,njc->nic", turn, along)
    return np.stack([-along[:, 1], along[:, 2], -along[:, 0]], axis=1) / TILT
