"""Idol and TripoSplat, run by Selenarie itself: one picture on black -> a splat and where the picture was taken from.

Both are the same networks with other numbers in them (stages/native/triposplat.py). The way from noise to splat is the
one of ComfyUI (GPL-3.0): the same noise for a seed, the same steps and the same rounding rules.
The parts are loaded one after the other, so the card never holds more than one of them.
"""

from __future__ import annotations

import contextlib
import gc
from pathlib import Path
from typing import Callable

import numpy as np

from splatlib import Splat

SHIFT = 3.0  # more steps where the shape is decided
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # of the pictures DINOv3 learnt from
FLOW = dict(q_token_length=8192, in_channels=16, cam_channels=5, out_channels=16, model_channels=1024, cond_channels=1280, cond2_channels=128,
            num_refiner_blocks=2, num_blocks=24, num_heads=16, mlp_ratio=4, qk_rms_norm=True, share_mod=True, use_shift_table=True)
OCTREE = dict(model_channels=1024, cond_channels=16, num_blocks=4, num_heads=16, mlp_ratio=4, share_mod=True)
SHAPE = dict(lr=dict(_xyz=1.0, _features_dc=1.0, _opacity=1.0, _scaling=1.0, _rotation=0.1), perturb_offset=True, perturbe_size=1.5, offset_scale=0.05,
             num_gaussians=32, filter_kernel_size_3d=0.0009, scaling_bias=0.004, opacity_bias=0.1, scaling_activation="softplus")
SPLATS = dict(in_channels=3, model_channels=1024, cond_channels=16, attn_mode="full", num_blocks=16, num_heads=16, mlp_ratio=4,
              use_learned_offset_scale=True, use_per_offset=True, representation_config=SHAPE)
COLUMNS = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
Report = Callable[[str, float], None]


@contextlib.contextmanager
def _quick():
    """Builds networks without filling them with random numbers first; the file brings its own."""
    from torch import nn

    kinds = (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.GroupNorm)
    before = [kind.reset_parameters for kind in kinds]
    try:
        for kind in kinds:
            kind.reset_parameters = lambda self: None
        yield
    finally:
        for kind, was in zip(kinds, before):
            kind.reset_parameters = was


def _load(build, path: Path, device: str, dtype):
    from safetensors import SafetensorError

    with _quick():
        network = build()
    try:
        network.load_safetensors(str(path))
    except (KeyError, RuntimeError, AssertionError, SafetensorError) as error:
        raise SystemExit(f"splat: {path} is not the file this model needs: {str(error)[:200]}") from None
    return network.to(device=device, dtype=dtype).eval()


def _free() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sigmas(steps: int) -> list[float]:
    """How much noise is left before each step, and 0 at the end. Taken from a table of a thousand, as ComfyUI does."""
    import torch

    t = torch.arange(1, 1001) / 1000 * 1000 / 1000
    table = SHIFT * t / (1 + (SHIFT - 1) * t)
    return [float(table[-(1 + int(i * len(table) / steps))]) for i in range(steps)] + [0.0]


def look(picture, vision: Path, vae: Path, device: str = "cuda") -> dict:
    """What the two picture readers see in a square RGB picture."""
    import torch
    import torch.nn.functional as F

    from native.triposplat import DinoV3ViT, Flux2VAEEncoder

    pixels = torch.from_numpy(np.asarray(picture.convert("RGB")).astype(np.float32) / 255.0).movedim(-1, 0)[None].to(device)
    mean, spread = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, SPREAD))
    reader = _load(DinoV3ViT, vision, device, torch.float32)
    seen = reader((pixels - mean) / spread)
    seen = F.layer_norm(seen, seen.shape[-1:])
    del reader
    _free()
    encoder = _load(Flux2VAEEncoder, vae, device, torch.float16)
    encoder.bn.float()
    colours = encoder.encode((pixels * 2 - 1).half()).float()
    del encoder
    _free()
    colours = F.pad(colours, (0, 0, seen.shape[1] - colours.shape[1], 0))  # the first five tokens are not of a place in the picture
    return {"feature1": seen, "feature2": colours}


def shape(network, seen: dict, seed: int, steps: int, strength: float, report: Report) -> dict:
    """From noise to the shape and its camera. ``strength`` 1 follows the picture as it is, more exaggerates it."""
    import torch

    nothing = {key: torch.zeros_like(value) for key, value in seen.items()}
    # Drawn on the processor, so that a seed means the same on every card.
    dice = torch.Generator().manual_seed(seed)
    now = {"latent": torch.randn(1, network.q_token_length, network.in_channels, generator=dice).to(network.device),
           "camera": torch.randn(1, 1, network.cam_channels, generator=dice).to(network.device)}
    levels = sigmas(steps)
    for i, (level, following) in enumerate(zip(levels, levels[1:])):
        report(f"step {i + 1}/{steps}", i / steps)
        t = torch.tensor([level * 1000.0], device=network.device)
        way = {key: value.float() for key, value in network(now, t, seen).items()}
        if strength != 1.0:
            without = network(now, t, nothing)
            way = {key: without[key].float() + (way[key] - without[key].float()) * strength for key in way}
        now = {key: now[key] + way[key] * (following - level) for key in now}
    return now


def splats_of(decoder, latent, count: int, seed: int) -> Splat:
    """The finished splats, with the axes and the limits of a standard PLY."""
    import torch
    import torch.nn.functional as F

    points, features = decoder.decode(latent, count, generator=torch.Generator().manual_seed(seed))
    offset = decoder.gs._get_offset(features)

    def part(name: str):
        first, last = decoder.gs.layout[name]["range"]
        return (features[0, :, first:last].reshape(-1, (last - first) // SHAPE["num_gaussians"]) * SHAPE["lr"][name]).float()

    x, y, z = ((offset[0] + points[0][:, None, :]).flatten(0, 1).float() - 0.5).unbind(1)
    bias = torch.tensor(SHAPE["scaling_bias"], device=x.device)
    size = torch.sqrt(F.softplus(part("_scaling") + bias + torch.log(-torch.expm1(-bias))) ** 2 + SHAPE["filter_kernel_size_3d"] ** 2)
    opacity = torch.sigmoid(part("_opacity") + np.log(SHAPE["opacity_bias"] / (1 - SHAPE["opacity_bias"])))
    # The model has z up, the file y: a quarter turn around x.
    a, b, c, d = (part("_rotation") + torch.tensor([1.0, 0.0, 0.0, 0.0], device=x.device)).unbind(1)
    turned = F.normalize(torch.stack([a - b, a + b, c - d, c + d], dim=1), dim=1)
    turned = torch.where(turned[:, :1] < 0, -turned, turned)
    rows = torch.cat([torch.stack([x, -z, y], dim=1), torch.zeros_like(size), part("_features_dc"), torch.logit(opacity.clamp(1e-6, 1 - 1e-6)),
                      torch.log(size.clamp_min(1e-8)), turned], dim=1)
    return Splat(list(COLUMNS), rows.cpu().numpy())


def make(picture, files: dict[str, Path], *, seed: int, steps: int, strength: float, splats: int, report: Callable[[str, str, float], None],
         device: str = "cuda") -> tuple[Splat, list[float]]:
    """``files`` are the model's four: unet, decoder, vae and vision. ``report`` gets the part of the work (look, sample,
    decode), a word on it and how much of that part is done. Returns the splat and the camera as the model gives it."""
    import torch

    from native.triposplat import LatentSeqMMFlowModel, OctreeGaussianDecoder

    each = SHAPE["num_gaussians"]
    splats = max(1, round(splats / each)) * each

    try:
        with torch.inference_mode():
            report("look", "", 0.0)
            seen = look(picture, files["vision"], files["vae"], device)
            report("sample", "", 0.0)
            network = _load(lambda: LatentSeqMMFlowModel(**FLOW), files["unet"], device, torch.float16)
            made = shape(network, seen, seed, steps, strength, lambda word, share: report("sample", word, share))
            del network, seen
            _free()
            report("decode", "", 0.0)
            decoder = _load(lambda: OctreeGaussianDecoder(OCTREE, SPLATS), files["decoder"], device, torch.float16)
            splat = splats_of(decoder, made["latent"], splats, seed)
            del decoder
            return splat, made["camera"][0, 0].tolist()
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("splat: the graphics card ran out of memory. Was another program using it?") from None
    finally:
        _free()
