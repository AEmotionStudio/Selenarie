"""A whole place from one photo, with FlashWorld: what lies beside and behind the photo is made up.

The model draws 24 views along a way of the camera and turns them into splats, in four steps. It is larger than most
graphics cards, so its blocks stay in the computer's memory and visit the card one after the other.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
CODE = STAGE_DIR / "vendor/FlashWorld"
WEIGHTS = STAGE_DIR.parents[1] / "models/place/flashworld"
WORDS = STAGE_DIR / "flashworld_words.npy"  # the model's own word "[Static]", as its text model reads it
VIEWS, HIGH, WIDE = 24, 480, 704  # what the model was trained with
CELL = 16  # pixels of a picture for each cell the model works on
SCHEDULE = (0, 250, 500, 750)
FAINT = 0.02  # below this a splat adds nothing that shows; more than a third are
SEEN, SHAPE = 48, 1024  # channels: of a picture, and of what the splats are made from


def turned(yaw: float, pitch: float) -> np.ndarray:
    """From a camera (x right, y up, looking along -z) to the world, in degrees: yaw to the left, pitch up."""
    a, b = math.radians(yaw), math.radians(pitch)
    around_y = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    around_x = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return around_y @ around_x


def way(move: str, level: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where the camera goes: for each view its turn and place in an upright world. ``level`` is the turn of the photo; the first view is the photo."""
    tilt = math.degrees(math.asin(np.clip(-level[1, 2], -1, 1)))
    out = [(level, np.zeros(3))]
    for i in range(1, VIEWS):
        t = i / (VIEWS - 1)
        if move == "all around":
            a = i / VIEWS
            # The photo may look down at a table; someone who turns around looks ahead.
            rest = max(0.0, 1 - min(a, 1 - a) * 6)
            place = 0.3 * np.array([math.sin(2 * math.pi * a), 0, math.cos(2 * math.pi * a) - 1])
            out.append((turned(-360 * a, tilt * (0.2 + 0.8 * rest)), place))
        else:
            sway = math.sin(2 * math.pi * t)
            out.append((turned(-10 * sway, tilt * (1 - 0.6 * min(1.0, 2 * t))), np.array([0.25 * sway, 0, -t])))
    return out


def quaternion(turn: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return np.roll(Rotation.from_matrix(turn).as_quat(), 1)


def cut(picture, lens: float):
    """The middle of the photo in the model's shape, and its focal length there."""
    from PIL import Image

    share = max(WIDE / picture.width, HIGH / picture.height)
    whole = picture.resize((max(WIDE, round(picture.width * share)), max(HIGH, round(picture.height * share))), Image.Resampling.LANCZOS)
    x, y = (whole.width - WIDE) // 2, (whole.height - HIGH) // 2
    return whole.crop((x, y, x + WIDE, y + HIGH)), lens * share


def parts():
    """The encoder of pictures, the maker of splats and the model between them."""
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(CODE))
    from models import AutoencoderKLWan, WanTransformer3DModel, WANDecoderPixelAligned3DGSReconstructionModel
    from models.autoencoder_kl_wan import WanCausalConv3d

    settings = lambda name: {k: v for k, v in json.loads((WEIGHTS / name).read_text()).items() if not k.startswith("_")}  # noqa: E731
    pictures = AutoencoderKLWan(**settings("vae.json"))
    for m in pictures.modules():  # each view on its own, without the time a video has
        if isinstance(m, WanCausalConv3d):
            skip, m.padding, m._padding = m._padding[4], (0, m._padding[2], m._padding[0]), (0,) * 6
            m.weight = torch.nn.Parameter(m.weight[:, :, skip:].clone())
    maker = WANDecoderPixelAligned3DGSReconstructionModel(pictures, SHAPE, use_render_checkpointing=False, use_network_checkpointing=False)
    maker.load_state_dict(load_file(WEIGHTS / "splats.safetensors"))
    del pictures.post_quant_conv, pictures.decoder
    pictures.load_state_dict(load_file(WEIGHTS / "pictures.safetensors"))
    logging.getLogger("diffusers").setLevel(logging.ERROR)  # it warns that nothing has to stay in 32 bits
    for part in (pictures, maker):  # off to the card, to make room for the large one
        part.eval().requires_grad_(False).to("cuda", torch.bfloat16)
    shape = settings("transformer.json") | {"in_channels": 3 * SEEN + 6 + SHAPE, "out_channels": SEEN + SHAPE}
    with torch.device("meta"):
        model = WanTransformer3DModel(**shape)
    # These stay in their file, which the system keeps in memory as far as there is room.
    model.load_state_dict(load_file(WEIGHTS / "transformer.safetensors"), assign=True)
    for block in model.blocks:
        visiting(block)
    # Its table of positions is no weight, so it is in no file.
    model.rope = WanTransformer3DModel(**shape | {"num_layers": 0, "in_channels": 4, "out_channels": 4, "num_attention_heads": 1}).rope
    model.eval().requires_grad_(False)
    for name, part in model.named_children():
        if name != "blocks":
            part.to("cuda")
    model.scale_shift_table.data = model.scale_shift_table.data.to("cuda")
    return pictures, maker, model


def visiting(block) -> None:
    """Has the block's weights on the card only while it works."""
    home = {name: p.data for name, p in block.named_parameters()}

    def go(there: bool) -> None:
        for name, p in block.named_parameters():
            p.data = home[name].to("cuda") if there else home[name]

    block.register_forward_pre_hook(lambda *_: go(True))
    block.register_forward_hook(lambda *_: go(False))


def make(picture, lens: float, move: str, level: np.ndarray, seed: int, tell) -> tuple[dict[str, np.ndarray], list, dict]:
    """The splats in an upright world whose origin is the photo's camera, the way through it, and facts. Its size is any."""
    import torch

    small, lens = cut(picture, lens)
    pictures, maker, model = parts()
    from utils import create_raymaps

    settings = json.loads((WEIGHTS / "vae.json").read_text())
    mean, spread = (torch.tensor(settings[k], device="cuda").view(1, -1, 1, 1) for k in ("latents_mean", "latents_std"))
    track = way(move, level)
    # The model wants the first camera at the origin, looking ahead, and the furthest one at a distance of 1.
    size = max(float(np.linalg.norm(p)) for _, p in track) + 0.01
    rows = [[*quaternion(level.T @ turn), *(level.T @ place / size), lens / WIDE, lens / HIGH, 0.5, 0.5] for turn, place in track]
    cameras = torch.tensor(rows, dtype=torch.float32, device="cuda")[None]
    chance = torch.Generator("cuda").manual_seed(seed)
    noise = lambda: torch.randn(1, SEEN, VIEWS, HIGH // CELL, WIDE // CELL, device="cuda", generator=chance)  # noqa: E731

    def read(views):
        """Pictures from -1 to 1, one at a time, as the model sees them: channels, views, height, width."""
        rows = [pictures.encode(v[None, :, None].to(torch.bfloat16)).latent_dist.mode()[:, :, 0].float() for v in views]
        return ((torch.cat(rows) - mean) / spread).transpose(0, 1)[None]

    known = torch.zeros(1, SEEN, VIEWS, HIGH // CELL, WIDE // CELL, device="cuda")
    before, shape = torch.zeros_like(known), torch.zeros(1, SHAPE, *known.shape[2:], device="cuda")
    left = [1 - s / 1000 for s in SCHEDULE]
    left = [3 * s / (1 + 2 * s) for s in left]  # how much noise is left at each step
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        photo = torch.from_numpy(np.array(small)).cuda().float().permute(2, 0, 1) / 127.5 - 1
        known[:, :, :1] = read(photo[None])
        rays = create_raymaps(cameras, HIGH // CELL, WIDE // CELL).permute(0, 4, 1, 2, 3)
        words = torch.from_numpy(np.load(WORDS)).cuda().float()
        words = torch.cat([words, words.new_zeros(512 - len(words), words.shape[1])])[None]
        now = noise()
        for i, sigma in enumerate(left):
            tell("make", 0.4 + 0.12 * i, f"Making up the rest of the place: step {i + 1} of {len(left)}")
            out = model(hidden_states=torch.cat([now, rays, known, shape, before], dim=1), timestep=torch.tensor([1000 * sigma], device="cuda"),
                        encoder_hidden_states=words, return_dict=False)[0].float()
            step, shape = out.split([SEEN, SHAPE], dim=1)
            clean = now - sigma * step
            made = torch.cat([maker(shape[:, :, k, None].to(torch.bfloat16), (clean[:, :, k] * spread + mean)[:, :, None].to(torch.bfloat16),
                                    cameras[:, k:k + 1]).flatten(1, -2).float() for k in range(VIEWS)], dim=1)
            if i + 1 < len(left):
                shown, _ = maker.render(made.unbind(0), cameras, HIGH, WIDE, bg_mode="white")
                before = read(shown[0])
                now = (1 - left[i + 1]) * before + left[i + 1] * noise()
    made = made[0]
    means, opacity, scales, quats, colour = made[:, :14].split([3, 1, 3, 4, 3], dim=1)  # later columns: colours that change with the side
    depth = float((-means[:len(means) // VIEWS, 2]).median()) * size
    keep = (opacity[:, 0] > FAINT) & torch.isfinite(made[:, :14]).all(dim=1)
    out = {"means": means * size, "quats": quats, "scales": (scales * size).clamp_min(1e-9).log(), "opacities": opacity[:, 0].clamp(1e-6, 1 - 1e-6).logit()}
    out = {k: v[keep].cpu().numpy() for k, v in out.items()} | {"sh0": colour[keep][:, None].cpu().numpy()}
    fov = math.degrees(2 * math.atan(HIGH / 2 / lens * (WIDE / HIGH) / (16 / 9)))  # what is seen of it when a film is wider
    return out, track, {"depth": depth, "fov": fov, "gpu_mib": torch.cuda.max_memory_reserved() // 2**20}


def path(track: list, matrix_size: float, height: float, fov: float) -> list[dict]:
    """The way as camera positions in metres, ending where it began when it goes round."""
    keys = [*track, track[0]] if np.linalg.norm(track[-1][1]) < 0.5 else track
    out = []
    for turn, place in keys:
        at = place * matrix_size + [0, height, 0]
        out.append({"position": [round(float(v), 4) for v in at], "target": [round(float(v), 4) for v in at - 2 * turn[:, 2]], "fov": round(fov, 2)})
    return out
