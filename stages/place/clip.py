"""A scene that moves, from a short video, with NeoVerse: what stands still once, and what moves anew for every frame.

NeoVerse's reconstructor gives every pixel of every frame a splat with a depth, finds the cameras and says how fast each
pixel moves. Shown frame by frame that flickers, and leaves a hole behind everything. So what stands still is gathered
from the whole clip into one background, in which one frame fills what another could not see, and only what moves is kept
per frame. A short fit to the frames then removes the seams. NeoVerse's own programs draw a new video from this with a
model that needs far more memory; that part is not used.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
from splatlib import film_shape

STAGE_DIR = Path(__file__).resolve().parent
CODE = STAGE_DIR / "vendor/NeoVerse"
WEIGHTS = STAGE_DIR.parents[1] / "models/place/neoverse.safetensors"
CELL = 14  # pixels of a frame for each cell the model looks at
SIDES = {"draft": 448, "standard": 560, "fine": 784}  # pixels along the longest side
CELLS = 100_000  # as many as fit on a card with 12 GB, over all frames: 8.5 GB
FEWEST = 8  # frames
FAINT = 0.005
HELD, FAR = 1.5, 4.0  # metres: how high a camera is held, and how far away things are when there is no floor to tell
SWAY = 0.12  # how far the film's camera moves aside, as a share of the distance to the nearest things
SH0 = 0.28209479177387814
FAST, SLOW = 0.06, 0.015  # speed as a share of the distance, per second: moves for certain, and moves if it hangs together with that


def size_for(wide: int, high: int, side: int) -> tuple[int, int]:
    """The size a frame is looked at in: whole cells, about its own shape."""
    share = side / max(wide, high)
    return tuple(max(CELL * 8, round(v * share / CELL) * CELL) for v in (wide, high))


def longest(wide: int, high: int) -> int:
    """How many frames of this size fit on the card."""
    return CELLS // ((wide // CELL) * (high // CELL) + 5)


def side_for(wide: int, high: int, side: int, frames: int) -> int:
    """The largest size up to ``side`` at which so many frames fit, but no smaller than a draft."""
    while side > SIDES["draft"] and longest(*size_for(wide, high, side)) < frames:
        side -= CELL
    return side


def read(files: list[Path], side: int):
    """The frames as (n, high, wide, 3) from 0 to 255, no more than fit."""
    from PIL import Image, ImageOps

    with Image.open(files[0]) as first:
        size = size_for(*first.size, side)
    out = []
    for file in files[:longest(*size)]:
        with Image.open(file) as opened:
            out.append(np.asarray(ImageOps.fit(opened.convert("RGB"), size, Image.Resampling.LANCZOS)))
    return np.stack(out)


# ---- the model ----


def parts() -> tuple[dict, object]:
    """The parts of the reconstructor, in the computer's memory, and the reader of its cameras."""
    import torch
    from importlib import import_module
    from safetensors.torch import load_file

    # Its packages load the whole video model when they are imported; empty ones stand in for them.
    for name in ("diffsynth", "diffsynth.auxiliary_models"):
        empty = types.ModuleType(name)
        empty.__path__ = [str(CODE / name.replace(".", "/"))]
        sys.modules[name] = empty
    sys.path.insert(0, str(CODE))
    inner = "diffsynth.auxiliary_models.worldmirror.models."
    heads, dense = import_module(inner + "heads.camera_head"), import_module(inner + "heads.dense_head")
    backbone, cameras = import_module(inner + "models.visual_transformer"), import_module(inner + "utils.camera_utils")
    fillers = ("trunc_normal_", "xavier_uniform_", "kaiming_uniform_", "normal_", "uniform_")
    usual = {name: getattr(torch.nn.init, name) for name in fillers}
    for name in fillers:  # every number comes from the file, and filling them by chance takes long
        setattr(torch.nn.init, name, lambda tensor, *_, **__: tensor)
    torch.set_default_dtype(torch.bfloat16)
    try:
        speed = {"dim_in": 1024, "output_dim": 4, "patch_size": CELL, "activation": "inv_log+expp1"}
        out = {
            "visual_geometry_transformer": backbone.VisualGeometryTransformer(
                patch_embed="dinov2_vitl14_reg", enable_motion=True, enable_cond=True, condition_strategy=["token", "pow3r", "token"]),
            "cam_head": heads.CameraHead(dim_in=2048),
            "gs_head": dense.DPTHead(dim_in=2048, output_dim=2, patch_size=CELL, features=256, is_gsdpt=True, activation="exp+expp1"),
            "splats": torch.nn.Sequential(torch.nn.Conv2d(128, 256, 3, padding=1, bias=False), torch.nn.ReLU(True), torch.nn.Conv2d(256, 12, 1)),
            "velocity_fwd_head": dense.DPTHead(**speed),
            "velocity_bwd_head": dense.DPTHead(**speed),
        }
    finally:
        torch.set_default_dtype(torch.float32)
        for name, fill in usual.items():
            setattr(torch.nn.init, name, fill)
    state = load_file(WEIGHTS)
    for name, part in out.items():
        part.load_state_dict({k[len(name) + 1:]: v for k, v in state.items() if k.startswith(name + ".")}, assign=True)
        part.eval().requires_grad_(False)
    return out, cameras.vector_to_camera_matrices


def look(frames, tell) -> dict:
    """What the model sees: cameras, depth, the raw numbers of the splats, and speed. Large results wait in the
    computer's memory, and each part is on the card only while it works."""
    import torch

    model, matrices = parts()
    n, _, high, wide = frames.shape
    body, seen = model["visual_geometry_transformer"], frames[None]
    movers = {name: body._modules.pop(name) for name in ("motion_self_blocks", "motion_fwd_blocks", "motion_bwd_blocks")}
    body.cuda()
    body._modules.update(movers)
    special = sys.modules[type(body).__module__].expand_and_flatten_special_tokens
    kept, first = [], body.patch_start_idx
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        plain = ((seen - body._resnet_mean) / body._resnet_std)[0]
        cells = torch.cat([body.patch_embed(plain[a:a + 8])["x_norm_patchtokens"] for a in range(0, n, 8)])
        nothing = cells.new_zeros(n, 2, cells.shape[-1])  # where known cameras would go
        cells = torch.cat([special(body.cam_token, 1, n), special(body.reg_token, 1, n), nothing, cells], 1)
        each = cells.shape[1]
        spots = body.pos_getter(n, high // CELL, wide // CELL, device="cuda") + 1
        spots = torch.cat([spots.new_zeros(n, first, 2), spots], 1)
        for i in range(body.depth):
            tell(i / body.depth * 0.7)
            cells = body.frame_blocks[i](cells, pos=spots)
            alone = cells.cpu() if i in body.intermediate_idxs else None
            cells = body.global_blocks[i](cells.reshape(1, n * each, -1), pos=spots.reshape(1, n * each, 2)).reshape(n, each, -1)
            if alone is not None:
                kept.append(torch.cat([alone, cells.cpu()], -1))
        del cells
        for name in ("frame_blocks", "global_blocks", "patch_embed"):
            getattr(body, name).cpu()
        torch.cuda.empty_cache()
        cameras = model["cam_head"].cuda()([kept[-1][None, :, :1].cuda()])[-1].float()
        model["cam_head"].cpu()
        for part in (*movers.values(), *(model[k] for k in ("gs_head", "splats", "velocity_fwd_head", "velocity_bwd_head"))):
            part.cuda()
        raw, depth, speed = [], [], torch.zeros(n, high, wide, device="cuda")
        for t in range(n):
            tell(0.7 + 0.2 * t / n)
            shape, far, _ = model["gs_head"]._forward_impl([k[None, t:t + 1].cuda() for k in kept], seen[:, t:t + 1], first)
            raw.append(model["splats"](shape[0])[0].float())
            depth.append(far[0, 0, ..., 0].float())
        for a in range(0, n - 1, 4):  # pairs of neighbours
            tell(0.9 + 0.1 * a / n)
            b, ahead, back = min(a + 5, n), [], []
            for i, layer in enumerate(kept):
                both = body.motion_embeds[i](layer[a:b].cuda())[None]
                one, two = body._process_motion_branch(both[:, :-1] + body.motion_tokens[:, :1], both[:, 1:] + body.motion_tokens[:, 1:],
                                                       spots[None, a:b - 1], spots[None, a + 1:b], i)
                ahead.append(one)
                back.append(two)
            fast = lambda name, layers, some: model[name]._forward_impl(layers, some, first)[0][0].float().norm(dim=-1)  # noqa: E731
            speed[a:b - 1] = torch.maximum(speed[a:b - 1], fast("velocity_fwd_head", ahead, seen[:, a:b - 1]))
            speed[a + 1:b] = fast("velocity_bwd_head", back, seen[:, a + 1:b])
    views, lenses = matrices(cameras, image_hw=(high, wide))
    whole = torch.eye(4, device="cuda").repeat(n, 1, 1)
    whole[:, :3] = views[0]
    return {"views": whole, "lenses": lenses[0], "depth": torch.stack(depth), "raw": torch.stack(raw), "speed": speed}


# ---- splats: means, quats, scales, opacities, colours, and foot, the width of the pixel each was made from ----


def splats_of(found: dict, frames) -> list[dict]:
    """The splats of every frame, one for each pixel, in the axes the cameras are given in."""
    import torch

    n, _, high, wide = frames.shape
    y, x = torch.meshgrid(torch.arange(high, device=frames.device), torch.arange(wide, device=frames.device), indexing="ij")
    out = []
    for t in range(n):
        lens, depth, back = found["lenses"][t], found["depth"][t], torch.linalg.inv(found["views"][t])
        ray = torch.stack([(x - lens[0, 2]) / lens[0, 0], (y - lens[1, 2]) / lens[1, 1], torch.ones_like(depth)], -1)
        row = found["raw"][t].reshape(12, -1).T
        out.append({
            "means": (ray * depth[..., None]).reshape(-1, 3) @ back[:3, :3].T + back[:3, 3],
            "quats": torch.nn.functional.normalize(row[:, :4], dim=-1), "scales": row[:, 4:7].exp().clamp_max(0.3), "opacities": row[:, 7].sigmoid(),
            "colours": (row[:, 8:11] * SH0 + frames[t].permute(1, 2, 0).reshape(-1, 3)).clamp(0, 1), "foot": (depth / lens[0, 0]).flatten(),
        })
    return out


def joined(*some: dict) -> dict:
    import torch

    return {k: torch.cat([one[k] for one in some]) for k in some[0]}


def kept(splats: dict, which) -> dict:
    return {k: v[which] for k, v in splats.items()}


def draw(splats: dict, view, lens, wide: int, high: int, behind=0.0, foot: bool = False):
    """The picture, the depth and how much is covered. With ``foot`` the first colour is the width of the pixels it was made from."""
    from gsplat.rendering import rasterization

    colours = splats["foot"][:, None].expand(-1, 3) if foot else splats["colours"]
    picture, cover, _ = rasterization(splats["means"], splats["quats"], splats["scales"], splats["opacities"], colours, view[None], lens[None], wide, high,
                                      packed=True, render_mode="RGB+ED")
    return picture[0, ..., :3] + (1 - cover[0]) * behind, picture[0, ..., 3], cover[0, ..., 0]


def seen_at(points, view, lens, wide: int, high: int):
    """The pixel each point falls on, how far away it is, and which lie inside the picture."""
    there = points @ view[:3, :3].T + view[:3, 3]
    flat = there[:, :2] / there[:, 2:].clamp_min(1e-6) * lens[[0, 1], [0, 1]] + lens[:2, 2]
    spot = flat.nan_to_num(-9).clamp(-9, 1e5).round().long()
    inside = (there[:, 2] > 1e-4) & (spot >= 2).all(dim=1) & (spot[:, 0] < wide - 2) & (spot[:, 1] < high - 2)
    return spot, there[:, 2], inside


def widest(rows, reach: int):
    """The largest value around each pixel."""
    import torch

    return torch.nn.functional.max_pool2d(rows[:, None], reach, 1, reach // 2)[:, 0]


def what_moves(found: dict, frames, splats: list[dict], fps: float):
    """(n, high, wide): the pixels that show something that moves.

    That is what the model calls fast; what hangs in front of something another frame sees behind it; and what has
    another colour in other frames. A thing is taken whole when a part of it moves. When in doubt it moves: that costs
    some splats, whereas a mover taken for still leaves a ghost behind.
    """
    import torch
    from scipy import ndimage

    n, _, high, wide = frames.shape
    depth, views, lenses = found["depth"], found["views"], found["lenses"]
    near, far = -widest(-depth, 5), widest(depth, 5)
    darkest = torch.stack([-widest(-frames[:, c], 5) for c in range(3)], -1)
    lightest = torch.stack([widest(frames[:, c], 5) for c in range(3)], -1)
    cliff = (widest(depth, 3) + widest(-depth, 3)) / depth > 0.08
    speed, others = found["speed"] * fps / depth, range(0, n, max(1, n // 20))
    out = torch.zeros(n, high, wide, dtype=torch.bool, device=depth.device)
    for t in range(n):
        looked, hangs, level, odd = torch.zeros(4, high * wide, device=depth.device)
        colour, rate = frames[t].permute(1, 2, 0).reshape(-1, 3), speed[t].flatten()
        for o in others:
            if o == t:
                continue
            spot, away, inside = seen_at(splats[t]["means"], views[o], lenses[o], wide, high)
            at, away, mine = (o, spot[inside, 1], spot[inside, 0]), away[inside], colour[inside]
            before = away < near[at] * 0.95
            there = ~before & (away < far[at] * 1.05)
            looked[inside] += 1
            hangs[inside] += before.float()
            level[inside] += there.float()
            odd[inside] += (there & (torch.maximum(darkest[at] - mine, mine - lightest[at]).amax(-1) > 0.1)).float()
        sure = (rate > FAST) | (hangs > 0.15 * looked.clamp_min(1)) | (odd > 0.25 * level.clamp_min(2))
        maybe = sure | (rate > SLOW) | (hangs > 0.05 * looked.clamp_min(1)) | (odd > 0.1 * level.clamp_min(2))
        sure = ndimage.binary_opening(sure.reshape(high, wide).cpu().numpy())
        things, _ = ndimage.label(maybe.reshape(high, wide).cpu().numpy() & ~cliff[t].cpu().numpy())
        moved = np.unique(things[sure])
        mask = ndimage.binary_closing(sure | np.isin(things, moved[moved > 0]), iterations=2)
        out[t] = widest(torch.from_numpy(mask).float().to(depth.device)[None], 7)[0] > 0  # with a rim, or an outline would stay behind
    return out


def gathered(found: dict, splats: list[dict], moving, clean) -> dict:
    """What stands still, once: from the middle frame, and from each further one what is still missing or seen closer by."""
    import torch

    n, high, wide = moving.shape
    out = None
    for t in sorted(range(n), key=lambda t: abs(t - n // 2)):
        fresh, view, lens, depth = ~moving[t] & clean[t], found["views"][t], found["lenses"][t], found["depth"][t]
        if out is not None and len(out["means"]):
            _, there, cover = draw(out, view, lens, wide, high)
            foot = draw(out, view, lens, wide, high, foot=True)[0][..., 0] / cover.clamp_min(1e-3)
            mine = depth / lens[0, 0]
            finer = fresh & (mine < 0.6 * foot) & ((there / depth - 1).abs() < 0.1)
            fresh = fresh & ((cover < 0.6) | (there > depth * 1.15)) | finer
            spot, away, inside = seen_at(out["means"], view, lens, wide, high)
            at = (spot[inside, 1], spot[inside, 0])
            stays = torch.ones(len(spot), dtype=torch.bool, device=depth.device)
            stays[inside] = ~(finer[at] & ((away[inside] / depth[at] - 1).abs() < 0.1) & (out["foot"][inside] > 1.3 * mine[at]))
            out = kept(out, stays)
        new = kept(splats[t], fresh.flatten())
        out = new if out is None else joined(out, new)
    return out


def guessed(found: dict, still: dict) -> dict | None:
    """What no frame could see, close behind the edges of near things and behind who never steps aside: the background
    from beside it goes on there. Without it a black gap opens as soon as the camera moves aside."""
    import torch
    from scipy import ndimage

    views, lenses, depth = found["views"], found["lenses"], found["depth"]
    n, high, wide = depth.shape
    reach, near, out, before = max(wide, high) // 7 | 1, float(depth.quantile(0.1) if depth.numel() < 1e7 else depth[::8, ::4, ::4].quantile(0.1)), None, []
    for t in (n // 2, 0, n - 1):
        back = torch.linalg.inv(views[t])
        if any(float((back[:3, 3] - o).norm()) < 0.3 * near for o in before):
            continue  # from nearly the same spot the same would be made again
        before.append(back[:3, 3])
        colours, there, cover = draw(still, views[t], lenses[t], wide, high)
        empty = cover < 0.5
        there = torch.where(empty, 0, there)
        hidden = empty | (there < 0.85 * widest(there[None], reach)[0])
        if bool(hidden.all()):
            continue
        row, column = ndimage.distance_transform_edt(hidden.cpu().numpy(), return_distances=False, return_indices=True)
        from_ = (torch.from_numpy(row).to(depth.device).long(), torch.from_numpy(column).to(depth.device).long())
        far = there[from_]
        soft = lambda rows: torch.from_numpy(ndimage.gaussian_filter(rows.cpu().numpy(), (3, 3, 0)[: rows.ndim])).to(depth.device)  # noqa: E731
        far, colours = soft(far), soft((colours / cover[..., None].clamp_min(0.5))[from_]).clamp(0, 1)
        y, x = torch.meshgrid(torch.arange(0, high, 2, device=depth.device), torch.arange(0, wide, 2, device=depth.device), indexing="ij")
        which = hidden[y, x] & (empty[y, x] | (far[y, x] > 1.15 * there[y, x]))
        y, x = y[which], x[which]
        lens, away = lenses[t], far[y, x]
        points = torch.stack([(x - lens[0, 2]) / lens[0, 0], (y - lens[1, 2]) / lens[1, 1], torch.ones_like(away)], -1) * away[:, None]
        points = points @ back[:3, :3].T + back[:3, 3]
        unseen = torch.ones(len(points), dtype=torch.bool, device=depth.device)
        for o in range(0, n, max(1, n // 20)):
            spot, behind, inside = seen_at(points, views[o], lenses[o], wide, high)
            unseen[inside] &= behind[inside] > 1.03 * depth[o, spot[inside, 1], spot[inside, 0]]
        points, foot = points[unseen], (away / lens[0, 0])[unseen]
        flat = torch.zeros(len(points), 4, device=depth.device)
        flat[:, 0] = 1
        new = {"means": points, "quats": flat, "scales": foot[:, None].expand(-1, 3) * 1.2, "opacities": torch.full_like(foot, 0.9),
               "colours": colours[y, x][unseen], "foot": foot}
        out = new if out is None else joined(out, new)
    return out


def detail(pictures):
    """(n, high, wide): how much the colour changes around each pixel."""
    import torch

    mean = lambda rows: torch.nn.functional.avg_pool2d(rows, 5, 1, 2, count_include_pad=False)  # noqa: E731
    return (mean(pictures**2) - mean(pictures) ** 2).clamp_min(0).sum(1).sqrt()


def chances(details, most: int):
    """How likely each splat is kept so that about ``most`` remain: all of them where there is detail, few on a plain wall."""
    import torch

    if len(details) <= most:
        return torch.ones_like(details)
    weight, low, high = details + 0.02, 0.0, 1e6
    for _ in range(60):
        middle = (low + high) / 2 if high < 1e6 else max(1.0, low * 2)
        if float((weight * middle).clamp_max(1).sum()) > most:
            high = middle
        else:
            low = middle
        if high < 1e6 and high - low < 1e-3 * high:
            break
    return (weight * low).clamp(1e-3, 1)


def thinned(splats: dict, chance) -> dict:
    """Fewer splats, each as much larger as there are fewer around it."""
    import torch

    stays = torch.rand_like(chance) < chance
    out, wider = kept(splats, stays), chance[stays] ** -0.5
    return {**out, "scales": out["scales"] * wider[:, None], "foot": out["foot"] * wider}


def fitted(still: dict, movers: list[dict], found: dict, frames, steps: int, tell) -> tuple[dict, list[dict]]:
    """Both kinds together, brought closer to the frames. Places hardly change: from one side a wrong depth looks right."""
    import torch

    n, _, high, wide = frames.shape
    ends = np.cumsum([0, len(still["means"]), *(len(m["means"]) for m in movers)])
    whole = joined(still, *movers)
    free = {"means": whole["means"].clone(), "quats": whole["quats"].clone(), "scales": whole["scales"].clamp_min(1e-9).log(),
            "opacities": whole["opacities"].clamp(0.01, 0.99).logit(), "colours": whole["colours"].clone()}
    rates = {"means": 2e-5 * float(found["depth"].median()), "quats": 5e-4, "scales": 3e-3, "opacities": 1e-2, "colours": 2.5e-3}
    for value in free.values():
        value.requires_grad_(True)
    # A frame does not tell whether its pixels are covered or only touched, and nothing holds back what grows out of the
    # picture. Seen closer by or from aside, the one is a gap and the other a spike.
    least = (0.45 * whole["foot"]).clamp_min(1e-9).log()[:, None]
    largest = torch.maximum(whole["scales"].amax(1) * 1.2, 1.5 * whole["foot"]).log()[:, None]
    with torch.no_grad():
        free["scales"].clamp_(least, largest)
    first = free["scales"].detach().clone()
    walk = torch.optim.Adam([{"params": [free[k]], "lr": rate} for k, rate in rates.items()], eps=1e-15, fused=True)
    shaped = lambda which: {"means": free["means"][which], "quats": free["quats"][which], "scales": free["scales"][which].exp(),  # noqa: E731
                            "opacities": free["opacities"][which].sigmoid(), "colours": free["colours"][which]}
    order: list[int] = []
    for i in range(steps):
        if i % 20 == 0:
            tell(i / steps)
        order = order or torch.randperm(n).tolist()
        t = order.pop()
        which = torch.cat([torch.arange(ends[1], device=first.device), torch.arange(ends[t + 1], ends[t + 2], device=first.device)])
        picture = draw(shaped(which), found["views"][t], found["lenses"][t], wide, high, torch.rand(3, device=first.device))[0]
        loss = (picture - frames[t].permute(1, 2, 0)).abs().mean() + 0.02 * (free["scales"][which] - first[which]).abs().mean()
        walk.zero_grad()
        loss.backward()
        walk.step()
        with torch.no_grad():
            free["scales"].clamp_(least, largest)
    with torch.no_grad():
        some = [{k: v.detach().clone() for k, v in shaped(slice(int(a), int(b))).items()} for a, b in zip(ends[:-1], ends[1:])]
    return some[0], some[1:]


def closeness(still: dict, movers: list[dict], found: dict, frames) -> float:
    """How well the frames are shown, in decibels."""
    n, _, high, wide = frames.shape
    out = []
    for t in range(0, n, max(1, n // 12)):
        picture = draw(joined(still, movers[t]), found["views"][t], found["lenses"][t], wide, high)[0]
        out.append(-10 * float(((picture - frames[t].permute(1, 2, 0)) ** 2).mean().clamp_min(1e-10).log10()))
    return float(np.mean(out))


def make(pictures: np.ndarray, fps: float, most: int, seed: int, tell) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, dict]:
    """The splats as the first camera sees them (x right, y down, z forward), of any size; for each the frame it belongs
    to, or -1 when it is always there; each frame's view from there and its lens; and facts."""
    import torch

    torch.manual_seed(seed)
    frames = torch.from_numpy(pictures).cuda().permute(0, 3, 1, 2).float() / 255
    n, _, high, wide = frames.shape
    found = look(frames, lambda share: tell("look", 0.08 + 0.42 * share, f"Looking at {n} frames together"))
    torch.cuda.empty_cache()
    with torch.no_grad():
        tell("part", 0.52, "Parting what moves from what stands still")
        splats = splats_of(found, frames)
        del found["raw"]
        moving, depth = what_moves(found, frames, splats, fps), found["depth"]
        # Splats that hang between a thing and what is behind it.
        clean = ~(((widest(depth, 3) - depth) / depth > 0.05) & ((depth + widest(-depth, 3)) / depth > 0.05))
        tell("part", 0.62, "Gathering the background")
        still = gathered(found, splats, moving, clean)
        movers = [kept(splats[t], (moving[t] & clean[t]).flatten()) for t in range(n)]
        del splats
        room, fine = max(most - len(still["means"]), most // 4), detail(frames)
        chance = chances(torch.cat([fine[t][moving[t] & clean[t]] for t in range(n)]), room)
        share = float(chance.mean()) if len(chance) else 1.0
        movers = [thinned(m, own) for m, own in zip(movers, chance.split([len(m["means"]) for m in movers]))]
    still, movers = fitted(still, movers, found, frames, max(400, 10 * n), lambda share: tell("fit", 0.66 + 0.22 * share, "Fitting it to the frames"))
    with torch.no_grad():
        # Only now: no frame shows these, so the fit would do to them whatever it likes.
        extra = guessed(found, {**still, "foot": still["means"][:, 0] * 0})
        still = joined(still, {k: extra[k] for k in still}) if extra else still
        close = closeness(still, movers, found, frames)
        whole = joined(still, *movers)
        frame = torch.cat([torch.full((len(one["means"]),), t - 1, device="cuda") for t, one in enumerate([still, *movers])])
        fine = (whole["opacities"] > FAINT * 1.01) & torch.isfinite(torch.cat([v.reshape(len(frame), -1) for v in whole.values()], 1)).all(dim=1)
        whole, frame = kept(whole, fine), frame[fine]
        start = found["views"][0]
        turn = torch.linalg.inv(start)
        views = (found["views"] @ turn).cpu().numpy()
        # Turning the splats themselves into the first camera's axes: the first view is close to none, but not exactly.
        from scipy.spatial.transform import Rotation

        spin = Rotation.from_matrix(start[:3, :3].cpu().numpy())
        quats = spin * Rotation.from_quat(np.roll(whole["quats"].cpu().numpy(), -1, axis=1))
        out = {"means": (whole["means"] @ start[:3, :3].T + start[:3, 3]).cpu().numpy(), "quats": np.roll(quats.as_quat(), 1, axis=1).astype(np.float32),
               "scales": whole["scales"].clamp_min(1e-9).log().cpu().numpy(), "opacities": whole["opacities"].clamp(1e-6, 1 - 1e-6).logit().cpu().numpy(),
               "sh0": ((whole["colours"] - 0.5) / SH0)[:, None].cpu().numpy()}
    facts = {"still": int((frame < 0).sum()), "moving": round(float((frame >= 0).sum()) / n), "guessed": len(extra["means"]) if extra else 0, "psnr": round(close, 1),
             "depth": depth[0].cpu().numpy(), "thinned": share < 0.15, "gpu_mib": torch.cuda.max_memory_reserved() // 2**20}
    return out, frame.cpu().numpy().astype(np.int32), views, found["lenses"].cpu().numpy(), facts


def upright(means: np.ndarray, opacities: np.ndarray) -> np.ndarray:
    """The matrix into world axes, as in one.py. A clip has no size of its own: the camera is taken to be held as high
    above the floor as people do, or without a floor in sight, things to be a few steps away."""
    import one

    size = FAR / float(np.median(means[opacities > 0, 2]))
    ground = one.floor(means, opacities)
    if ground:
        size = float(np.clip(HELD / ground[1], size / 5, size * 5))
    return one.upright(means * size, opacities) @ np.diag([size, size, size, 1.0])


def path(views: np.ndarray, lenses: np.ndarray, size: tuple[int, int], depth: np.ndarray, matrix: np.ndarray, aspect: float | None = None) -> list[dict]:
    """The way of the camera that filmed the clip, one key about every quarter of a second, with a small round added.
    The round shows the depth, and is no wider than a scene seen from one side can bear. ``aspect`` is the shape of the
    clip itself, which the film gets; ``size`` is rounded for the model."""
    import math

    high, wide = size
    keys = np.unique(np.linspace(0, len(views) - 1, max(5, min(len(views), 24))).round().astype(int))
    near, far = float(np.percentile(depth, 10)), float(np.median(depth))
    # A film is wider than most clips, or taller than most upright ones, and beside a clip there is nothing.
    tall = high * float(np.clip(wide / high / film_shape(aspect or wide / high)[1], 0.6, 1))
    fov = float(np.clip(math.degrees(2 * math.atan(tall / 2 / float(np.median(lenses[:, 1, 1])))) * 0.92, 1, 100))
    sway = near * min(SWAY, 0.7 * math.tan(math.radians(fov / 2)))  # through a long lens, near things soon leave the picture
    place = lambda v: [round(float(x), 4) for x in matrix[:3, :3] @ v + matrix[:3, 3]]  # noqa: E731
    out = []
    for t in keys:
        a = 2 * math.pi * t / (len(views) - 1)
        back = np.linalg.inv(views[t])
        aside = sway * np.array([-math.sin(a), -0.1 * abs(math.sin(a)), (1 - math.cos(a)) / 2])
        out.append({"position": place(back[:3, :3] @ aside + back[:3, 3]), "target": place(back[:3, :3] @ [0, 0, far] + back[:3, 3]), "fov": round(fov, 2)})
    return out
