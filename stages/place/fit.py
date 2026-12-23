"""Splats fitted to pictures whose cameras are known, with gsplat."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional

SH0 = 0.28209479177387814
SEEDS = 200_000  # splats to begin with, spread over all pictures, besides the points COLMAP found
RATES = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3}
EVERY = 8  # each eighth picture is held back when the result is to be checked


def spread(pictures: list[np.ndarray], views: np.ndarray, lenses: np.ndarray, seen: list, use: list[int], many: int) -> tuple[np.ndarray, np.ndarray]:
    """More places to begin at: pixels of every picture, as far away as the known points nearest to them. COLMAP finds few points far off."""
    from scipy.spatial import cKDTree

    rng, places, colours = np.random.default_rng(1), [], []
    for k in use:
        pixels, points = seen[k]
        depth = points @ views[k, 2, :3] + views[k, 2, 3] if len(points) else np.zeros(0)
        pixels, depth = pixels[depth > 0], depth[depth > 0]
        if len(depth) < 20:
            continue
        high, wide = pictures[k].shape[:2]
        spots = rng.uniform([0, 0], [wide, high], (many // len(use), 2))
        away, near = cKDTree(pixels).query(spots, k=3)
        weight = 1 / (away + 1)
        far = np.exp((np.log(depth[near]) * weight).sum(axis=1) / weight.sum(axis=1))
        rays = np.column_stack([spots, np.ones(len(spots))]) @ np.linalg.inv(lenses[k]).T
        places.append((rays * far[:, None] - views[k, :3, 3]) @ views[k, :3, :3])
        colours.append(pictures[k][spots[:, 1].astype(int), spots[:, 0].astype(int)] / 255)
    return (np.concatenate(places), np.concatenate(colours)) if places else (np.zeros((0, 3)), np.zeros((0, 3)))


def likeness(x, y, window):
    """SSIM of two pictures, height by width by colour."""
    a, b = (v.permute(2, 0, 1)[None] for v in (x, y))
    stack = torch.cat([a, b, a * a, b * b, a * b]).reshape(-1, 1, *x.shape[:2])
    soft = functional.conv2d(functional.conv2d(stack, window.view(1, 1, -1, 1), padding=(5, 0)), window.view(1, 1, 1, -1), padding=(0, 5))
    a, b, aa, bb, ab = soft.reshape(5, 3, *x.shape[:2])
    return ((2 * a * b + 1e-4) * (2 * (ab - a * b) + 9e-4) / ((a * a + b * b + 1e-4) * (aa - a * a + bb - b * b + 9e-4))).mean()


def fit(pictures: list[np.ndarray], views: np.ndarray, lenses: np.ndarray, points: np.ndarray, colours: np.ndarray, seen: list,
        steps: int, most: int, seed: int, check: bool, tell) -> tuple[dict[str, np.ndarray], dict]:
    """The splats in the axes of the views, and how well they show pictures they were not made from, when asked."""
    from gsplat import DefaultStrategy, rasterization
    from scipy.spatial import cKDTree

    torch.manual_seed(seed)
    order = np.random.default_rng(seed)
    held = list(range(EVERY // 2, len(pictures), EVERY)) if check else []
    use = [i for i in range(len(pictures)) if i not in held]
    more = spread(pictures, views, lenses, seen, use, SEEDS)
    points, colours = np.concatenate([points, more[0]]), np.concatenate([colours, more[1]])
    # Everything happens at a size where the cameras fill a ball of radius 1.
    eyes = -np.einsum("nji,nj->ni", views[:, :3, :3], views[:, :3, 3])
    middle = eyes.mean(axis=0)
    size = max(float(np.linalg.norm(eyes - middle, axis=1).max()) * 1.1, 1e-9)
    views = views.copy()
    views[:, :3, 3] = (views[:, :3, 3] + views[:, :3, :3] @ middle) / size
    points = (points - middle) / size
    gap = cKDTree(points).query(points, k=4, workers=4)[0][:, 1:].mean(axis=1).clip(1e-5)

    card = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device="cuda")  # noqa: E731
    begin = {"means": points, "scales": np.log(gap)[:, None].repeat(3, axis=1), "quats": np.tile([1.0, 0, 0, 0], (len(points), 1)),
             "opacities": np.zeros(len(points)), "sh0": ((colours - 0.5) / SH0)[:, None]}
    splats = torch.nn.ParameterDict({k: torch.nn.Parameter(card(v)) for k, v in begin.items()})
    makers = {k: torch.optim.Adam([splats[k]], lr=v, eps=1e-15) for k, v in RATES.items()}
    growing = DefaultStrategy(refine_start_iter=300, refine_stop_iter=int(steps * 0.6), reset_every=int(steps * 0.3), absgrad=True, grow_grad2d=6e-4)
    growing.check_sanity(splats, makers)
    state = growing.initialize_state(scene_scale=1.0)
    views, lenses = card(views), card(lenses)
    shown = [torch.from_numpy(p).cuda() for p in pictures]
    # Cameras change their exposure from picture to picture.
    light = torch.nn.Parameter(torch.zeros(len(pictures), 6, device="cuda"))
    lamp = torch.optim.Adam([light], lr=2e-3)
    window = torch.exp(-((torch.arange(11, device="cuda") - 5.0) ** 2) / 4.5)
    window /= window.sum()

    def draw(i: int):
        high, wide = shown[i].shape[:2]
        out, _, info = rasterization(splats["means"], splats["quats"], splats["scales"].exp(), splats["opacities"].sigmoid(), splats["sh0"], views[i][None], lenses[i][None],
                                     wide, high, sh_degree=0, packed=True, rasterize_mode="antialiased", absgrad=True)
        return out[0], info

    queue: list[int] = []
    for step in range(steps):
        if not queue:
            queue = list(order.permutation(use))
        i = queue.pop()
        makers["means"].param_groups[0]["lr"] = RATES["means"] * 0.01 ** (step / steps)
        made, info = draw(i)
        made, truth = made * light[i, :3].exp() + light[i, 3:], shown[i].float() / 255
        loss = 0.8 * (made - truth).abs().mean() + 0.2 * (1 - likeness(made, truth, window)) + 0.01 * (light[i] ** 2).sum()
        growing.step_pre_backward(splats, makers, state, step, info)
        loss.backward()
        before = splats["means"].detach().clone()
        for maker in (*makers.values(), lamp):
            maker.step()
            maker.zero_grad(set_to_none=True)
        with torch.no_grad():  # what is far away has further to go
            splats["means"].copy_(before + (splats["means"] - before) * before.norm(dim=1, keepdim=True).clamp(1, 50))
        if len(splats["means"]) >= most:
            growing.refine_stop_iter = min(growing.refine_stop_iter, step)
        growing.step_post_backward(splats, makers, state, step, info, packed=True)
        if step % 100 == 99:
            tell("fit", 0.42 + 0.53 * (step + 1) / steps, f"Fitting splats to the pictures: step {step + 1} of {steps}, {len(splats['means'])} splats")
    facts = {"gpu_mib": torch.cuda.max_memory_reserved() // 2**20}
    if held:
        facts["check_db"] = round(float(np.mean([score(draw(i)[0].detach(), shown[i].float() / 255) for i in held])), 2)
        facts["held_back"] = len(held)
    out = {k: v.detach().cpu().numpy() for k, v in splats.items()}
    out["means"], out["scales"] = out["means"] * size + middle, out["scales"] + math.log(size)
    return out, facts


def score(made, truth) -> float:
    """PSNR once the exposure is matched."""
    flat = torch.cat([made.reshape(-1, 3), torch.ones(made.shape[0] * made.shape[1], 1, device=made.device)], dim=1)
    match = torch.linalg.lstsq(flat, truth.reshape(-1, 3)).solution
    return -10 * math.log10(max(float((((flat @ match).clamp(0, 1) - truth.reshape(-1, 3)) ** 2).mean()), 1e-10))
