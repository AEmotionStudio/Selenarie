"""The surfaces of a place as coloured points: how far away each pixel of each picture is, where the pictures agree on it.

The distances are those of the splats, seen from where the pictures were taken; the colours are the pictures' own.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional

MOST = 1_500_000  # points; a file of 15 bytes for each
SOLID = 0.9  # what is seen through more than this has no distance
AGREE = 0.03  # by how much two pictures may differ about a distance, as a share of it
NEEDED = 2  # other pictures that must agree
WITNESSES = 40  # pictures that are asked about a point, at most
STEEP = 0.06  # a step between neighbouring pixels, as a share of the distance, is an edge, and in the middle of it is nothing
FAR = 30.0  # times as far as the cameras stand apart: what is beyond does not change from picture to picture, so its distance is a guess
FAR_ALONE = 15.0  # the same with one picture: times its middle distance


def distances(splats: dict[str, torch.Tensor], views: torch.Tensor, lenses: torch.Tensor, sizes: list[tuple[int, int]]) -> list:
    """For each camera how far each pixel is; 0 where that is unknown. ``sizes``: width, height."""
    from gsplat import rasterization

    far = []
    for view, lens, (wide, high) in zip(views, lenses, sizes):
        out, solid, _ = rasterization(splats["means"], splats["quats"], splats["scales"].exp(), splats["opacities"].sigmoid(), splats["sh0"][:, 0], view[None], lens[None], wide, high, render_mode="ED", packed=True)
        depth = torch.where(solid[0, ..., 0] > SOLID, out[0, ..., 0], 0.0)
        # The mean of what lies before and behind an edge lies in the air between them.
        most = functional.max_pool2d(depth[None, None], 3, 1, 1)[0, 0]
        least = -functional.max_pool2d(-depth[None, None], 3, 1, 1)[0, 0]
        far.append(torch.where(most - least < STEEP * depth, depth, 0.0))
    return far


def agreed(points: torch.Tensor, asked: list[int], far: list, views: torch.Tensor, lenses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """In how many of the pictures ``asked`` a point is as far away as it should be, and in how many one looks right through it."""
    count, against = torch.zeros(2, len(points), device=points.device)
    for k in asked:
        there = points @ views[k, :3, :3].T + views[k, :3, 3]
        spot = there @ lenses[k].T
        spot = (spot[:, :2] / spot[:, 2:].clamp_min(1e-9)).long()
        high, wide = far[k].shape
        fits = (there[:, 2] > 0) & (spot >= 0).all(1) & (spot[:, 0] < wide) & (spot[:, 1] < high)
        depth = far[k][spot[:, 1].clamp(0, high - 1), spot[:, 0].clamp(0, wide - 1)]
        off = torch.where(fits & (depth > 0), depth / there[:, 2] - 1, -1.0)
        count += off.abs() < AGREE
        against += off > 2 * AGREE
    return count, against


def thinned(points: torch.Tensor, colours: torch.Tensor, most: int, middle: torch.Tensor, near: float) -> tuple[torch.Tensor, torch.Tensor]:
    """At most ``most`` points: one for each small cube of space, in the mean colour of all that were in it. Up to ``near``
    from the middle all cubes are of one size, and twice as large at each further doubling of the distance."""
    if len(points) <= most:
        return points, colours
    low, some = points.amin(0), points[:: max(1, len(points) // 100_000)]
    level = (((points - middle).norm(dim=1) / near).clamp_min(1e-9).log2() + 1).clamp(0, 7).long()
    # Few points far out must not decide how fine the cubes are.
    fine, coarse = 0.0, max(float((some.quantile(0.95, dim=0) - some.quantile(0.05, dim=0)).max()), 1e-9)

    def cubes(cell: float) -> torch.Tensor:
        at = ((points - low) / (cell * 2.0**level)[:, None]).long().clamp(0, 2**20 - 1)
        return level << 60 | at[:, 0] << 40 | at[:, 1] << 20 | at[:, 2]

    for _ in range(18):
        cell = (fine + coarse) / 2
        fine, coarse = (fine, cell) if len(cubes(cell).unique()) <= most else (cell, coarse)
    _, which, count = cubes(coarse).unique(return_inverse=True, return_counts=True)
    mean = lambda v: torch.zeros(len(count), 3, device=v.device, dtype=torch.float64).index_add_(0, which, v.double()) / count[:, None]  # noqa: E731
    return mean(points).float(), mean(colours).round().to(torch.uint8)


def around(eyes: np.ndarray, known: torch.Tensor, card) -> tuple[torch.Tensor, float]:
    """The middle of the cameras, and how far from it things count as near: as far as most cameras are, or half as far as most things."""
    middle = eyes.mean(axis=0)
    return card(middle), max(float(np.median(np.linalg.norm(eyes - middle, axis=1))), 0.5 * float(known.median()), 1e-9)


def make(made: dict[str, np.ndarray], views: np.ndarray, lenses: np.ndarray, pictures: list, sizes: list[tuple[int, int]], most: int = MOST) -> tuple[np.ndarray, np.ndarray]:
    """Points and their colours (0 to 255), in the axes of the views."""
    card = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device="cuda")  # noqa: E731
    with torch.no_grad():
        splats = {k: card(made[k]) for k in ("means", "quats", "scales", "opacities", "sh0")}
        eyes = -np.einsum("nji,nj->ni", views[:, :3, :3], views[:, :3, 3])
        ahead = views[:, 2, :3]
        views, lenses = card(np.asarray(views)[:, :3]), card(lenses)
        views = torch.cat([views, card([[[0, 0, 0, 1]]]).expand(len(views), 1, 4)], dim=1)
        far = distances(splats, views, lenses, sizes)
        apart = np.linalg.norm(eyes[:, None] - eyes[None], axis=2)
        known = torch.cat([d[d > 0][::50] for d in far])
        if not len(known):
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        limit = FAR * float(apart.max()) if len(views) > 1 else FAR_ALONE * float(known.median())
        chance = torch.Generator("cuda").manual_seed(0)
        share = min(1.0, 5 * most / sum(w * h for w, h in sizes))  # more would only be averaged away
        points, colours = [], []
        for i, (wide, high) in enumerate(sizes):
            rows, columns = torch.nonzero((far[i] > 0) & (far[i] < limit) & (torch.rand(high, wide, device="cuda", generator=chance) < share), as_tuple=True)
            depth = far[i][rows, columns]
            rays = torch.stack([columns + 0.5, rows + 0.5, torch.ones_like(depth)], dim=1) @ torch.linalg.inv(lenses[i]).T
            at = (rays * depth[:, None] - views[i, :3, 3]) @ views[i, :3, :3]
            near = [int(k) for k in np.argsort(apart[i]) if k != i and ahead[k] @ ahead[i] > 0][:WITNESSES]
            count, against = agreed(at, near, far, views, lenses)
            fine = (count >= min(NEEDED, len(near))) & (count >= against)
            picture = torch.from_numpy(np.array(pictures[i])).cuda()
            points.append(at[fine])
            colours.append(picture[rows[fine], columns[fine]])
        points, colours = thinned(torch.cat(points), torch.cat(colours), most, *around(eyes, known, card))
    return points.cpu().numpy(), colours.cpu().numpy()
