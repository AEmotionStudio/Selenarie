"""Heads that talk: from the 52 expressions and the turn of the head in every frame to the nodes and weights in motion/tracked.motion.

UIKA builds a head on FLAME. stages/face/maker.py writes down where on it each splat sits, so for every expression it is
known which way each splat goes. That would be 52 shapes for every splat; tracked.motion has at most 256 nodes, and each
splat follows four. An expression shifts the skin and does not turn it, and a mix of shifted nodes shifts by the mix, so
the nodes can stand for typical spots of the skin and every splat for a mix of four such spots. ``spots`` finds them for
the clip at hand: what it does not use costs nothing. On the clips tried, 99 of 100 splats of a life-sized head stayed
within 0.35 mm of where they belong.

Everything in the upright axes of the unfinished splat.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

SHAPES = Path(__file__).resolve().parents[2] / "models" / "face" / "shapes.safetensors"
NODES = 250
ROUNDS = 12
EYES = (8, 9)  # the blinks among the expressions, left and right
LEVER = 0.15  # metres from the neck's joint to the face: what a wrong share of its turn is multiplied by


def shapes() -> np.ndarray:
    """(52, 5023, 3) metres each point of FLAME moves with an expression."""
    from safetensors.numpy import load_file

    if not SHAPES.is_file():
        raise SystemExit("motion: the expressions of the head are missing; run scripts/setup/face.sh")
    out = load_file(SHAPES)["_"].astype(np.float32)
    left, right = (np.linalg.norm(out[i], axis=1).max() for i in EYES)
    out[EYES[1]] *= left / right  # as published, the right eye closes less
    return out


def mixes(spots, wanted):
    """For every row of ``wanted`` (N, D) the mix of its four ``spots`` (N, 4, D) nearest to it, and how far off that is, squared.

    Shares are not negative and add up to one, so every subset of the four is tried.
    """
    import torch

    count, device = len(wanted), wanted.device
    gram, along, own = spots @ spots.transpose(1, 2), (spots @ wanted[:, :, None])[..., 0], (wanted * wanted).sum(1)
    best, shares = torch.full((count,), torch.inf, device=device), torch.zeros(count, 4, device=device)
    for size in range(1, 5):
        for some in map(list, itertools.combinations(range(4), size)):
            ones = torch.ones(count, size, 1, device=device)
            g, b = gram[:, some][:, :, some], along[:, some]
            table = torch.cat([torch.cat([g + 1e-10 * torch.eye(size, device=device), ones], 2),
                               torch.cat([ones.transpose(1, 2), torch.zeros(count, 1, 1, device=device)], 2)], 1)
            w = torch.linalg.solve_ex(table, torch.cat([b, ones[:, :1, 0]], 1)[..., None])[0][:, :size, 0]
            off = torch.einsum("ni,nij,nj->n", w, g, w) - 2 * (w * b).sum(1) + own
            better = (w >= -1e-6).all(1) & torch.isfinite(off) & (off < best)
            best[better] = off[better]
            whole = torch.zeros(count, 4, device=device)
            whole[:, some] = w
            shares[better] = whole[better]
    return shares.clamp(min=0), best.clamp(min=0)


def spots(rows, count: int, rounds: int = ROUNDS):
    """``count`` spots so that each of the ``rows`` is nearly a mix of four of them: the spots, which four, and their shares.

    Starts with rows far from each other. Then, in turn, every row picks its best four, and the spots move to suit them.
    """
    import torch

    device, still = rows.device, torch.zeros(1, rows.shape[1], device=rows.device)
    away, chosen = (rows**2).sum(1), [still[0]]  # one spot that never moves
    for _ in range(min(count, len(rows)) - 1):
        far = rows[int(away.argmax())]
        chosen.append(far)
        away = torch.minimum(away, ((rows - far) ** 2).sum(1))
    at = torch.stack(chosen)
    count, which = len(at), None
    for turn in range(rounds):
        which_now = torch.cdist(rows, at).topk(4, largest=False).indices
        shares, off = mixes(at[which_now], rows)
        if which is not None:  # what served before may still be better
            shares_before, off_before = mixes(at[which], rows)
            stay = off_before <= off
            which_now[stay], shares[stay], off[stay] = which[stay], shares_before[stay], off_before[stay]
        which = which_now
        # Exchange the least of the four for the spot that lies furthest in the direction still missing.
        left = rows - (shares[..., None] * at[which]).sum(1)
        swapped = which.clone()
        swapped[torch.arange(len(rows), device=device), shares.argmin(1)] = (left @ at.T).argmax(1)
        shares_new, off_new = mixes(at[swapped], rows)
        better = off_new < off
        which[better], shares[better] = swapped[better], shares_new[better]
        if turn < rounds - 1:
            table, sums = 1e-2 * torch.eye(count, device=device), 1e-2 * at
            for i in range(4):
                sums.index_add_(0, which[:, i], shares[:, i, None] * rows)
                for j in range(4):
                    table.view(-1).index_add_(0, which[:, i] * count + which[:, j], shares[:, i] * shares[:, j])
            at = torch.linalg.solve(table, sums)
            at[0] = 0
    return at, which, shares


def nodes_for(moves: np.ndarray, values: np.ndarray, neck: np.ndarray, angle: float, device: str, count: int = NODES):
    """How the nodes of a clip shift (T, K, 3), their share of the neck's turn (K), and the nodes and shares (N, 4) of every splat.

    ``moves`` (N, S, 3): metres each splat goes with each expression; ``values`` (T, S); ``angle``: how far the head turns, in radians.
    """
    import torch

    # Along these directions among the expressions the clip has the same strength everywhere, so that distances between
    # the rows below are distances between the ways of splats, on average over the clip, in centimetres.
    strength, ways = np.linalg.eigh((values.T @ values / len(values)).astype(np.float64))
    kept = strength > max(strength.max() * 1e-7, 1e-12)
    ways, strength = ways[:, kept], np.sqrt(strength[kept])
    turning = max(100 * LEVER * angle, 0.05)
    rows = np.concatenate([100 * np.einsum("nsc,sk->nkc", moves, ways * strength).reshape(len(moves), -1), turning * neck[:, None]], 1)
    with torch.no_grad():
        at, which, shares = spots(torch.from_numpy(rows.astype(np.float32)).to(device), count)
    at, which, shares = (t.cpu().numpy() for t in (at, which, shares))
    shifts = np.einsum("tk,nkc->tnc", values @ (ways / strength), at[:, :-1].reshape(len(at), -1, 3) / 100)
    order = np.argsort(-shares, axis=1)
    which, shares = np.take_along_axis(which, order, 1), np.take_along_axis(shares, order, 1)
    whole = np.round(shares / shares.sum(1, keepdims=True) * 255).astype(np.int64)
    whole[:, 0] += 255 - whole.sum(1)
    return shifts, np.clip(at[:, -1] / turning, 0, 1), which.astype(np.uint8), whole.astype(np.uint8)


def rig_for(face: dict, clip: dict, points: np.ndarray, matrix: np.ndarray, device: str = "cpu"):
    """The nodes and weights for the finished splat; the arguments are those of ``skeleton.rig_for``."""
    from rig import Rig
    from scipy.spatial.transform import Rotation
    from skeleton import in_file, same_splats

    which = same_splats(face["points"], points)
    corners, shares, neck = face["corners"][which].astype(np.int64), face["shares"][which], face["neck"][which].astype(np.float64)
    values, turns = clip["values"].astype(np.float64), Rotation.from_matrix(clip["turns"]).as_rotvec()
    moves = np.einsum("nk,snkc->nsc", shares, shapes()[:, corners], optimize=True)
    angle = float(np.sqrt((turns**2).sum(1).mean()))
    shifts, share, nodes, weights = nodes_for(moves, values, neck, angle, device)
    count = shifts.shape[1]
    turned = Rotation.from_rotvec((turns[:, None] * share[None, :, None]).reshape(-1, 3)).as_matrix().reshape(len(turns), count, 3, 3)
    pivot = face["pivot"].astype(np.float64)
    placed = pivot + np.einsum("tkab,tkb->tka", turned, shifts - pivot)
    return Rig(*in_file(turned, placed, matrix), nodes, weights)
