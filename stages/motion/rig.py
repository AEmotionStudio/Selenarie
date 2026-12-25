"""Move a still splat with a few nodes, so that every splat keeps its identity.

A node is a place on the object with a position and a turn in every frame. Each splat
follows its nearest nodes, where "near" is measured along the object and not through
the air: a hand resting on a hip belongs to the arm. The way along the object is the
shortest path through a net of neighbouring solid splats. Where two neighbours of the net
move far apart later, as two legs that touch at first, they only touch: no path leads there.

The moves of a splat's nodes are blended as dual quaternions, so a splat is only ever
moved and turned, never squeezed, and joints keep their thickness. The viewer does the
same on the graphics card (SplatSkinning in Spark). numpy and scipy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

INFLUENCES = 4  # nodes per splat; the viewer takes no more
NEIGHBOURS = 6
SOLID = 0.1  # splats at least this opaque make up the net; the nodes are picked among the same
NET_POINTS = 40_000
JUMP = 100.0  # how much farther a link counts that leaves the surface
APART = 2.0  # neighbours that part by this many times the way between their nodes only touch
SOFTEN = 30  # rounds of evening out the weights along the net
AGREE = 0.08  # of the size of the whole: how far apart the nodes of one splat may take it
FRAMES = 24  # that are looked at for it
NEAR = 8  # points of the net that a splat takes its weights from


@dataclass
class Rig:
    """In frame t node k takes a point x to turns[t, k] x + shifts[t, k]."""

    turns: np.ndarray  # (T, K, 4), w x y z
    shifts: np.ndarray  # (T, K, 3)
    joints: np.ndarray  # (N, INFLUENCES) nodes of every splat, the most important first
    weights: np.ndarray  # (N, INFLUENCES) whole numbers; each row adds up to 255


@dataclass
class Moments:
    """A scene in which every frame has splats of its own beside those that are always there."""

    frame: np.ndarray  # (N,) the frame a splat belongs to, or -1
    frames: int


def thinned(points: np.ndarray, most: int) -> np.ndarray:
    """Indices of at most about ``most`` points, evenly spread: one for every small cube of space."""
    if len(points) <= most:
        return np.arange(len(points))
    low, size = points.min(0), max(float(np.ptp(points, axis=0).max()), 1e-9)
    few, many = size / 2000, size / 4
    for _ in range(18):
        cell = (few * many) ** 0.5
        keys = np.floor((points - low) / cell).astype(np.int64)
        found = np.unique(keys @ np.array([1, 1 << 20, 1 << 40]), return_index=True)[1]
        few, many = (cell, many) if len(found) > most else (few, cell)
    keys = np.floor((points - low) / many).astype(np.int64)
    return np.sort(np.unique(keys @ np.array([1, 1 << 20, 1 << 40]), return_index=True)[1])


def net_of(points: np.ndarray, neighbours: int = NEIGHBOURS) -> tuple[np.ndarray, np.ndarray]:
    """(E, 2) pairs of neighbouring points and their distances."""
    apart, near = cKDTree(points).query(points, k=np.arange(1, min(neighbours + 1, len(points)) + 1), workers=-1)
    a = np.repeat(np.arange(len(points)), near.shape[1] - 1)
    return np.stack([a, near[:, 1:].ravel()], 1), apart[:, 1:].ravel()


def facing(points: np.ndarray, which: np.ndarray, neighbours: int = 12) -> np.ndarray:
    """(len(which), 3) which way the surface faces at some of the points (either side of it)."""
    near = cKDTree(points).query(points[which], k=np.arange(1, min(neighbours, len(points)) + 1), workers=-1)[1]
    local = points[near] - points[near].mean(1, keepdims=True)
    return np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))[1][:, :, 0]


def as_felt(points: np.ndarray, pairs: np.ndarray, lengths: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Lengths of the links, much longer where one leaves the surface: skin runs across the way it
    faces, a jump from an arm to the body beside it runs along it."""
    way = (points[pairs[:, 1]] - points[pairs[:, 0]]) / np.maximum(lengths, 1e-9)[:, None]
    out = [np.einsum("ni,ni->n", way, normals[pairs[:, side]]) ** 2 for side in (0, 1)]
    return lengths * (1 + JUMP * np.minimum(*out))


def matrix_of(pairs: np.ndarray, lengths: np.ndarray, count: int):
    graph = coo_matrix((np.maximum(lengths, 1e-9), (pairs[:, 0], pairs[:, 1])), shape=(count, count)).tocsr()
    return graph.maximum(graph.T)


def ways(points: np.ndarray, pairs: np.ndarray, lengths: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """(len(points), len(starts)) distances along the net; loose parts are reached in a straight line, at a price."""
    graph = matrix_of(pairs, lengths, len(points))
    along = dijkstra(graph, directed=False, indices=starts).T
    lost = ~np.isfinite(along)
    if lost.any():
        # A part without a single node takes the nodes nearest to it as a whole, so that it stays in one piece.
        _, part = connected_components(graph, directed=False)
        for p in np.unique(part[lost.all(1)]):
            mine = part == p
            tree = cKDTree(points[mine])
            along[mine] = tree.query(points[starts])[0][None]
        size = float(np.linalg.norm(np.ptp(points, axis=0)))
        rows, cols = np.nonzero(~np.isfinite(along))
        along[rows, cols] = np.linalg.norm(points[rows] - points[starts[cols]], axis=1) + 10 * size
    return along


def touching(net: np.ndarray, pairs: np.ndarray, nearest: np.ndarray, rest: np.ndarray, turn: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Which links of the net join two things that only touch: their nearest nodes take them far apart in some frame."""
    a, b = nearest[pairs].T
    some = np.flatnonzero(a != b)
    a, b, middle = a[some], b[some], net[pairs[some]].mean(1)
    apart = np.zeros(len(some))
    for r, s in zip(turn, shifts):
        gap = np.einsum("nij,nj->ni", r[a] - r[b], middle) + s[a] - s[b]
        apart = np.maximum(apart, np.linalg.norm(gap, axis=1))
    out = np.zeros(len(pairs), dtype=bool)
    out[some] = apart > APART * np.linalg.norm(rest[a] - rest[b], axis=1)
    return out


def shares(along: np.ndarray, count: int = INFLUENCES) -> np.ndarray:
    """(P, K) how much each node counts: smooth, and exactly nothing for all but the nearest ``count``."""
    edge = np.partition(along, count, axis=1)[:, count:count + 1] if along.shape[1] > count else along.max(1, keepdims=True) * 1.5
    near = along / np.maximum(edge, 1e-9)
    weights = np.clip(1 - near, 0, 1) ** 2 / np.maximum(near, 1e-3)
    empty = weights.sum(1) <= 0
    weights[empty, along[empty].argmin(1)] = 1
    return (weights / weights.sum(1, keepdims=True)).astype(np.float32)


def softened(weights: np.ndarray, pairs: np.ndarray, ease: np.ndarray) -> np.ndarray:
    """The weights evened out between neighbours; ``ease`` is 1 for a link along the surface and near 0 for a jump."""
    count = len(weights)
    graph = coo_matrix((ease, (pairs[:, 0], pairs[:, 1])), shape=(count, count)).tocsr()
    graph = graph.maximum(graph.T) + diags(np.full(count, 0.5))
    graph = (diags(1 / np.asarray(graph.sum(1)).ravel()) @ graph).tocsr().astype(np.float32)
    for _ in range(SOFTEN):
        weights = graph @ weights
    return weights


def agreed(points: np.ndarray, weights: np.ndarray, turn: np.ndarray, shifts: np.ndarray, rest: np.ndarray, most: float) -> np.ndarray:
    """The weights without the nodes that would take a point farther than ``most`` from where the others take it. Between
    a hand and the thigh it hung beside, a mean of both would hang in the air. Nodes that lie farther apart than that
    to begin with may part by as much again: a skirt that flares out is still one piece."""
    heavy = np.argsort(-weights, axis=1)[:, :2 * INFLUENCES]
    share = np.take_along_axis(weights, heavy, 1)
    may = np.maximum(most, np.linalg.norm(rest[heavy][:, :, None] - rest[heavy][:, None], axis=3))
    alike = np.ones((len(points), heavy.shape[1], heavy.shape[1]), dtype=bool)
    for r, s in zip(turn, shifts):
        there = np.einsum("nkij,nj->nki", r[heavy], points) + s[heavy]
        for k in range(heavy.shape[1]):
            alike[:, k] &= np.linalg.norm(there - there[:, k:k + 1], axis=2) <= may[:, k]
    best = (alike * share[:, None]).sum(2).argmax(1)
    share = share * alike[np.arange(len(points)), best]
    out = np.zeros_like(weights)
    np.put_along_axis(out, heavy, share / share.sum(1, keepdims=True), 1)
    return out


def handed_on(points: np.ndarray, net: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, INFLUENCES) nodes and whole weights of all splats, blended from the points of the net around each."""
    tree, count = cKDTree(net), min(INFLUENCES, weights.shape[1])
    joints, whole = np.zeros((len(points), INFLUENCES), dtype=np.int64), np.zeros((len(points), INFLUENCES), dtype=np.int64)
    for start in range(0, len(points), 20_000):
        part = slice(start, start + 20_000)
        apart, near = tree.query(points[part], k=np.arange(1, min(NEAR, len(net)) + 1), workers=-1)
        theirs = weights[near]
        # A point that follows quite other nodes than the nearest one does belongs to another limb.
        alike = np.clip(3 - 2 * np.abs(theirs - theirs[:, :1]).sum(2), 0, 1)
        share = alike * (1 - apart / (apart[:, -1:] * 1.0001 + 1e-12))
        share[:, 0] += 1e-6
        mine = np.einsum("nj,njk->nk", (share / share.sum(1, keepdims=True)).astype(np.float32), theirs)
        order = np.argsort(-mine, axis=1)[:, :count + 1]
        best = np.take_along_axis(mine, order, 1)
        if best.shape[1] > count:  # so that a node fades out before another takes its place
            best = best[:, :count] - best[:, count:] * (best[:, :1] > best[:, count:])
        best = np.round(best / best.sum(1, keepdims=True) * 255).astype(np.int64)
        best[:, 0] += 255 - best.sum(1)
        joints[part, :count], whole[part, :count] = order[:, :count], best
    return joints, whole


def bind(points: np.ndarray, opacity: np.ndarray, positions: np.ndarray, rotations: np.ndarray) -> Rig:
    """Tie every splat to the nodes. Frame 0 is the pose the splat is in."""
    if positions.shape[1] > 256 or not (np.isfinite(positions).all() and np.isfinite(rotations).all()):
        raise SystemExit("motion: the movement cannot be used: it has more than 256 nodes, or numbers that are none")
    rest = positions[0].astype(np.float64)
    turn = (rotations @ np.swapaxes(rotations[:1], -1, -2)).astype(np.float64)
    shifts = positions - np.einsum("tkij,kj->tki", turn, rest)
    solid = np.flatnonzero(opacity >= SOLID)
    if len(solid) < 200:
        solid = np.argsort(-opacity)[:max(200, len(points) // 2)]
    dense = points[solid].astype(np.float64)
    few = thinned(dense, NET_POINTS)
    net = dense[few]
    pairs, lengths = net_of(net)
    felt = as_felt(net, pairs, lengths, facing(dense, few))
    # Of several nodes in one place only the first is used.
    starts, used = np.unique(cKDTree(net).query(rest)[1], return_index=True)
    along = ways(net, pairs, felt, starts)
    loose = touching(net, pairs, along.argmin(1), rest[used], turn[:, used], shifts[:, used])
    if loose.any():
        felt[loose] += np.linalg.norm(np.ptp(net, axis=0)) / 4
        along = ways(net, pairs, felt, starts)
    weights = softened(shares(along), pairs, lengths / np.maximum(felt, 1e-9))
    some = np.unique(np.linspace(0, len(turn) - 1, FRAMES).round().astype(int))
    weights = agreed(net, weights, turn[some][:, used], shifts[some][:, used], rest[used], AGREE * float(np.ptp(rest, axis=0).max()))  # the nodes' size: stray splats lie far off
    joints, whole = handed_on(points, net, weights)
    return Rig(steady(quaternions(turn)), shifts, used[joints].astype(np.uint8), whole.astype(np.uint8))


def steady(turns: np.ndarray) -> np.ndarray:
    """The same turns, each written with the sign nearest to the frame before, so that in-between frames can be blended."""
    flips = np.where((turns[1:] * turns[:-1]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    return np.concatenate([turns[:1], turns[1:] * np.cumprod(flips, axis=0)])


def quaternions(m: np.ndarray) -> np.ndarray:
    """(..., 4) w x y z of (..., 3, 3) rotations."""
    return Rotation.from_matrix(m.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(*m.shape[:-2], 4)


def times(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion products a b: first the turn b, then a."""
    w, x, y, z = np.moveaxis(a, -1, 0)
    W, X, Y, Z = np.moveaxis(b, -1, 0)
    return np.stack([w*W - x*X - y*Y - z*Z, w*X + x*W + y*Z - z*Y, w*Y - x*Z + y*W + z*X, w*Z + x*Y - y*X + z*W], -1)


def posed(rig: Rig, points: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
    """The points in frame t, and how far each has turned (w x y z). The same arithmetic as the viewer's."""
    q = rig.turns[t]
    d = 0.5 * times(np.concatenate([np.zeros_like(rig.shifts[t][:, :1]), rig.shifts[t]], 1), q)
    turns, duals = q, d
    q, d = np.zeros((2, len(points), 4))
    for joint, share in zip(rig.joints.T, rig.weights.T / 255.0):
        mine = turns[joint]
        share = np.where((q * mine).sum(1) < 0, -share, share)[:, None]  # blend the short way round
        q, d = q + share * mine, d + share * duals[joint]
    size = np.linalg.norm(q, axis=1, keepdims=True)
    q, d = q / size, d / size
    shift = 2 * times(d, q * np.array([1, -1, -1, -1.0]))[:, 1:]
    turned = points + 2 * np.cross(q[:, 1:], np.cross(q[:, 1:], points) + q[:, :1] * points)
    return turned + shift, q
