"""Splats fitted to twelve videos around a person, one moment after the other.

Each moment begins with the splats of the one before, carried along by the limb they lie on. The videos were made up,
so they do not agree to the last centimetre; fitted as they are, that comes out blurred. So each view may bend a
little, smoothly, except the one from the front.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from fit import SH0
from torch.nn import functional

RATES = {"means": 4e-4, "scales": 8e-3, "quats": 4e-3, "opacities": 5e-2, "colours": 2e-2}
START = 8  # times as many steps for the first moment
AT_ONCE = 3  # views in a step
BEND, GRID, BEND_RATE = 40.0, 20, 0.03  # pixels at most; cells from top to bottom
CELL = 0.015  # metres: how finely the space inside all outlines is filled
THINNEST, LARGEST = 0.0012, 0.05  # metres
FAINT = 0.02
STRAY = 3  # pixels outside the outline
FAST, MOST_TIMES = 0.08, 2.0  # metres from one moment to the next that need twice as many steps; times as many at most
GROWS = 7e-5  # how strongly a splat is pulled about before it is split
# How thick the limbs are, in metres, from and to which mark.
LIMBS = [(f"{side}-{a}", f"{side}-{b}", r) for side in ("left", "right") for a, b, r in (
    ("shoulder", "elbow", 0.05), ("elbow", "wrist", 0.04), ("hip", "knee", 0.085), ("knee", "ankle", 0.055), ("ankle", "big-toe-tip", 0.05),
    ("wrist", "middle-third-joint", 0.04), ("shoulder", "hip", 0.1))]
LIMBS += [("left-hip", "right-hip", 0.1), ("left-shoulder", "right-shoulder", 0.08), ("left-ear", "right-ear", 0.1)]


def video(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as opened:
        return np.stack([f.to_ndarray(format="rgb24") for f in opened.decode(video=0)])


def carried(points: torch.Tensor, before: tuple, after: tuple, thick: torch.Tensor) -> torch.Tensor:
    """Moved as the two nearest limbs move, counted from their skin. Limbs are given by where they begin and end."""
    (begin, end), (begin_now, end_now) = before, after
    along = end - begin
    share = (((points[:, None] - begin) * along).sum(2) / (along * along).sum(1).clamp_min(1e-6)).clamp(0, 1)[..., None]
    away = (points[:, None] - begin - share * along).norm(dim=2) / thick
    near, which = away.topk(2, dim=1, largest=False)
    weight = near.clamp_min(0.3) ** -6
    move = (1 - share) * (begin_now - begin) + share * (end_now - end)
    return points + (move.gather(1, which[..., None].expand(-1, -1, 3)) * weight[..., None]).sum(1) / weight.sum(1, keepdim=True)


def seen_at(points: torch.Tensor, views: torch.Tensor, wide: int, high: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The pixel of each point in each view, and whether it is in the picture at all. ``views``: lens times view, 3 by 4."""
    spot = torch.einsum("vij,nj->vni", views, torch.cat([points, torch.ones_like(points[:, :1])], dim=1))
    pixel = (spot[..., :2] / spot[..., 2:].clamp_min(1e-6)).round().long()
    fits = (spot[..., 2] > 0) & (pixel >= 0).all(2) & (pixel[..., 0] < wide) & (pixel[..., 1] < high)
    return torch.stack([pixel[..., 0].clamp(0, wide - 1), pixel[..., 1].clamp(0, high - 1)], dim=2), fits


def beside(points: torch.Tensor, outlines: torch.Tensor, views: torch.Tensor, spare: int = 10) -> torch.Tensor:
    """In how many views each point lies beside the person, with some pixels to spare."""
    wider = functional.max_pool2d(outlines[:, None].float(), 2 * spare + 1, 1, spare)[:, 0] > 0.4
    pixel, fits = seen_at(points, views, wider.shape[2], wider.shape[1])
    return (fits & ~wider[torch.arange(len(views), device=points.device)[:, None], pixel[..., 1], pixel[..., 0]]).sum(0)


def hull(outlines: torch.Tensor, views: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Points that lie inside the person in every view that has them in the picture, which must be most views."""
    solid = functional.max_pool2d(outlines[:, None].float(), 5, 1, 2)[:, 0] > 0.5
    points = torch.cartesian_prod(*(torch.arange(float(a), float(b), CELL, device=outlines.device) for a, b in zip(low, high)))
    seen = torch.zeros(len(points), device=points.device)
    for v in range(len(views)):
        pixel, fits = seen_at(points, views[v : v + 1], solid.shape[2], solid.shape[1])
        fine = (~fits | solid[v][pixel[..., 1], pixel[..., 0]])[0]
        points, seen = points[fine], (seen + fits[0])[fine]
    return points[seen > 0.6 * len(views)]


def likeness(x: torch.Tensor, y: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """SSIM of some pictures: pictures, colours, rows, columns."""
    n, c, high, wide = x.shape
    stack = torch.cat([x, y, x * x, y * y, x * y]).reshape(-1, 1, high, wide)
    soft = functional.conv2d(functional.conv2d(stack, window.view(1, 1, -1, 1), padding=(5, 0)), window.view(1, 1, 1, -1), padding=(0, 5))
    a, b, aa, bb, ab = soft.reshape(5, n, c, high, wide)
    return ((2 * a * b + 1e-4) * (2 * (ab - a * b) + 9e-4) / ((a * a + b * b + 1e-4) * (aa - a * a + bb - b * b + 9e-4))).mean()


class Bend:
    """A small, smooth shift of each view's picture. The first view stays as it is."""

    def __init__(self, views: int, wide: int, high: int) -> None:
        self.size = (high, wide)
        self.still = functional.affine_grid(torch.eye(2, 3, device="cuda")[None], (1, 1, high, wide), align_corners=False)
        self.pixel = torch.tensor([2 / wide, 2 / high], device="cuda")
        self.free = (torch.arange(views, device="cuda") > 0).float()[:, None, None, None]
        self.shift = torch.zeros(views, 2, GRID, max(2, round(GRID * wide / high)), device="cuda")

    def begin(self) -> None:
        """For the next moment: about as before."""
        self.shift = (self.shift * 0.98).detach().requires_grad_()
        self.maker = torch.optim.Adam([self.shift], lr=BEND_RATE)

    def __call__(self, pictures: torch.Tensor, which: list[int]) -> torch.Tensor:
        shift = BEND * torch.tanh(self.shift[which] * self.free[which])
        shift = functional.interpolate(shift, self.size, mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
        return functional.grid_sample(pictures, self.still + shift * self.pixel, padding_mode="border", align_corners=False)

    def cost(self) -> torch.Tensor:
        s = self.shift
        return 1e-3 * (s**2).mean() + 4e-3 * (((s[:, :, 1:] - s[:, :, :-1]) ** 2).mean() + ((s[..., 1:] - s[..., :-1]) ** 2).mean())


def split(splats: dict, maker, pull: torch.Tensor, most: int) -> None:
    """Splats that are pulled about are halved, faint ones go."""
    alive = splats["opacities"].sigmoid() > FAINT
    pull = pull * alive
    many = min(most - int(alive.sum()), int((pull > GROWS).sum()), len(pull) // 3)
    large = torch.zeros_like(alive)
    if many > 0:
        large[pull.topk(many).indices] = True
    new = {k: v.detach()[large].clone() for k, v in splats.items()}
    new["means"] += torch.randn_like(new["means"]) * new["scales"].exp().amax(1, keepdim=True) * 0.6
    new["scales"] -= 0.35
    for group in maker.param_groups:
        name, old = group["name"], group["params"][0]
        state, value = maker.state.pop(old), old.detach().clone()
        if name == "scales":
            value[large] -= 0.35
        fresh = torch.cat([value[alive], new[name]]).requires_grad_()
        maker.state[fresh] = {"step": state["step"], **{k: torch.cat([state[k][alive], torch.zeros_like(new[name])]) for k in ("exp_avg", "exp_avg_sq")}}
        group["params"][0] = splats[name] = fresh


def fit(films: np.ndarray, solid: np.ndarray, views: np.ndarray, lenses: np.ndarray, marks: np.ndarray, names: list[str], steps: int, most: int, seed: int,
        tell) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """``films`` and ``solid`` (0 to 255): views, moments, rows, columns. The splats of all moments, in the axes of the
    views, in which moment each is there, and facts."""
    from gsplat import rasterization

    torch.manual_seed(seed)
    many, moments, high, wide = solid.shape
    films, solid = (torch.from_numpy(v) for v in (films, solid))
    card = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device="cuda")  # noqa: E731
    views, lenses, marks = card(views), card(lenses), card(marks)
    both, everyone = lenses @ views[:, :3], torch.arange(many, device="cuda")
    begins, ends = ([names.index(limb[i]) for limb in LIMBS] for i in (0, 1))
    thick = card([limb[2] for limb in LIMBS])
    window = torch.exp(-((torch.arange(11, device="cuda") - 5.0) ** 2) / 4.5)
    window /= window.sum()
    bend = Bend(many, wide, high)

    def fresh(points, seen, solidity: float, size: float) -> dict:
        n = len(points)
        pixel, _ = seen_at(points, both, wide, high)
        colour = seen[everyone[:, None], :, pixel[..., 1], pixel[..., 0]].mean(0)
        return {"means": points, "scales": torch.full((n, 3), math.log(size), device="cuda"), "quats": functional.normalize(torch.randn(n, 4, device="cuda"), dim=1),
                "opacities": torch.full((n,), solidity, device="cuda"), "colours": torch.logit(colour.clamp(0.03, 0.97))}

    def draw(s: dict, which: list[int]):
        out, there, info = rasterization(s["means"], s["quats"], s["scales"].exp(), s["opacities"].sigmoid(), s["colours"].sigmoid(), views[which], lenses[which], wide, high,
                                         packed=False, near_plane=0.2, far_plane=20)
        return torch.cat([out, there], dim=3).permute(0, 3, 1, 2), info

    kept, close, splats = [], [], None
    for t in range(moments):
        there = solid[:, t].cuda().float() / 255
        seen = films[:, t].cuda().permute(0, 3, 1, 2).float() / 255
        inside = hull(there, both, marks[t].amin(0) - 0.35, marks[t].amax(0) + 0.35)
        inside = inside[torch.randperm(len(inside), device="cuda")]
        jitter = lambda x: x + CELL * (torch.rand_like(x) - 0.5)  # noqa: E731
        first = splats is None
        if first:
            if len(inside) < 1000:
                raise SystemExit("place: the views that were made do not fit together. Try another part of the video, or another seed")
            splats = fresh(jitter(inside[:15000]), seen, -1.0, 0.01)
        else:
            old = splats["means"]
            now = carried(old, (marks[t - 1][begins], marks[t - 1][ends]), (marks[t][begins], marks[t][ends]), thick)
            now = torch.where((beside(now, there, both) > 1)[:, None], old, now)
            fine = beside(now, there, both) <= 1
            splats = {k: v[fine] for k, v in {**splats, "means": now}.items()}
            # Those that seem to have gone with the wrong limb have to prove themselves.
            stray = beside(splats["means"], there, both, STRAY) > 1
            splats["opacities"] = torch.where(stray, splats["opacities"].clamp(max=-2.0), splats["opacities"])
            # What came into sight or moved further than its limb begins anew.
            bare, inside = splats["means"][splats["opacities"].sigmoid() > 0.1], inside[:12000]
            if len(bare):
                inside = inside[torch.cat([torch.cdist(some, bare).amin(1) for some in inside.split(2000)])  > 0.025] if len(inside) else inside
            if len(inside):
                new = fresh(jitter(inside[:3000]), seen, -2.0, 0.008)
                splats = {k: torch.cat([splats[k], new[k]]) for k in splats}
        if not len(splats["means"]):
            raise SystemExit(f"place: the person was lost in moment {t + 1}. Try another part of the video")
        splats = {k: v.detach().clone().requires_grad_() for k, v in splats.items()}
        maker = torch.optim.Adam([{"params": [splats[k]], "lr": rate, "name": k} for k, rate in RATES.items()], eps=1e-15, betas=(0.9, 0.99), fused=True)
        bend.begin()
        truth, there = seen * there[:, None], there[:, None]
        fastest = 0.0 if first else float((marks[t] - marks[t - 1]).norm(dim=1).max())
        turns = steps * START if first else round(steps * min(MOST_TIMES, 1 + fastest / FAST))
        growing = set(range(200, turns * 6 // 10, 200)) if first else {turns // 4}
        pull, looks = torch.zeros(len(splats["means"]), device="cuda"), 0
        for i in range(turns):
            for group in maker.param_groups:
                group["lr"] = RATES[group["name"]] * 0.1 ** (i / turns) * (1.0 if first else 0.7)
            which = torch.randperm(many)[:AT_ONCE].tolist()
            made, info = draw(splats, which)
            info["means2d"].retain_grad()
            made, behind = bend(made, which), torch.rand(1, 3, 1, 1, device="cuda")
            picture, wanted = made[:, :3] + (1 - made[:, 3:]) * behind, truth[which] + (1 - there[which]) * behind
            size = splats["scales"]
            loss = (0.8 * (picture - wanted).abs().mean() + 0.2 * (1 - likeness(picture, wanted, window)) + 0.3 * ((made[:, 3:] - there[which]) ** 2).mean()
                    + 0.02 * functional.relu(size.amax(1) - size.amin(1) - 1.6).mean() + 0.05 * functional.relu(size.amax(1) - math.log(0.03)).mean()
                    + 0.001 * splats["opacities"].sigmoid().mean() + bend.cost())
            loss.backward()
            pull += (info["means2d"].grad * torch.tensor([wide, high], device="cuda") / 2).norm(dim=-1).sum(0)
            looks += len(which)
            for one in (maker, bend.maker):
                one.step()
                one.zero_grad(set_to_none=True)
            with torch.no_grad():
                splats["scales"].clamp_(math.log(THINNEST), math.log(LARGEST))
                if i in growing:
                    split(splats, maker, pull / looks, most)
                    pull, looks = torch.zeros(len(splats["means"]), device="cuda"), 0
        with torch.no_grad():
            fine = (splats["opacities"].sigmoid() > FAINT) & (beside(splats["means"], there[:, 0], both) <= 2)
            fine &= torch.isfinite(torch.cat([v.reshape(len(fine), -1) for v in splats.values()], dim=1)).all(dim=1)
            splats = {k: v.detach()[fine] for k, v in splats.items()}
            kept.append({k: v.cpu().numpy() for k, v in splats.items()})
            if t % 10 == 0:
                made = bend(draw(splats, list(range(many)))[0], list(range(many)))
                wrong = ((made[:, :3] - truth) ** 2).mean(dim=1, keepdim=True)
                close.append(-10 * math.log10(max(float(wrong[there > 0.5].mean()), 1e-10)))
        tell("fit", (t + 1) / moments, f"Fitting splats to the views: moment {t + 1} of {moments}")
    out = {k: np.concatenate([one[k] for one in kept]) for k in kept[0]}
    out["sh0"] = ((1 / (1 + np.exp(-out.pop("colours"))) - 0.5) / SH0)[:, None]
    frame = np.repeat(np.arange(moments, dtype=np.int32), [len(one["means"]) for one in kept])
    return out, frame, {"psnr": round(float(np.mean(close)), 1), "moving": round(len(frame) / moments), "gpu_mib": torch.cuda.max_memory_reserved() // 2**20}
