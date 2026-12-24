"""Twelve videos all around a person, made up from the one that was filmed, with 4DAnyone. Started by filmed.py in a
process of its own, so that the graphics memory is free again when it ends.

    filmed_views.py <folder> <seed>

The folder holds film.mkv, solid.npy (how solid the person is in each picture) and marks.npz (stages/body/marks.py, for
this size of the film). It gets view_00.mp4 to view_11.mp4, the first from the front, and cameras.json.

4DAnyone was made for cards with twice the memory of this one. Here only one of its thirty blocks is on the card at a
time, and each looks at the views in turns where it does not have to see them together; the sums stay the same. A small
decoder (TAEHV) turns its results into pictures.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # pieces of many sizes would leave holes

import numpy as np  # noqa: E402
import torch  # noqa: E402

STAGE_DIR = Path(__file__).resolve().parent
CODE, SMALL = STAGE_DIR / "vendor/4DAnyone", STAGE_DIR / "vendor/taehv"
WEIGHTS = STAGE_DIR.parents[1] / "models/place/4danyone"
VIEWS = 12
TOGETHER = 6  # moments looked at together when the views are compared
CUT = 24  # moments of a stick figure's film that are read at once
sys.path[:0] = [str(CODE), str(SMALL)]


def tell(share: float, message: str) -> None:
    print(json.dumps({"share": round(share, 4), "message": message}), flush=True)


# ---- the network, a block at a time ----


def block_forward(self, x, context, times, own_places, all_places, shape):
    """What the block's own forward does, with less in memory at once."""
    from einops import rearrange

    from fdanyone.vendor.diffsynth.models.wan_video_dit import modulate

    views, moments, high, wide = shape
    alone = (self.modulation.to(times) + times).chunk(6, dim=1)
    joint = (self.modulation_mvs.to(times) + times[:, :3]).chunk(3, dim=1)
    each = [slice(v, v + 1) for v in range(views)]
    for v in each:
        x[v].add_(self.self_attn(modulate(self.norm1(x[v]), alone[0][v], alone[1][v]).to(x.dtype), own_places).mul_(alone[2][v]))
    apart = x.view(views, moments, high * wide, -1)
    for t in range(0, moments, TOGETHER):
        part = apart[:, t : t + TOGETHER]
        seen = modulate(self.norm1_mvs(part), joint[0][:, None], joint[1][:, None]).to(x.dtype)
        seen = self.self_attn_mvs(rearrange(seen, "v t s c -> t (v s) c"), all_places)
        part.add_(rearrange(seen, "t (v s) c -> v t s c", v=views).mul_(joint[2][:, None]))
    for v in each:
        x[v].add_(self.cross_attn(self.norm3(x[v]).to(x.dtype), context))
        x[v].add_(self._feed_forward(modulate(self.norm2(x[v]), alone[3][v], alone[4][v]).to(x.dtype)).mul_(alone[5][v]))
    return x


class Blocks(torch.nn.Module):
    """Stands in for the list of blocks: reads the next one from disk while the card works on this one."""

    def __init__(self, path: Path, done) -> None:
        from safetensors import safe_open

        from fdanyone.vendor.diffsynth.models import wan_video_dit

        super().__init__()
        self.count, self.done = wan_video_dit.NUM_LAYERS, done
        self.file, self.reader = safe_open(str(path), "pt"), ThreadPoolExecutor(1)
        with torch.device("meta"):
            self.block = wan_video_dit.DiTBlock(attention_backend="sdpa")
        self.names = [name for name, _ in self.block.named_parameters()]
        self.waiting: list = [None, None]

    def read(self, i: int) -> dict:
        got = {name: self.file.get_tensor(f"blocks.{i}.{name}") for name in self.names}
        if self.waiting[i % 2] is None:
            self.waiting[i % 2] = {name: torch.empty_like(v).pin_memory() for name, v in got.items()}
        for name, v in got.items():
            self.waiting[i % 2][name].copy_(v)
        return self.waiting[i % 2]

    def __iter__(self):
        coming = self.reader.submit(self.read, 0)
        for i in range(self.count):
            here = {name: v.to("cuda", non_blocking=True) for name, v in coming.result().items()}
            torch.cuda.synchronize()
            if i + 1 < self.count:
                coming = self.reader.submit(self.read, i + 1)
            yield lambda *given, here=here: torch.func.functional_call(self.block, here, given)
            del here
            self.done()


def network(path: Path, profile, done):
    """4DAnyone's denoiser, of which only what is no block is kept in memory."""
    from safetensors import safe_open

    from fdanyone.model import loader
    from fdanyone.vendor.diffsynth.models import wan_video_dit as dit
    from fdanyone.vendor.diffsynth.schedulers.flow_match import FlowMatchScheduler

    dit.DiTBlock.forward = block_forward
    count, dit.NUM_LAYERS = dit.NUM_LAYERS, 0
    try:
        with torch.device("meta"):
            model = dit.FourDAnyoneDiT(attention_backend="sdpa")
    finally:
        dit.NUM_LAYERS = count
    with safe_open(str(path), "pt") as file:
        loader._strict_assign(model, {k: file.get_tensor(k) for k in file.keys() if not k.startswith(("blocks.", "pose_encoder."))}, "dit")
    model.freqs = dit.precompute_freqs_cis_3d(dit.MODEL_DIM // dit.NUM_HEADS)
    model.eval().requires_grad_(False)
    model.blocks = Blocks(path, done)
    steps = FlowMatchScheduler(shift=profile.scheduler_shift, sigma_min=0.0, extra_one_step=True)
    steps.set_timesteps(profile.num_inference_steps, denoising_strength=profile.denoising_strength)
    made = loader.Denoiser(model=model, scheduler=steps, dtype=torch.bfloat16)
    made.prepare_on_device = lambda device: [part.to(device) for name, part in model.named_children() if name != "blocks"]
    return made


# ---- what goes in ----


def in_pieces(layers, x: torch.Tensor, cut: int = CUT) -> torch.Tensor:
    """``layers`` along the time of x (batch, channels, time, ...), a piece at a time. For layers that keep the length
    and look one moment back and one ahead each, with nothing before the first and after the last. Exact."""
    reach = sum(isinstance(layer, torch.nn.Conv3d) for layer in layers)
    out = []
    for start in range(0, x.shape[2], cut):
        first, last = max(0, start - reach), min(x.shape[2], start + cut + reach)
        piece = x[:, :, first:last].clone()  # the layers change what they are given
        for layer in layers:
            piece = layer(piece)
        out.append(piece[:, :, start - first : start - first + min(cut, x.shape[2] - start)].clone())
    return torch.cat(out, dim=2)


def read_figures(self, x: torch.Tensor) -> torch.Tensor:
    """The forward of what reads the stick figures: one at a time, and its first, large layers in pieces. An empty film,
    of which every batch has some, is read once."""
    long = next(i for i, layer in enumerate(self.conv_layers) if getattr(layer, "stride", (1,))[0] > 1)
    out = []
    for one in x:
        empty = bool((one == -1).all())
        made = getattr(self, "empty", None) if empty else None
        if made is None:
            small = in_pieces(self.conv_layers[:long], one[None])
            for layer in self.conv_layers[long:]:
                small = layer(small)
            made = self.final_proj(small) * self.scale
        if empty:
            self.empty = made
        out.append(made)
    return torch.cat(out)


def figures(work: Path):
    """Stick figures of the person seen from every camera, and the cameras, which stand around where they move."""
    from fdanyone import views
    from fdanyone.skeleton import pipeline
    from fdanyone.skeleton.keypoints import KEYPOINT_NAMES
    from fdanyone.video import decode_canonical_clip

    solid = np.load(work / "solid.npy")
    with np.load(work / "marks.npz") as file:
        names = list(file["names"])
        order = [names.index(name) for name in KEYPOINT_NAMES]
        world, before = file["marks"][:, order], file["before"][:, order]
        lens, found = torch.from_numpy(file["lens"]).float(), torch.from_numpy(file["found"]).float()
    body = np.zeros((len(world), 18, 3), dtype=np.float32)  # only hips and shoulders are asked for: which way it faces
    for i, name in ((1, "left-hip"), (2, "right-hip"), (16, "left-shoulder"), (17, "right-shoulder")):
        body[:, i] = world[:, KEYPOINT_NAMES.index(name)]
    large = [i for i, name in enumerate(KEYPOINT_NAMES) if "tip" not in name and "joint" not in name]
    # Its own way to these is GVHMR with the body SMPL-X; GEM-X knows the same.
    pipeline.validate_gvhmr = lambda root: (Path(root), "")
    pipeline.predict_foreground_masks = lambda *_, **__: solid
    pipeline._body_geometry = lambda *_, **__: pipeline._BodyGeometry(world[:, large], body, world, before, np.eye(4), {})
    motion = SimpleNamespace(K_fullimg=lens, observed_keypoints_2d=found, num_frames=len(world), motion_world="y up, on the floor")
    return pipeline.build_skeleton_conditioning(
        motion=motion, clip=decode_canonical_clip(work / "film.mkv", num_frames=len(world), fps="24"), regressor_path="", foreground_model_path="", gvhmr_root="",
        output_dir=work / "figures", device="cuda:0", view_plan=views.resolve_view_plan(views_per_layer=VIEWS))


def film_reader(path: Path, devices: tuple[str, ...]):
    """The half of Wan's coder that turns a film into numbers."""
    from safetensors.torch import load_file

    from fdanyone.model import loader, vae
    from fdanyone.vendor.diffsynth.models.wan_video_vae import WanVideoVAE38

    with torch.device("meta"):
        coder = WanVideoVAE38()
    coder.model.decoder = coder.model.conv2 = torch.nn.Identity()  # the other half
    loader._strict_assign(coder, load_file(path), "Wan2.2 VAE")
    coder.materialize_normalization(device="cpu")
    return vae.VaeExecutor(coder.to(dtype=torch.bfloat16).eval().requires_grad_(False), devices)


def pictures(self, numbers: torch.Tensor, root: Path, rate) -> tuple[Path, ...]:
    """The finished views, one after the other."""
    from fdanyone.video import write_video
    from safetensors.torch import load_file
    from taehv import TAEHV

    decoder = TAEHV(None, arch_name="taew2_2")
    decoder.load_state_dict(decoder.patch_tgrow_layers(load_file(WEIGHTS / "pictures.safetensors")))
    decoder = decoder.to("cuda", torch.float16)
    out = []
    for i, view in enumerate(numbers):
        with torch.inference_mode():
            made = decoder.decode_video(view.transpose(0, 1)[None].to("cuda", torch.float16), parallel=False, show_progress_bar=False)[0]
            made = (made.float() * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        out.append(write_video(iter(made), root.parent.parent / f"view_{i:02d}.mp4", rate, crf=12, preset="fast"))
        tell(0.97 + 0.03 * (i + 1) / len(numbers), "Turning the views into pictures")
    return tuple(out)


def main() -> None:
    work, seed = Path(sys.argv[1]).resolve(), int(sys.argv[2])
    from fdanyone.assets import BaseAssets
    from fdanyone.config import INFERENCE, RANK64_DELTA4
    from fdanyone.model import conditioning, inference, vae
    from fdanyone.vendor.diffsynth.models.wan_video_pose_encoder import PoseEncoder

    tell(0.0, "Drawing stick figures of the person from all sides")
    given = figures(work)
    tell(0.04, "Reading the stick figures")

    # Four rounds for six views that serve as examples, then four for each half of the twelve.
    count, most, lock = [0], 30 * RANK64_DELTA4.num_inference_steps * (1 + VIEWS // 6), threading.Lock()

    def done() -> None:
        with lock:
            count[0] += 1
        if count[0] % 5 == 0:
            tell(0.09 + 0.88 * count[0] / most, "Making up the views from all sides")

    plan = conditioning.plan_pose_encoding

    def one_at_a_time(**sizes):
        conditioning.POSE_ENCODER_BATCH_LIMIT = sizes["packed_views"] + 1
        return plan(**sizes)

    conditioning.plan_pose_encoding, PoseEncoder.forward = one_at_a_time, read_figures
    for key, value in {"vae_tile_size": (32, 44), "vae_tile_stride": (24, 44), "tiled_vae": True}.items():
        object.__setattr__(INFERENCE, key, value)  # the settings are frozen
    inference.load_denoiser = lambda **asked: network(asked["checkpoint_path"], asked["profile"], done)
    vae.VaeExecutor.load, vae.VaeExecutor.publish_targets = staticmethod(film_reader), pictures
    made = inference.generate_views(conditioning=given, checkpoint_path=WEIGHTS / "network.safetensors", turbo_lora_path=None, denoising_profile=RANK64_DELTA4, attention_backend="sdpa",
                                    assets=BaseAssets(WEIGHTS / "film.safetensors", WEIGHTS / "words.safetensors"), output_dir=work / "made", devices=("cuda:0",), seed=seed)
    (work / "figures" / "cameras.json").replace(work / "cameras.json")
    print(json.dumps({"peak_mib": round(made.peak_vram_reserved_bytes / 2**20)}), flush=True)
    print({k: round(v) for k, v in made.elapsed_seconds.items()}, made.stage_peak_vram_bytes, file=sys.stderr)


if __name__ == "__main__":
    main()
