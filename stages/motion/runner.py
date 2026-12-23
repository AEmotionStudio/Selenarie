"""ActionMeshV2 on a 12 GB card: reads from a video how a splat moves, and makes a new splat for every frame.

Its own pipeline keeps all models at hand. Here each is loaded, used and dropped before the next, so what
has to fit is the largest one alone. The code and the weights come from scripts/setup-motion.sh and are under
the FAIR Noncommercial Research License, which covers the results too.

Everything outside this file is in the axes of the splat file given, with y up.
"""

from __future__ import annotations

import gc
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
CODE = Path(__file__).resolve().parent / "vendor" / "actionmeshv2"
WEIGHTS = ROOT / "models" / "motion"
CLAIM = 8000  # MiB
AT_ONCE = 4  # splats made at a time; 16, as in the original, need more than a 12 GB card has
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # nothing is downloaded during a job
sys.path[:0] = [str(CODE), str(CODE / "third_party" / "TripoSG")]

import torch  # noqa: E402
from actionmeshv2 import pipeline as am  # noqa: E402
from actionmeshv2.representations.gaussians.gaussians import save_ply  # noqa: E402
from actionmeshv2.representations.gaussians.representation import GaussiansRepresentation  # noqa: E402
from actionmeshv2.video import load_frames, preprocess_frames  # noqa: E402

Tell = Callable[[float, str], None]


class Lean(GaussiansRepresentation):
    """Has only the model that is working on the card."""

    identity_models = ()

    def sample_surface(self, *given):
        with self._on_device(self.dinov3, self.flux2_encoder):
            return super().sample_surface(*given)

    def encode(self, *given):
        with self._on_device(self.encoder):
            found = super().encode(*given)
        self.decoupler.to(self.device)
        return found


class Runner:
    def __init__(self, tell: Tell) -> None:
        torch.set_grad_enabled(False)
        self.tell = tell
        self.claim()
        self.model = am.ActionMeshV2.__new__(am.ActionMeshV2)  # its own start loads everything at once
        self.model.device, self.model.verbose = torch.device("cuda"), False
        self.model.config = am.ActionMeshV2Config(low_vram=True)
        self.model.weights_dir, self.model.dinov2_dir = str(WEIGHTS / "ActionMeshV2"), str(WEIGHTS / "dinov2-large")
        self.model._motion_model = self.model._video_encoder = None
        torch.backends.cuda.matmul.allow_tf32 = self.model.config.tf32

    @staticmethod
    def claim() -> None:
        """Take the memory now and keep it. Another program may otherwise fill the card between two models."""
        torch.cuda.empty_cache = lambda: None
        try:
            torch.empty(CLAIM << 20, dtype=torch.uint8, device="cuda")
        except torch.OutOfMemoryError:
            raise SystemExit("motion: another program is using the graphics card. Close it and run this stage again.") from None
        torch.cuda.reset_peak_memory_stats()  # what is measured later is what the models use

    @staticmethod
    def drop() -> None:
        gc.collect()

    def _representation(self) -> Lean:
        config = self.model.config
        return Lean(self.model.weights_dir, str(WEIGHTS / "TripoSplat"), self.model.device, config.gaussians, config.dtype, False, True)

    def follow(self, asset: Path, frames: Path, seed: int) -> dict[str, np.ndarray]:
        """How the nodes of the splat move, not smoothed, and what the splat is made of (``identity``)."""
        model, tell = self.model, self.tell
        pictures = preprocess_frames(load_frames(str(frames)), lambda frame: frame)
        config = model.config
        config.seed = seed
        model.sampler = am.FlowSampler(config.num_steps, config.shift, config.guidance_scale)

        tell(0.03, "Loading the models that look at the splat")
        model.representation = self._representation()
        reference = model.representation.load(str(asset))
        tell(0.10, "Looking at the splat from all sides")
        _, nodes, identity = model._factorize(reference)
        model_from_asset = reference.model_from_asset
        model.representation = reference = None
        self.drop()

        tell(0.30, "Watching the video")
        from transformers import BitImageProcessor, Dinov2Model

        model._video_encoder = (Dinov2Model.from_pretrained(model.dinov2_dir, dtype=torch.float32).eval(), BitImageProcessor.from_pretrained(model.dinov2_dir))
        features = model._encode_video(pictures)
        model._video_encoder = None
        self.drop()

        tell(0.36, "Loading the motion model")
        model.representation = type("Named", (), {"name": "gaussians"})
        model._motion_model = am.MotionDiffusionModel.load(os.path.join(model.weights_dir, "motion_diffusion_model"), model.device)
        steps, done, velocity_of = config.num_steps * len(am._window_slices(len(pictures), config.window_size)), 0, model._velocity_model

        def counted(*given):
            velocity = velocity_of(*given)

            def step(*x):
                nonlocal done
                tell(0.42 + 0.56 * done / steps, f"Following the movement: step {done + 1} of {steps}")
                done += 1
                return velocity(*x)

            return step

        model._velocity_model, config.low_vram = counted, False
        try:
            positions, rotations = model._generate_poses(features, identity, nodes)
        finally:
            model._velocity_model, config.low_vram = velocity_of, True
        model._motion_model = model.representation = None
        self.drop()
        return {
            "positions": am.transform_points(positions.double().cpu(), torch.linalg.inv(model_from_asset)).numpy(),
            "rotations": rotations.double().cpu().numpy(),
            "identity": identity.float().cpu().numpy(),
            "model_from_asset": model_from_asset.double().cpu().numpy(),
        }

    def remake(self, identity: np.ndarray, model_from_asset: np.ndarray, positions: np.ndarray, rotations: np.ndarray, folder: Path) -> Iterator[Path]:
        """A new splat for every pose, as PLY files with y up, one after the other. ``model_from_asset`` may turn, for a splat that was turned since."""
        self.tell(0.0, "Loading the model that makes splats")
        whole = self._representation()
        whole.decoupler = whole.encoder = whole.dinov3 = whole.flux2_encoder = None
        self.drop()
        to_model = torch.from_numpy(model_from_asset)
        turn = (to_model[:3, :3] / to_model[:3, 0].norm()).numpy()
        places = am.transform_points(torch.from_numpy(positions), to_model).float().cuda()
        turns = torch.from_numpy(turn @ rotations @ turn.T).float().cuda()
        whom, back, out = torch.from_numpy(identity).cuda(), torch.linalg.inv(to_model), 0
        folder.mkdir(exist_ok=True)
        with whole._on_device(*whole.coupling_models):
            for start in range(0, len(places), AT_ONCE):
                part = slice(start, start + AT_ONCE)
                self.tell(0.05 + 0.95 * out / len(places), f"Making new splats: {out + 1} of {len(places)}")
                for made in whole.couple(whom, places[part], turns[part], back):
                    file = folder / f"{out:04d}.ply"
                    save_ply(made, str(file))
                    out += 1
                    yield file

    @staticmethod
    def peak_mib() -> int:
        return torch.cuda.max_memory_allocated() >> 20
