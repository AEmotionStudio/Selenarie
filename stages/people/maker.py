"""LHM++: one to eight cut-out pictures of a person -> a splat of that person, standing. Started by stages/splat/run.py.

    .venv/bin/python maker.py <out.ply> <relaxed|apart> <picture.png> ...

Beside the splat it writes <out>.skeleton.npz, for stages/motion: the joints the splat hangs on and how much each counts.

Runs in an environment of its own, offline, and opens no pickle file (see safefiles.py). LHM++'s code prints a lot;
the lines meant for the caller start with "@@" and are JSON.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CODE = HERE / "vendor" / "LHM-plusplus"
WEIGHTS = HERE.parent.parent / "models" / "people" / "LHMPP-700M-PixelShuffle"
# Turns at the hips and shoulders in radians, away from standing straight with the arms held out sideways. With the
# legs apart, as LHM++ itself writes its splats, a long dress is torn into two trouser legs.
STANCES = {"relaxed": (0.0, 0.9), "apart": (0.26, 0.52)}
HIPS, SHOULDERS = (0, 1), (15, 16)  # left and right in SMPL-X's list of 21 joints


def tell(**facts) -> None:
    print("@@" + json.dumps(facts), flush=True)


def load():
    """LHM++ on the graphics card, with its export script and its configuration."""
    os.chdir(CODE)  # it finds its files from here
    sys.path[:0] = [str(CODE), str(HERE / "stand-ins"), str(HERE)]
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", APP_ENABLED="1", APP_TYPE="infer.human_lrm_a4o",
                      APP_MODEL_NAME=WEIGHTS.name, NUMBA_THREADING_LAYER="omp")
    import safefiles

    spec = importlib.util.spec_from_file_location("to_gs_ply", CODE / "scripts" / "inference" / "to_gs_ply.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    safefiles.guard()
    from accelerate import PartialState
    from core.models.encoders.dinov2_wrapper import Dinov2Wrapper
    from omegaconf import OmegaConf

    PartialState()
    build = Dinov2Wrapper._build_dinov2
    # The picture reader is part of LHM++'s weights; its code would download it once more.
    Dinov2Wrapper._build_dinov2 = staticmethod(lambda name, modulation_dim=None, pretrained=True: build(name, modulation_dim=modulation_dim, pretrained=False))
    model = script.build_app_model(SimpleNamespace(model_name=str(WEIGHTS)))
    model.eval()
    model.cuda()
    return model, script, OmegaConf.load(CODE / "configs" / "train" / "LHMPP-pixelshuffle.yaml")


def watched(model) -> dict:
    """Notes what LHM++ knows of the skeleton whenever it poses a person: the joints of its T-pose, and every splat's weights."""
    skinning, seen = model.renderer.smplx_model, {}
    joints_of, points_of = skinning.get_transform_mat_joint, skinning.get_transform_mat_vertex

    def of_joints(neutral, joints, pose):
        if neutral is None:  # from the T-pose, and not the way back to it
            seen["joints"] = joints[0]
        return joints_of(neutral, joints, pose)

    def of_points(moves, points, fixed):
        weights = skinning.query_voxel_skinning_weights(points.view(1, -1, 3)).view(len(moves), -1, moves.shape[1])[0]
        seen["weights"] = weights.where(~fixed[0][:, None], skinning.skinning_weight)
        return points_of(moves, points, fixed)

    skinning.get_transform_mat_joint, skinning.get_transform_mat_vertex = of_joints, of_points
    return seen


def write_skeleton(out: Path, model, seen: dict, pose: dict) -> None:
    import numpy as np

    weights = seen["weights"].float().cpu().numpy()
    order = np.argsort(-weights, axis=1)[:, :4]  # as many as the viewer takes
    best = np.clip(np.take_along_axis(weights, order, 1), 0, None)
    best = np.round(best / best.sum(1, keepdims=True) * 255).astype(np.int64)
    best[:, 0] += 255 - best.sum(1)
    stance = np.zeros((len(seen["joints"]), 3), np.float32)
    stance[1:22] = pose["body_pose"].reshape(-1, 21, 3)[0].cpu().numpy()
    np.savez_compressed(out, joints=seen["joints"].float().cpu().numpy(), parents=model.renderer.smplx_model.smplx_layer.parents.cpu().numpy(),
                        stance=stance, nodes=order.astype(np.uint8), shares=best.astype(np.uint8))


def main() -> None:
    out, stance, *pictures = sys.argv[1:]
    out, pictures = Path(out).resolve(), [Path(p).resolve() for p in pictures]
    hip, shoulder = STANCES[stance]
    tell(step="load", fraction=0.05, message="Loading LHM++")
    import numpy as np
    import torch
    from PIL import Image

    model, script, config = load()
    tell(step="make", fraction=0.6, message="Making the person" if len(pictures) == 1 else f"Making the person from {len(pictures)} photos")
    seen = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in pictures])
    seen = torch.from_numpy(seen / 255.0).permute(0, 3, 1, 2).float().cuda()
    moment = script._build_synthetic_motion_seq(config)
    pose = moment["smplx_params"]["body_pose"]
    for joints, turn in ((HIPS, hip), (SHOULDERS, -shoulder)):
        pose[..., joints[0], 2], pose[..., joints[1], 2] = turn, -turn
    skeleton = watched(model)
    script.run_tpose_export(model, seen, moment, "cuda", str(out), export_animation_pose=True)
    write_skeleton(out.with_suffix(".skeleton.npz"), model, skeleton, moment["smplx_params"])
    tell(step="made", fraction=0.95, message="Placing the splat", gpu_mib=torch.cuda.max_memory_reserved() // 2**20)


if __name__ == "__main__":
    main()
