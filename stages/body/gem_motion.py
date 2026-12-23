"""Reads how a person moves from a video, with NVIDIA's GEM-X. Started by the drive stage in a process of its own, so
that the graphics memory is free again when it ends.

    gem_motion.py <folder with the frames, 30 a second> <still|moving: the camera> <out.npz>

The file is like the ones of kimodo_motion.py (world, at, rest, sole), and has the fingers too: `fingers` and
`fingers_rest`, fifteen joints for each hand in SMPL-X's order. GEM-X reads and writes the same skeleton, SOMA, as Kimodo.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE, WEIGHTS = HERE / "vendor" / "gem-x", HERE.parent.parent / "models" / "body" / "GEM-X"
sys.path[:0] = [str(CODE), str(HERE)]
from kimodo_motion import JOINTS, SOLE  # noqa: E402

FINGERS = [f"{side}Hand{finger}{k}" for side in ("Left", "Right") for finger in ("Index", "Middle", "Pinky", "Ring", "Thumb") for k in (1, 2, 3)]
FILES = {"pose": "pose.safetensors", "observations": "points.safetensors", "detector": "people.onnx", "motion": "motion.safetensors"}


class Frames:
    """The pictures of a folder, as GEM-X asks for them: one at a time, or a list for a slice."""

    def __init__(self, folder: Path) -> None:
        self.files = sorted(folder.glob("frame_*.png"))
        self.path, self.frame_count = str(folder), len(self.files)
        self.height, self.width = self[0].shape[:2]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image

        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        with Image.open(self.files[i]) as picture:
            return np.array(picture.convert("RGB"))


def tell(share: float, message: str) -> None:
    print(json.dumps({"share": share, "message": message}), flush=True)


def read_safely() -> None:
    """GEM-X opens its weights with torch.load. Here they are safetensors, and nothing else is opened."""
    from safetensors.torch import load_file

    def load(path, *_, **__):
        if Path(path).suffix != ".safetensors":
            raise SystemExit(f"{path} is not a file this studio opens")
        return {"state_dict": load_file(path)}

    torch.load = load


def main() -> None:
    frames, camera, out = Frames(Path(sys.argv[1])), sys.argv[2], Path(sys.argv[3])
    read_safely()
    from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
    from gem.inference.body_video import build_body_conditions, load_body_video_config
    from gem.inference.motion import load_predictor, run_motion
    from gem.motion.postprocess.api import SomaContactPostprocessor

    config = load_body_video_config(CODE / "docs" / "configs" / "body_video_native77.yaml")
    for part, file in FILES.items():
        config[part]["checkpoint"] = str(WEIGHTS / file)
    config["motion"]["stats"] = str(WEIGHTS / "motion_stats_raw.npz")
    config["camera"]["mode"] = {"still": "static", "moving": "background"}[camera]
    steps = {"Detecting": (0.05, "Finding the person"), "Extracting native77": (0.25, "Reading the joints"),
             "Estimating camera": (0.45, "Following the camera"), "Extracting frozen": (0.5, "Reading the poses")}

    def progress(message: str) -> None:
        for start, step in steps.items():
            if message.startswith(start):
                tell(*step)

    given, tracks, _ = build_body_conditions(frames, config, device="cuda", progress=progress)
    tell(0.9, "Putting the movement together")
    result = run_motion(load_predictor(config["motion"]["checkpoint"], config["motion"], stats_path=config["motion"]["stats"], device="cuda"), given, device="cuda")
    body = SomaFixedGs1BodyAdapter(SomaRuntimeConfig(data_root=WEIGHTS / "soma", device="cuda", lod="xlo", mode="warp", apply_correctives=False,
                                                     enable_procedural_transforms=True, procedural_reference="runtime"))
    fixed = SomaContactPostprocessor(None, device="cuda", body_model=body)(result["pred_soma_params_incam"], result["pred_soma_params_global"], result["static_conf_logits"])
    params = {k: v.cuda() for k, v in fixed["pred_soma_params_global"].items()}
    with torch.inference_mode():
        moved = body(**params, return_joints_only=True)
        still = body(**{**params, "global_orient": params["global_orient"][:, :1] * 0, "body_pose": params["body_pose"][:, :1] * 0, "transl": params["transl"][:, :1] * 0,
                        "identity_coeffs": params["identity_coeffs"].mean(1, keepdim=True), "scale_params": params["scale_params"].mean(1, keepdim=True)}, return_joints_only=True)
    names = [str(n) for n in body.runtime._public_joint_names if str(n) != "Root"]
    turns, at = moved["transforms"][0].double().cpu().numpy(), moved["joints"][0].double().cpu().numpy()
    first, rest = still["transforms"][0, 0].double().cpu().numpy(), still["joints"][0, 0].double().cpu().numpy()
    turns, first = turns[:, -len(names):, :3, :3], first[-len(names):, :3, :3]  # without the virtual root
    world = turns @ np.swapaxes(first, -1, -2)
    body_joints, fingers = [names.index(n) for n in JOINTS], [names.index(n) for n in FINGERS]
    np.savez(out, world=world[:, body_joints], at=at[:, body_joints], rest=rest[body_joints], sole=rest[:, 1].min() - SOLE,
             fingers=world[:, fingers], fingers_rest=rest[fingers], boxes=np.asarray(tracks.boxes_xyxy))
    print(json.dumps({"peak_mib": round(torch.cuda.max_memory_reserved() / 2**20), "slide": fixed["postprocessing"]["postprocessed"]["median_contact_foot_speed_m_per_s"]}), flush=True)


if __name__ == "__main__":
    main()
