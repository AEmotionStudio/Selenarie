"""SAM 3D Objects: one photo and the outline of what is meant -> a splat. Started by stages/splat/run.py.

    .venv/bin/python maker.py <out.ply> <seed> <photo.png>

The photo is whole; its alpha is the outline. Runs in an environment of its own, offline, with Meta's code and settings.
Meta loads all parts at once and asks for 32 GB; here only the part that works is on the graphics card, which takes 5.
The lines meant for the caller start with "@@" and are JSON.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

HERE = Path(__file__).resolve().parent
CODE = HERE / "vendor"
WEIGHTS = HERE.parent.parent / "models" / "sam3d"
# Imported by Meta's code, but only used for training, meshes, previews and placing several objects.
UNUSED = ("open3d", "xatlas", "pyvista", "igraph", "pymeshfix", "seaborn", "plotly", "plotly.graph_objects", "imageio", "gsplat", "nvdiffrast",
          "nvdiffrast.torch", "matplotlib", "matplotlib.pyplot", "kaolin", "diffoctreerast", "lightning", "lightning.pytorch", "trimesh",
          "pytorch3d._C", "pytorch3d.structures", "pytorch3d.renderer.mesh", "pytorch3d.renderer.mesh.textures", "pytorch3d.vis", "pytorch3d.vis.plotly_vis",
          "sam3d_objects.model.io", "sam3d_objects.pipeline.layout_post_optimization_utils", *(f"sam3d_objects.model.backbone.tdfy_dit.{name}" for name in (
              "representations.mesh", "renderers", "utils.postprocessing_utils", "utils.render_utils")))
# From the file of Microsoft's MoGe, which Meta uses for the depth.
DEPTH = {"encoder": "dinov2_vitl14", "remap_output": "exp", "output_mask": True, "split_head": True, "intermediate_layers": 4, "dim_upsample": [256, 128, 64],
         "dim_times_res_block_hidden": 2, "num_res_blocks": 2, "trained_area_range": [250000, 500000], "last_conv_channels": 32, "last_conv_size": 1}
STEPS, SHAPE_GUIDANCE, SHAPE_RESCALE = 25, 7, 3  # what Meta's code uses where its settings file is silent


def tell(**facts) -> None:
    print("@@" + json.dumps(facts), flush=True)


def prepare() -> None:
    os.environ.update(LIDRA_SKIP_INIT="1", SPCONV_ALGO="native", ATTN_BACKEND="sdpa", SPARSE_ATTN_BACKEND="xformers", HF_HUB_OFFLINE="1")
    sys.path[:0] = [str(CODE / name) for name in ("sam-3d-objects", "MoGe", "pytorch3d", "utils3d")]
    for name in UNUSED:
        sys.modules[name] = MagicMock()
    import pytorch3d

    # The package without its __init__, which wants the compiled renderer.
    renderer = types.ModuleType("pytorch3d.renderer")
    renderer.__path__ = [str(CODE / "pytorch3d" / "pytorch3d" / "renderer")]
    sys.modules["pytorch3d.renderer"] = pytorch3d.renderer = renderer
    from pytorch3d.renderer import cameras

    renderer.look_at_view_transform = cameras.look_at_view_transform
    import torch
    from moge.model.dinov2.hub import backbones

    # Meta fetches DINOv2 from the internet; MoGe brings the same code.
    torch.hub.load = lambda repo_or_dir, model, source=None, verbose=None, **more: getattr(backbones, model)(pretrained=False, **more)


def fill(model, name: str):
    """The weights go to the card one by one. DINOv2 is in the model up to twice and on disk once."""
    import torch
    from safetensors import safe_open

    want = model.state_dict()
    with safe_open(WEIGHTS / f"{name}.safetensors", "pt") as own, safe_open(WEIGHTS / "dinov2.safetensors", "pt") as eye, torch.no_grad():
        have, common = set(own.keys()), set(eye.keys())
        for key, value in want.items():
            shared = key.split(".backbone.", 1)[-1]
            if key in have:
                value.copy_(own.get_tensor(key))
            elif key.startswith("module_list.") and shared in common:
                value.copy_(eye.get_tensor(shared))
            else:
                raise SystemExit(f"{name}.safetensors lacks weights, such as {key}")
    return model.eval().requires_grad_(False)


class Maker:
    def __init__(self) -> None:
        import torch
        from loguru import logger
        from omegaconf import OmegaConf
        from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap
        from sam3d_objects.pipeline.inference_utils import get_pose_decoder

        logger.remove()
        logger.add(sys.stdout, level="WARNING")
        self.read = lambda name: OmegaConf.load(WEIGHTS / f"{name}.yaml")
        self.settings = settings = self.read("pipeline")
        self.device = torch.device("cuda")
        self.pipe = pipe = InferencePipelinePointMap.__new__(InferencePipelinePointMap)
        pipe.device, pipe.dtype, pipe.shape_model_dtype = self.device, torch.float16, torch.float16
        pipe.models, pipe.clip_pointmap_beyond_scale = {}, None
        pipe.ss_condition_input_mapping = pipe.slat_condition_input_mapping = []
        pipe.downsample_ss_dist = settings.downsample_ss_dist
        pipe.ss_cfg_strength, pipe.ss_cfg_strength_pm, pipe.slat_cfg_strength = SHAPE_GUIDANCE, 0.0, settings.slat_cfg_strength
        pipe.slat_mean, pipe.slat_std = torch.tensor(list(settings.slat_mean)), torch.tensor(list(settings.slat_std))
        pipe.pose_decoder = get_pose_decoder(settings.pose_decoder_name)

    def part(self, settings, name: str):
        from hydra.utils import instantiate

        with self.device:
            model = instantiate(settings)
        return fill(model.to(self.device), name)

    def drop(self) -> None:
        import torch

        self.pipe.models = {}
        gc.collect()
        torch.cuda.empty_cache()

    def look(self, settings, name: str, seen: dict):
        """What the model reads in the photo."""
        import torch

        eyes = self.part(settings.condition_embedder.backbone, name)
        with torch.autocast("cuda", dtype=torch.float16), self.device:
            tokens = eyes(**seen)
        del eyes
        self.drop()
        return tokens

    def splat(self, photo, seed: int):
        import torch
        from hydra.utils import instantiate
        from moge.model.v1 import MoGeModel
        from sam3d_objects.pipeline.depth_models.moge import MoGe

        pipe, settings = self.pipe, self.settings
        shape, surface = self.read("ss_generator").module, self.read("slat_generator").module
        tell(step="look", fraction=0.1, message="Finding the depth in the photo")
        with self.device:
            depth = MoGeModel(**DEPTH)
        pipe.depth_model = MoGe(fill(depth.to(self.device), "depth"))
        with self.device:
            points = pipe.compute_pointmap(photo)["pointmap"]
            for_shape = pipe.preprocess_image(photo, instantiate(settings.ss_preprocessor), pointmap=points)
            for_surface = pipe.preprocess_image(photo, instantiate(settings.slat_preprocessor))
        pipe.depth_model = depth = points = None
        self.drop()
        tell(step="look", fraction=0.2, message="Reading the photo")
        shape_seen, surface_seen = self.look(shape, "look_shape", for_shape), self.look(surface, "look_surface", for_surface)
        pipe.condition_embedders = {"ss_condition_embedder": lambda **_: shape_seen, "slat_condition_embedder": lambda **_: surface_seen}

        tell(step="shape", fraction=0.3, message="Finding the shape")
        model = self.part(shape.generator.backbone, "shape")
        model.inference_steps, model.rescale_t = STEPS, SHAPE_RESCALE
        model.reverse_fn.interval, model.reverse_fn.unconditional_handling = [0, 500], "add_flag"
        pipe.models = {"ss_generator": model, "ss_decoder": self.part(self.read("ss_decoder"), "shape_decoder")}
        torch.manual_seed(seed)
        with self.device:
            found = pipe.sample_sparse_structure(for_shape)
        found.update(pipe.pose_decoder(found, scene_scale=for_shape["pointmap_scale"], scene_shift=for_shape["pointmap_shift"]))
        model = None
        self.drop()
        if not len(found["coords"]):
            raise SystemExit("it found no shape in the photo; try another seed")

        tell(step="surface", fraction=0.65, message="Making the surface")
        model = self.part(surface.generator.backbone, "surface")
        model.inference_steps, model.rescale_t, model.reverse_fn.interval = STEPS, settings.slat_rescale_t, [0, 500]
        pipe.models = {"slat_generator": model}
        with self.device:
            made = pipe.sample_slat(for_surface, found["coords"], inference_steps=None)
        model = None
        self.drop()
        pipe.models = {"slat_decoder_gs": self.part(self.read("slat_decoder_gs"), "splats")}
        with self.device:
            return pipe.decode_slat(made, ["gaussian"])["gaussian"][0], found


def write(path: Path, made) -> None:
    """The splat as a 3DGS file, in the model's own axes, z up."""
    import numpy as np
    import torch

    opacity = made.get_opacity.clamp(1e-6, 1 - 1e-6)
    columns = [made.get_xyz, torch.zeros_like(made.get_xyz), made._features_dc[:, 0], torch.logit(opacity), torch.log(made.get_scaling), made._rotation + made.rots_bias[None]]
    rows = torch.cat([c.detach().float() for c in columns], dim=1).cpu().numpy().astype("<f4")
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    rows = rows[np.isfinite(rows).all(axis=1)]
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}", *(f"property float {n}" for n in names), "end_header", ""]
    path.write_bytes("\n".join(head).encode() + rows.tobytes())


def main() -> None:
    out, seed, picture = sys.argv[1:]
    tell(step="load", fraction=0.0, message="Loading SAM 3D Objects")
    prepare()
    import numpy as np
    import torch
    from PIL import Image

    with torch.no_grad():
        made, found = Maker().splat(np.array(Image.open(picture).convert("RGBA")), int(seed))
        write(Path(out), made)
    # How the photo's camera stood to the object: points @ turn * scale + shift, seen along +z with y up.
    from pytorch3d.transforms import quaternion_to_matrix

    pose = {"turn": quaternion_to_matrix(found["rotation"].float()).reshape(3, 3), "shift": found["translation"].float().reshape(3), "scale": found["scale"].float().reshape(-1)[0]}
    tell(step="made", fraction=0.9, message="Matching the colours to the photo", pose={k: v.cpu().tolist() for k, v in pose.items()}, gpu_mib=torch.cuda.max_memory_reserved() // 2**20)


if __name__ == "__main__":
    main()
