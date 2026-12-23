"""ReconViaGen: cut-out pictures of one object from several sides -> one splat. Started by stages/splat/run.py.

    .venv/bin/python maker.py <out.ply> <seed> <picture.png> ...

It is TRELLIS, led by what VGGT reads from all pictures together; where they were taken from need not be known.
Runs in an environment of its own, offline. The authors' code prints a lot; the lines meant for the caller start
with "@@" and are JSON. Only what the current step needs is on the graphics card: eight pictures have to fit.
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
CODE = HERE / "vendor" / "ReconViaGen"
WEIGHTS = HERE.parent.parent / "models" / "recon"
SIDE = 518
# Imported by the authors' code, but only used for training, meshes, previews and cutting out.
UNUSED = ("dreamsim", "rembg", "diso", "utils3d", "pymeshfix", "igraph", "xatlas", "pyvista", "lpips", "nvdiffrast", "nvdiffrast.torch",
          "trellis.renderers", "trellis.utils.postprocessing_utils", "trellis.utils.render_utils")
# As in the authors' app. Without the rescale the colours come out burnt.
SHAPE = {"steps": 30, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0], "guidance_rescale": 0.7, "rescale_t": 5.0}
SURFACE = {"steps": 12, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0], "guidance_rescale": 0.5, "rescale_t": 3.0}


def tell(**facts) -> None:
    print("@@" + json.dumps(facts), flush=True)


class EasyDict(dict):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def prepare() -> None:
    os.environ.update(SPCONV_ALGO="native", ATTN_BACKEND="xformers", SPARSE_ATTN_BACKEND="xformers", HF_HUB_OFFLINE="1")
    sys.path[:0] = [str(CODE), str(CODE / "wheels" / "vggt")]
    for name in UNUSED:
        sys.modules[name] = MagicMock()
    sys.modules["easydict"] = types.ModuleType("easydict")
    sys.modules["easydict"].EasyDict = EasyDict
    # The package without its __init__, which would load all of the above.
    sys.modules["trellis"] = types.ModuleType("trellis")
    sys.modules["trellis"].__path__ = [str(CODE / "trellis")]


def fill(model, file: Path):
    """The weights go to the card one by one, so that they never fill the computer's memory."""
    import torch
    from safetensors import safe_open

    want = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    with safe_open(file, "pt") as weights, torch.no_grad():
        have = set(weights.keys())
        missing = [k for k in model.state_dict() if k not in have]
        if missing:
            raise SystemExit(f"{file.name} lacks {len(missing)} weights, such as {missing[0]}")
        for name in have & set(want):
            want[name].copy_(weights.get_tensor(name))
    return model.eval()


class Maker:
    def __init__(self) -> None:
        import torch
        from torchvision import transforms
        from trellis.pipelines import samplers
        from trellis.pipelines.trellis_image_to_3d import TrellisVGGTTo3DPipeline

        self.home = WEIGHTS / "trellis-vggt-v0-2"
        self.args = json.loads((self.home / "pipeline.json").read_text())["args"]
        self.pipe = pipe = TrellisVGGTTo3DPipeline()
        pipe.models, pipe._device, pipe.low_vram = {}, torch.device("cuda"), False
        pipe.VGGT_dtype, pipe.default_image_resolution = torch.bfloat16, SIDE
        pipe.image_cond_model_transform = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        pipe.slat_normalization = self.args["slat_normalization"]
        for name in ("sparse_structure_sampler", "slat_sampler"):
            setattr(pipe, name, getattr(samplers, self.args[name]["name"])(**self.args[name]["args"]))
            setattr(pipe, name + "_params", self.args[name]["params"])

    def load(self, name: str):
        from trellis import models

        model = models.from_pretrained(str(self.home / self.args["models"][name])).eval().cuda()
        self.pipe.models[name] = model
        return model

    def drop(self, *names: str) -> None:
        import torch

        for name in names:
            self.pipe.models.pop(name, None)
        gc.collect()
        torch.cuda.empty_cache()

    def read(self, pictures: list):
        """What VGGT and DINOv2 see in the pictures."""
        import torch
        from vggt.layers.vision_transformer import vit_large
        from vggt.utils.rotation import quat_to_mat
        from wheels.vggt.vggt.models.vggt import VGGT

        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            reader = VGGT()
        torch.set_default_dtype(torch.float32)
        del reader.depth_head, reader.track_head, reader.point_head
        torch.cuda.empty_cache()
        eyes = reader.aggregator
        for name in ("_resnet_mean", "_resnet_std"):
            setattr(eyes, name, getattr(eyes, name).float().cuda())
        self.pipe.VGGT_model = fill(reader, WEIGHTS / "vggt-object-v0-1" / "model.safetensors")
        tokens, seen = self.pipe.vggt_feat(pictures)
        with torch.autocast("cuda", enabled=False):
            pose = reader.camera_head.float()([tokens[-1].float()])[-1]
        self.turns = quat_to_mat(pose[0, :, 3:7]).cpu().tolist()  # from a common frame to each photo's: right, down, forward
        self.pipe.VGGT_model = reader = eyes = None
        self.drop()
        look = vit_large(patch_size=14, num_register_tokens=4, img_size=518, init_values=1.0, block_chunks=0,
                         interpolate_antialias=True, interpolate_offset=0.0)
        self.pipe.models["image_cond_model"] = fill(look.cuda(), WEIGHTS / "dinov2-vitl14-reg" / "model.safetensors")
        one, many = tokens[0].shape[:2]
        cond = self.pipe.encode_image(seen).reshape(one, many, -1, 1024)
        self.drop("image_cond_model")
        return tokens, cond

    def splat(self, pictures: list, seed: int):
        import torch

        pipe = self.pipe
        tell(step="look", fraction=0.05, message=f"Reading {len(pictures)} photos together")
        torch.manual_seed(seed)
        tokens, cond = self.read(pictures)
        pipe.sparse_structure_vggt_cond = self.load("sparse_structure_vggt_cond")
        shape_cond = pipe.get_ss_cond(cond[:, :, 5:], tokens, 1)
        pipe.sparse_structure_vggt_cond = None
        self.drop("sparse_structure_vggt_cond")
        pipe.slat_vggt_cond = self.load("slat_vggt_cond")
        surface_cond = pipe.get_slat_cond(cond, tokens, 1)
        pipe.slat_vggt_cond = tokens = cond = None
        self.drop("slat_vggt_cond")

        tell(step="shape", fraction=0.35, message="Finding the shape")
        flow = self.load("sparse_structure_flow_model")
        noise = torch.randn(1, flow.in_channels, *[flow.resolution] * 3).cuda()
        latent = pipe.sparse_structure_sampler.sample(flow, noise, **shape_cond, **{**pipe.sparse_structure_sampler_params, **SHAPE}).samples
        flow = shape_cond = None
        self.drop("sparse_structure_flow_model")
        cells = torch.argwhere(self.load("sparse_structure_decoder")(latent) > 0)[:, [0, 2, 3, 4]].int()
        self.drop("sparse_structure_decoder")
        if not len(cells):
            raise SystemExit("it found no shape in the photos; try another seed")

        tell(step="surface", fraction=0.6, message="Making the surface")
        self.load("slat_flow_model")
        slat = pipe.sample_slat(surface_cond, cells, SURFACE)
        surface_cond = None
        self.drop("slat_flow_model")
        self.load("slat_decoder_gs")
        return pipe.decode_slat(slat, ["gaussian"])["gaussian"][0]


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
    out, seed, *pictures = sys.argv[1:]
    tell(step="load", fraction=0.0, message="Loading ReconViaGen")
    prepare()
    import torch
    from PIL import Image

    with torch.no_grad():
        maker = Maker()
        made = maker.splat([Image.open(p).convert("RGB") for p in pictures], int(seed))
        write(Path(out), made)
    tell(step="made", fraction=0.9, message="Finding the front", turns=maker.turns, gpu_mib=torch.cuda.max_memory_reserved() // 2**20)


if __name__ == "__main__":
    main()
