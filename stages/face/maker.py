"""UIKA: one to eight square pictures of a head, cut out -> a splat of that head, its face at rest. Started by stages/splat/run.py.

    <stages/people/.venv/bin/python> maker.py <out.ply> <picture.png> ...

Beside the splat it writes <out>.face.npz, for stages/motion: where on the head FLAME every splat sits (three corners of
its mesh and their shares), how much of it moves with the neck, and where the neck turns.

Runs in LHM++'s environment, which has the libraries UIKA was written for, offline, and opens no pickle file (see
stages/people/safefiles.py). Lines meant for the caller start with "@@" and are JSON.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE, PEOPLE = HERE / "vendor" / "UIKA", HERE.parent / "people"
MODELS = HERE.parent.parent / "models" / "face"
SOLID = 0.7  # what is fainter in the cut-out belongs to the background, as in UIKA's own examples
SH0 = 0.28209479177387814


def tell(**facts) -> None:
    print("@@" + json.dumps(facts), flush=True)


def prepare() -> None:
    """Stand-ins for what UIKA imports and does not need to make a head."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path[:0] = [str(CODE), str(PEOPLE / "stand-ins"), str(PEOPLE)]
    import numpy as np
    import safefiles
    import torch

    training = types.ModuleType("pytorch_lightning")
    training.LightningModule = torch.nn.Module
    training.__getattr__ = lambda name: object
    sys.modules["pytorch_lightning"] = training
    torch._dynamo.config.disable = True
    safefiles.guard()
    read = np.load
    # Landmarks for training. The file holds pickled objects, so it is not even fetched.
    none = np.array({"full_lmk_faces_idx": [[0]], "full_lmk_bary_coords": [[[1.0, 0, 0]]]}, dtype=object)
    np.load = lambda file, *a, **k: none if str(file).endswith("landmark_embedding_with_eyes.npy") else read(file, *a, **k)


def load():
    import torch
    from omegaconf import OmegaConf
    from safetensors import safe_open

    config = OmegaConf.load(CODE / "configs" / "uika_base.yaml")
    config.model.human_model_path = str(MODELS / "flame")
    model = importlib.import_module("uika.runners.infer.checkpoint").build_model_from_config(config, skip_pretrained_weights=True).cuda()
    own = model.state_dict()
    left = set(own)
    with safe_open(MODELS / "uika.safetensors", "pt", device="cuda") as file:
        for name in file.keys():
            if name in own and tuple(own[name].shape) == tuple(file.get_slice(name).get_shape()):
                own[name].copy_(file.get_tensor(name))
                left.discard(name)
    if any(own[name].is_floating_point() and not name.startswith("renderer.") for name in left):
        raise SystemExit(f"UIKA's weights do not fit its code: {sorted(left)[:5]}")
    return model.eval()


def seen(path: Path):
    """A picture on white, and which part of it is the head."""
    import numpy as np
    import torch
    from PIL import Image

    rgba = np.asarray(Image.open(path).convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)).astype(np.float32) / 255
    solid = (rgba[..., 3:] > SOLID).astype(np.float32)
    return torch.from_numpy(rgba[..., :3] * solid + 1 - solid).permute(2, 0, 1), torch.from_numpy(solid[..., 0])[None]


def write_ply(out: Path, points, colours, opacity, sizes, turns) -> None:
    """As every splat file has it: y pointing down, sizes as logarithms, opacity before the sigmoid."""
    import numpy as np
    from plyfile import PlyData, PlyElement

    opacity = np.clip(opacity.reshape(-1), 1e-4, 1 - 1e-4)
    w, x, y, z = (turns / np.linalg.norm(turns, axis=1, keepdims=True)).T
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    columns = [*(points * [-1, -1, 1]).T, *((colours - 0.5) / SH0).T, np.log(opacity / (1 - opacity)), *np.log(np.maximum(sizes, 1e-7)).T, -z, -y, x, w]
    rows = np.empty(len(points), dtype=[(name, "<f4") for name in names])
    for name, column in zip(names, columns):
        rows[name] = column
    PlyData([PlyElement.describe(rows, "vertex")]).write(str(out))


def main() -> None:
    out, pictures = Path(sys.argv[1]).resolve(), [Path(p).resolve() for p in sys.argv[2:]]
    tell(step="load", fraction=0.05, message="Loading UIKA")
    prepare()
    import numpy as np
    import torch

    model = load()
    tell(step="make", fraction=0.7, message="Making the head" if len(pictures) == 1 else f"Making the head from {len(pictures)} photos")
    images, masks = (torch.stack(part)[None].cuda() for part in zip(*map(seen, pictures)))
    with torch.no_grad():
        views, where = model.forward_uv_projection(images, masks)
        tokens = model.forward_uv_token(images, views)
        rest = model.renderer.get_shaped_cano_verts(torch.zeros(1, 300).cuda(), images.device)
        made = model.gs_decoder(tokens, rest, where)[0]
    plain = lambda t: t.detach().float().cpu().numpy()  # noqa: E731
    points = plain(made.xyz)
    write_ply(out, points, np.clip(plain(made.shs).reshape(-1, 3), 0, 1), plain(made.opacity), plain(made.scaling), plain(made.rotation))
    flame = model.renderer.flame_model
    corners, shares = flame.pix_to_v_idx_flatten.cpu().numpy(), plain(flame.pix_bary_flatten)
    neck = np.einsum("nk,nk->n", shares, plain(flame.lbs_weights)[:, 1:].sum(1)[corners])  # the jaw and the eyes hang on the neck
    np.savez_compressed(out.with_suffix(".face.npz"), corners=corners.astype(np.uint16), shares=shares.astype(np.float32),
                        neck=np.clip(neck, 0, 1).astype(np.float32), pivot=(plain(flame.J_regressor) @ plain(flame.v_template))[1].astype(np.float32))
    tell(step="made", fraction=0.95, message="Placing the splat", gpu_mib=torch.cuda.max_memory_reserved() // 2**20)


if __name__ == "__main__":
    main()
