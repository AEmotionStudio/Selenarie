"""Turns Meta's files into the parts that maker.py loads one after another, at half precision.

    .venv/bin/python -I pack.py <folder of the downloaded files> <target folder> <file, such as ss_generator>

DINOv2 is in the two large files four times over, unchanged; it is written once. What is not needed is left out.
"""

import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LOOK, MAKE = "_base_models.condition_embedder.", "_base_models.generator."
PARTS = {"ss_generator": {"look_shape": LOOK, "shape": MAKE}, "slat_generator": {"look_surface": LOOK, "surface": MAKE},
         "ss_decoder": {"shape_decoder": ""}, "slat_decoder_gs": {"splats": ""}, "moge_vitl": {"depth": ""}}

source, target, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
eye: dict = {}
with safe_open(source / f"{name}.safetensors", "pt") as whole:
    for part, prefix in PARTS[name].items():
        kept = {}
        for key in whole.keys():
            if not key.startswith(prefix):
                continue
            value, key = whole.get_tensor(key), key[len(prefix):]
            value = value.half() if value.is_floating_point() else value
            if prefix == LOOK and ".backbone." in key:
                key = key.split(".backbone.", 1)[1]
                if key in eye and not torch.equal(eye[key], value):
                    raise SystemExit(f"{name}: the DINOv2 weights in it differ from each other, which they did not in the tested file")
                eye[key] = value
            else:
                kept[key] = value
        save_file(kept, target / f"{part}.part")
        (target / f"{part}.part").rename(target / f"{part}.safetensors")
if eye:
    save_file(eye, target / "dinov2.part")
    (target / "dinov2.part").rename(target / "dinov2.safetensors")
