#!/usr/bin/env bash
# Set up SAM 3D Objects, which makes a splat from one photo of a real thing: its code, its own Python 3.10 environment
# and its weights. Safe to re-run; finished steps are skipped, and a stopped download goes on where it was.
#
# What it fetches, and under which terms:
#   SAM 3D Objects, code and weights (13 GB, 4.8 GB kept)   SAM License (Meta): commercial use allowed, some uses forbidden
#     https://github.com/facebookresearch/sam-3d-objects; the weights from open copies that carry the same licence:
#     https://huggingface.co/apozz/sam-3d-objects-safetensors and https://huggingface.co/tuandao-zenai/sam-3d-objects
#   MoGe, which finds the depth (in the 13 GB)              MIT      https://github.com/microsoft/MoGe
#   DINOv2, which reads the photo (in the 13 GB)            Apache-2.0
#   parts of PyTorch3D and utils3d                          BSD-3-Clause; MIT
# All weights are safetensors files already. Each is packed at half precision as soon as it has come, and then deleted,
# so about 12 GB have to be free at most.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/sam3d
PY=$STAGE/.venv/bin/python
MODELS=$ROOT/models/sam3d
CUDA=https://download.pytorch.org/whl/cu121

code() { # address, commit, folder, what of it is needed
  local to=$STAGE/vendor/$3
  if [ "$(git -C "$to" rev-parse HEAD 2>/dev/null)" = "$2" ] && [ -f "$to/.whole" ]; then return; fi
  rm -rf "$to"
  mkdir -p "$to"
  git -C "$to" init -q
  git -C "$to" remote add origin "$1"
  git -C "$to" sparse-checkout set --no-cone "${@:4}"
  git -C "$to" fetch -q --depth 1 --filter=blob:none origin "$2"
  git -C "$to" checkout -q FETCH_HEAD
  touch "$to/.whole"
}
code https://github.com/facebookresearch/sam-3d-objects f91db411c50efee93d8db7aeb323885650f6f722 sam-3d-objects /sam3d_objects/ /LICENSE
code https://github.com/microsoft/MoGe a8c37341bc0325ca99b9d57981cc3bb2bd3e255b MoGe /moge/ /LICENSE
code https://github.com/facebookresearch/pytorch3d 75ebeeaea0908c5527e7b1e305fbc7681382db47 pytorch3d /pytorch3d/ /LICENSE '!/pytorch3d/csrc/'
code https://github.com/EasternJournalist/utils3d 3913c65d81e05e47b9f367250cf8c0f7462a0900 utils3d /utils3d/ /LICENSE

[ -x "$PY" ] || uv venv --python 3.10 "$STAGE/.venv"
uv pip install --python "$PY" torch==2.3.0 torchvision==0.18.0 xformers==0.0.26.post1 numpy==1.23.0 \
  --index-url "$CUDA" --extra-index-url https://pypi.org/simple
uv pip install --python "$PY" --no-deps spconv-cu121==2.3.8 timm==0.9.16
uv pip install --python "$PY" "setuptools<75" numpy==1.23.0 torch==2.3.0 pillow==10.4.0 safetensors==0.8.0 scipy plyfile==1.1.3 tqdm cumm ccimport \
  huggingface_hub==0.23.2 "opencv-python-headless<4.11" hydra-core==1.3.2 omegaconf==2.3.0 loguru==0.7.2 optree==0.14.1 astor==0.8.1 roma==1.5.1 easydict==1.13

get() { # address, sha256, target
  if [ -s "$3" ]; then return; fi
  mkdir -p "$(dirname "$3")"
  echo "$(basename "$3")"
  curl -fL -C - --retry 5 -sS -o "$3.part" "$1"
  if [ "$(sha256sum "$3.part" | cut -d' ' -f1)" != "$2" ]; then
    rm -f "$3.part"
    echo "$(basename "$3") is not the file Selenarie was tested with, or it arrived damaged. Run this again." >&2
    exit 1
  fi
  mv "$3.part" "$3"
}
SETTINGS=https://huggingface.co/tuandao-zenai/sam-3d-objects/resolve/a3dc36e24bcbc71deabea8fd507ff070ff2c558a/checkpoints
while read -r sum file; do
  get "$SETTINGS/$file.yaml" "$sum" "$MODELS/$file.yaml"
done <<'LIST'
53c3d226b21df85c0bb3d16e6e4fa63abde0d6167525765eb929d02bfa9d358c pipeline
3c265448bca7c057f94e3ef56adea3a895a10bcd9f15f992a41dd03fa35412cd ss_generator
53029fadff6fe34a0344381a16d64d65d0567d603484952712e8969319559c4e slat_generator
baacff269b664f84f7aa1896ebd66128065f6568cdb88d419d5c3d2ccb4193ae ss_decoder
53f054e02a0c185f0a6885d30bb6ca0ec92efe0a98148688e7f05f7c26afe670 slat_decoder_gs
LIST
WEIGHTS=https://huggingface.co/apozz/sam-3d-objects-safetensors/resolve/cbb995af47eae6c30d2f2a087f5195be2365a2e2
while read -r sum file part; do # the part named last is written last
  if [ -s "$MODELS/$part.safetensors" ]; then continue; fi
  get "$WEIGHTS/$file.safetensors" "$sum" "$MODELS/original/$file.safetensors"
  "$PY" -I "$STAGE/pack.py" "$MODELS/original" "$MODELS" "$file"
  rm "$MODELS/original/$file.safetensors"
done <<'LIST'
dbdf89d1f7651b9213a507923b4f100fed87489bb7425fda7f7d430bcb31d8a9 moge_vitl depth
9f0fd0a7e288eadf7e51b6ead30f70aea0cd2ac4fe4160ee1deb412916bcfa0d ss_generator dinov2
ee0c1601f3259f61cb22030bad839a3fe30a95b5f78bc9451babdbd8836fd06d slat_generator surface
f192156b047dc467f82f8efa851157c32ad9d7a008f01bc92c846f5ef0a4293f ss_decoder shape_decoder
48a3dc3271f56efe9c8b1e601d0350d9ab7914fec0e635048682aa8f7c9e86be slat_decoder_gs splats
LIST
rmdir "$MODELS/original" 2>/dev/null || true

"$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import maker; maker.prepare(); maker.Maker(); print("SAM 3D Objects is ready")' "$STAGE"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
