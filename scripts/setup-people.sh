#!/usr/bin/env bash
# Set up LHM++, which makes people from up to eight photos: its code, its own Python 3.10 environment and its weights.
# With the argument "programs" it stops after the environment, which the talking heads (setup-face.sh) use as well.
# Safe to re-run; finished steps are skipped, and a stopped download goes on where it was.
#
# What it fetches, and under which terms:
#   LHM++, code and weights (5.2 GB)          Apache-2.0
#     https://github.com/aigc3d/LHM-plusplus, https://www.modelscope.cn/models/Damo_XR_Lab/LHMPP-700M-PixelShuffle
#   its support files (2.2 GB)                SMPL-X and FLAME are for non-commercial research only
#     https://huggingface.co/3DAIGC/LHMPP-Prior
# The support files come as pickle, which can run code when it is opened. stages/people/safefiles.py reads only the
# numbers in them, writes those as safetensors, and nothing else is ever opened.
#
# Everything compiled comes ready made. Two compiled modules that the released model
# does not use are replaced by stages/people/stand-ins.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/people
PY=$STAGE/.venv/bin/python
CODE=$STAGE/vendor/LHM-plusplus
COMMIT=906b5d9fb967ab42efb92f6fa55bf22cac86b653
MODELS=$ROOT/models/people
CUDA=https://download.pytorch.org/whl/cu121

if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$STAGE/vendor"
  git clone --filter=blob:none https://github.com/aigc3d/LHM-plusplus "$CODE"
  git -C "$CODE" checkout -q "$COMMIT"
fi
[ -x "$PY" ] || uv venv --python 3.10 "$STAGE/.venv"
uv pip install --python "$PY" torch==2.3.0 torchvision==0.18.0 xformers==0.0.26.post1 numpy==1.23.0 \
  --index-url "$CUDA" --extra-index-url https://pypi.org/simple
uv pip install --python "$PY" --no-deps spconv-cu121==2.3.8 \
  "https://github.com/nerfstudio-project/gsplat/releases/download/v1.4.0/gsplat-1.4.0%2Bpt23cu121-cp310-cp310-linux_x86_64.whl" \
  "https://data.pyg.org/whl/torch-2.3.0%2Bcu121/torch_scatter-2.1.2%2Bpt23cu121-cp310-cp310-linux_x86_64.whl" \
  "https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt230/pytorch3d-0.7.6-cp310-cp310-linux_x86_64.whl"
uv pip install --python "$PY" "setuptools<75" numpy==1.23.0 torch==2.3.0 einops roma accelerate smplx omegaconf==2.3.0 pillow==10.4.0 plyfile \
  PyYAML safetensors scipy scikit-image timm==1.0.15 transformers==4.41.2 huggingface_hub==0.23.2 kornia==0.7.2 "opencv-python-headless<4.11" \
  jaxtyping==0.2.38 typeguard==2.13.3 loguru trimesh==4.4.9 iopath fvcore cumm ccimport addict rich ninja tqdm diffusers==0.32.0

if [ "${1:-}" = programs ]; then
  "$ROOT/scripts/setup-done.sh" "$0" "$@"
  exit 0
fi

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
WEIGHTS=https://www.modelscope.cn/models/Damo_XR_Lab/LHMPP-700M-PixelShuffle/resolve/5f1c4274068e11b93721219618d36594b6087cb6
PRIOR=https://huggingface.co/3DAIGC/LHMPP-Prior/resolve/b683c8f68bede4f318b0bb539730b8e6711d30a0
get "$WEIGHTS/config.json" c365a99f917e21e42ef7ee1b7b15b71e4a76e815efeded095e4b5657b2bc8cee "$MODELS/LHMPP-700M-PixelShuffle/config.json"
get "$WEIGHTS/model.safetensors" aa0750e7632352c50421c0e041f1e543277ce73a3af7ff26e446399394cac21e "$MODELS/LHMPP-700M-PixelShuffle/model.safetensors"
get "$PRIOR/dense_sample_points/1_160000.ply" b07679d85019cc493ed3b42b7711a4430e1d35754e5e93a64d13f2ec08550ec6 "$MODELS/pretrained_models/dense_sample_points/1_160000.ply"
while read -r sum file; do
  if [ -s "$MODELS/pretrained_models/$file.safetensors" ]; then continue; fi
  get "$PRIOR/$file" "$sum" "$MODELS/original/$file"
  "$PY" "$STAGE/safefiles.py" "$MODELS/original" "$MODELS/pretrained_models" "$file"
  rm "$MODELS/original/$file"
done <<'EOF'
69554b3184575bdda7ecf7f40caf2b0c5ecbd0617b676d2209d8bf0e7e3d8042 arcface_resnet18.pth
52a9d4c2a107012a12491f07f1b5d0874c024d35cedef49def992c63927f41ea voxel_grid/human_prior_constrain.npz
c392f6a5c8c9ebde25365f2fb8cb8a66ae90e6330eb761ea7f59450cb6ac7bff voxel_grid/cano_1_volume.npz
b94b46e1ebffe175117b3a1a2970d9551e07ebb08ff7c6649bdd20e8b75b46b6 voxel_grid/voxel_192.pth
376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992 human_model_files/smplx/SMPLX_NEUTRAL.npz
b2a3686c9d6d218ff6822fba411c607a3c8125a70af340f384ce68bebecabe0e human_model_files/smplx/SMPLX_FEMALE.npz
ab318e3f37d2bfaae26abf4e6fab445c2a610e1d63714794d60379cc263bc2a5 human_model_files/smplx/SMPLX_MALE.npz
7e70cdc3659aae699b9732e8dd4af49106310c69b90dc83d9f73e96dbf871e49 human_model_files/smplx/SMPL-X__FLAME_vertex_ids.npy
e5abe70b6574de25470475091e8008314a5b90127eb48c3e63bfa0adf8c04dcf human_model_files/smplx/MANO_SMPLX_vertex_ids.pkl
efcd14cc4a69f3a3d9af8ded80146b5b6b50df3bd74cf69108213b144eba725b human_model_files/flame/FLAME_NEUTRAL.pkl
2881bdad8e61e87aad83a3df2e04655c534694089f68ca7144e7350da9e8ad62 human_model_files/flame/flame_static_embedding.pkl
fd046a4740f5e6837e65622d0e050273bb71bbcb1ad6ab322474013a2a23de37 human_model_files/flame/flame_dynamic_embedding.npy
e7f4f6ac7aa97045b3989893386aa94dc5245ded7105bbbf44116bfdf801a050 human_model_files/flame/2019/generic_model.pkl
EOF
if [ -d "$MODELS/original" ]; then find "$MODELS/original" -type d -empty -delete; fi
ln -sfn "$MODELS/pretrained_models" "$CODE/pretrained_models"

(cd "$CODE" && PYTHONPATH="$CODE:$STAGE/stand-ins" "$PY" -c 'from core.models import model_dict; print("LHM++ is ready:", len(model_dict), "model classes")')
"$ROOT/scripts/setup-done.sh" "$0" "$@"
