#!/usr/bin/env bash
# Set up ReconViaGen, which makes one object from two to eight photos of it: its code, its own Python 3.10 environment
# and its weights. Safe to re-run; finished steps are skipped, and a stopped download goes on where it was.
#
# What it fetches, and under which terms:
#   ReconViaGen, code and weights (3.1 GB)    MIT
#     https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen, https://huggingface.co/Stable-X/trellis-vggt-v0-2
#   its picture-matching part (5.0 GB)        no licence is stated; it is built on Meta's VGGT, which is
#     https://huggingface.co/Stable-X/vggt-object-v0-1       published for non-commercial use (CC BY-NC 4.0)
#   DINOv2 (1.2 GB)                           Apache-2.0
#     https://github.com/facebookresearch/dinov2
# DINOv2 comes as a pickle file, which can run code when it is opened. Only the numbers in it are read, once, and
# written as safetensors; the original is deleted.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/recon
PY=$STAGE/.venv/bin/python
CODE=$STAGE/vendor/ReconViaGen
COMMIT=f6720923260927333e22761fa722144d214733d9
MODELS=$ROOT/models/recon
CUDA=https://download.pytorch.org/whl/cu121

if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$STAGE/vendor"
  git clone --filter=blob:none https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen "$CODE"
  git -C "$CODE" checkout -q "$COMMIT"
fi
[ -x "$PY" ] || uv venv --python 3.10 "$STAGE/.venv"
uv pip install --python "$PY" torch==2.3.0 torchvision==0.18.0 xformers==0.0.26.post1 numpy==1.23.0 \
  --index-url "$CUDA" --extra-index-url https://pypi.org/simple
uv pip install --python "$PY" --no-deps spconv-cu121==2.3.8
uv pip install --python "$PY" "setuptools<75" numpy==1.23.0 torch==2.3.0 pillow==10.4.0 safetensors scipy trimesh==4.4.9 plyfile tqdm cumm ccimport \
  einops transformers==4.41.2 huggingface_hub==0.23.2 "opencv-python-headless<4.11"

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
TRELLIS=https://huggingface.co/Stable-X/trellis-vggt-v0-2/resolve/647659a5ad5fbf67e22793e7b5e2cee4b30c5d13
while read -r sum file; do
  get "$TRELLIS/$file" "$sum" "$MODELS/trellis-vggt-v0-2/$file"
done <<'LIST'
8d9f97870d1ea0b1c1de890183929b952d623495695dd590105b3b6b4a49d2eb pipeline.json
ebe9d3eade6d9cb7662efae109197e97d7ab58aebd5e8ede0c8991dfce88a06a ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.json
2dc78b1556422dea336e1a08d3ab596451cccbbe8c361391f3473a6c47a450e7 ckpts/slat_flow_img_dit_L_64l8p2_fp16.json
ff884e7160eb0e6854e11682d60601f5fd964ba3b3e2c278677a32a31eca427d ckpts/slat_vggt_cond.json
646781293f1cda74720de85d1cef50a957fb4aebd9a4bd014e454e32f2330ac5 ckpts/ss_dec_conv3d_16l8_fp16.json
bf69161da7ece9a87394dd4441f0cfa6d4261696a214a8f68388c81fa9a6b5b7 ckpts/ss_flow_img_dit_L_16l8_fp16.json
5e669461e4788b6565f463c6fcb7d6751594d74a21d6f2545a0b19c71f2213ff ckpts/ss_vggt_cond.json
38c84bcef5ce0af1f48b1b5558dabc7575a13346043c41a7e0610f1fa619a161 ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors
9907b5e50f46e55601ce72419650f8ace13cdfd8acb8b209c7b2622fe4bfd2c6 ckpts/slat_flow_img_dit_L_64l8p2_fp16.safetensors
18945872ec1a5fc13b2bfe86f279777c895c015ddff5cabc8f5a6dcd245d862a ckpts/slat_vggt_cond.safetensors
1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a ckpts/ss_dec_conv3d_16l8_fp16.safetensors
876df6751febc412d3e6f62c686f59da1634e4d3c4edba44fdf6a749bdbba73a ckpts/ss_flow_img_dit_L_16l8_fp16.safetensors
e0fad4d17c8d6914c2320230ae24971ed6c6569a678e7d5c260f802e66895704 ckpts/ss_vggt_cond.safetensors
LIST
get https://huggingface.co/Stable-X/vggt-object-v0-1/resolve/aac569c280b52ccda1c84a81cd0e27e947bc2cf5/model.safetensors \
  65c4803ef021a4143bbe499faebaef1d1a522d1437b5742b89c85d557db4bba4 "$MODELS/vggt-object-v0-1/model.safetensors"
DINO=$MODELS/dinov2-vitl14-reg
if [ ! -s "$DINO/model.safetensors" ]; then
  get https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth 36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51 "$DINO/original.pth"
  "$PY" -I -c 'import sys, torch
from safetensors.torch import save_file
save_file(torch.load(sys.argv[1], map_location="cpu", weights_only=True), sys.argv[2])' "$DINO/original.pth" "$DINO/model.safetensors.part"
  mv "$DINO/model.safetensors.part" "$DINO/model.safetensors"
  rm "$DINO/original.pth"
fi

"$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import maker; maker.prepare(); maker.Maker(); print("ReconViaGen is ready")' "$STAGE"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
