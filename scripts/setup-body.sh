#!/usr/bin/env bash
# Set up the models that move a person by their skeleton (see stages/drive and stages/motion): Kimodo, which makes the
# movement from words, and with the argument "video" also GEM-X, which reads it from a video. They share an environment.
# Safe to re-run; finished steps are skipped, and a stopped download goes on where it was.
#
# What it fetches, and under which terms:
#   Kimodo, code and weights (1.1 GB)              Apache-2.0, NVIDIA Open Model License
#     https://github.com/nv-tlabs/kimodo, https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2
#   Qwen3-Embedding-0.6B and its adapter (1.3 GB)  Apache-2.0. They stand in for the 17 GB text model of Kimodo.
#     https://huggingface.co/Qwen/Qwen3-Embedding-0.6B, https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter
#   with "video":
#   GEM-X, code and weights (7.1 GB)               Apache-2.0
#     https://github.com/NVlabs/gem-x, https://huggingface.co/nvidia/GEM-X
#   the body SOMA-X (55 MB)                        Apache-2.0
#     https://huggingface.co/nvidia/SOMA-X
#   YOLOX-m, which finds the person (0.1 GB)       Apache-2.0
#     https://github.com/Megvii-BaseDetection/YOLOX
# The weights of GEM-X come as pickle files, which can run code when they are opened. Only the numbers in them are read,
# once, and written as safetensors; the originals are deleted. For a while that takes 4 GB of disk space more.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/body
PY=$STAGE/.venv/bin/python
MODELS=$ROOT/models/body
CUDA=https://download.pytorch.org/whl/cu130
KIMODO=e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954
GEMX=4aef1452e5df171deff4f293c08e643eb450981e

[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --index-strategy unsafe-best-match --extra-index-url "$CUDA" -r "$ROOT/scripts/versions/body.txt"

code() { # address, commit, folder
  if [ "$(git -C "$3" rev-parse HEAD 2>/dev/null)" = "$2" ]; then return; fi
  mkdir -p "$3"
  [ -d "$3/.git" ] || { git -C "$3" init -q; git -C "$3" remote add origin "$1"; }
  git -C "$3" fetch -q --depth 1 origin "$2"
  git -C "$3" -c advice.detachedHead=false checkout -q FETCH_HEAD
}
get() { # sha256, address, target
  if [ -s "$3" ]; then return; fi
  mkdir -p "$(dirname "$3")"
  echo "$(basename "$3")"
  curl -fL -C - --retry 5 -sS -o "$3.part" "$2"
  if [ "$(sha256sum "$3.part" | cut -d' ' -f1)" != "$1" ]; then
    rm -f "${3:?}.part"
    echo "$(basename "$3") is not the file Selenarie was tested with, or it arrived damaged. Run this again." >&2
    exit 1
  fi
  mv "$3.part" "$3"
}
HF=https://huggingface.co

code https://github.com/nv-tlabs/kimodo "$KIMODO" "$STAGE/vendor/kimodo"
while read -r sum address file; do get "$sum" "$HF/$address" "$MODELS/$file"; done <<'EOF'
11ccdcb47db87ac30b63765b5e5154403026c4fbb52c19919d99d912ec454e19 nvidia/Kimodo-SOMA-RP-v1.2/resolve/0e3c89024d896064b6851201373f7834784a386b/LICENSE Kimodo-SOMA-RP-v1.2/LICENSE
82f1e9f44d0df517d8ebde03d2e9396fd0bf372360714757901c1d97a2626599 nvidia/Kimodo-SOMA-RP-v1.2/resolve/0e3c89024d896064b6851201373f7834784a386b/config.yaml Kimodo-SOMA-RP-v1.2/config.yaml
fdcef624140a12c0a4840192ce0b75cafb4e73228a893da3864b4a990d3e919e nvidia/Kimodo-SOMA-RP-v1.2/resolve/0e3c89024d896064b6851201373f7834784a386b/model.safetensors Kimodo-SOMA-RP-v1.2/model.safetensors
d42f35f8bb7ef52fdec66ae29c5cf590bd038f4f1aabd2d560d1d0f78663ed6f nvidia/Kimodo-SOMA-RP-v1.2/resolve/0e3c89024d896064b6851201373f7834784a386b/stats/motion/body/mean.npy Kimodo-SOMA-RP-v1.2/stats/motion/body/mean.npy
965bbad497726ef4e6c46b519827e2cbcb29f974214b25718d20a725b82279ed nvidia/Kimodo-SOMA-RP-v1.2/resolve/0e3c89024d896064b6851201373f7834784a386b/stats/motion/body/std.npy Kimodo-SOMA-RP-v1.2/stats/motion/body/std.npy
6c110980f9a0386e57a8c186f8eac7f55dc05bade92f44c4b391450ada598da1 nvidia/Kimodo-SOMA-RP-v1.2/resolve/0e3c89024d896064b6851201373f7834784a386b/stats/motion/global_root/mean.npy Kimodo-SOMA-RP-v1.2/stats/motion/global_root/mean.npy
fb15aeed7143f5f0754611f0acf5fa5f55d1f6492a49c23e490fc62f7bf11fb0 nvidia/Kimodo-SOMA-RP-v1.2/resolve/0e3c89024d896064b6851201373f7834784a386b/stats/motion/global_root/std.npy Kimodo-SOMA-RP-v1.2/stats/motion/global_root/std.npy
4c36e8e33d6d51e6c8206ac796a52b7b3a4da7f0dc49ebdbb4f130178e3e9d31 nvidia/Kimodo-SOMA-RP-v1.2/resolve/0e3c89024d896064b6851201373f7834784a386b/stats/motion/local_root/mean.npy Kimodo-SOMA-RP-v1.2/stats/motion/local_root/mean.npy
5f57b41f51ced7832cffa81702f6e04d8694e16475c184baec6c8be0e98c8dba nvidia/Kimodo-SOMA-RP-v1.2/resolve/0e3c89024d896064b6851201373f7834784a386b/stats/motion/local_root/std.npy Kimodo-SOMA-RP-v1.2/stats/motion/local_root/std.npy
b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9 Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/config.json Qwen3-Embedding-0.6B/config.json
8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5 Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/merges.txt Qwen3-Embedding-0.6B/merges.txt
0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/model.safetensors Qwen3-Embedding-0.6B/model.safetensors
253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0 Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/tokenizer_config.json Qwen3-Embedding-0.6B/tokenizer_config.json
def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/tokenizer.json Qwen3-Embedding-0.6B/tokenizer.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910 Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/vocab.json Qwen3-Embedding-0.6B/vocab.json
f629c5ce870ee4ab36db9b9351abe981495c73ca71982a77dcdfa95b59ff6bf2 ubaada/kimodo-qwen3-0.6b-adapter/resolve/96a6b9eb31a396d2c3600e874cada0a82a0ea94d/adapter.safetensors text-adapter/adapter.safetensors
8f4e78460bf10faad5ae709091c104a4aa94c3df405d290cba3563e4081808c6 ubaada/kimodo-qwen3-0.6b-adapter/resolve/96a6b9eb31a396d2c3600e874cada0a82a0ea94d/config.json text-adapter/config.json
EOF

if [ "${1:-}" = video ]; then
  code https://github.com/NVlabs/gem-x "$GEMX" "$STAGE/vendor/gem-x"
  OUT=$MODELS/GEM-X
  WEIGHTS=$HF/nvidia/GEM-X/resolve/b111f2dcf3ebcf57965fd53499cb645dfa5ba25c
  while read -r sum from to; do
    if [ -s "$OUT/$to.safetensors" ]; then continue; fi
    get "$sum" "$WEIGHTS/$from" "$OUT/$from"
    "$ROOT/scripts/capped.sh" "$PY" "$STAGE/gem_files.py" "$OUT/$from" "$OUT/$to.part"
    mv "$OUT/$to.part" "$OUT/$to.safetensors"
    rm "${OUT:?}/${from:?}"
  done <<'EOF'
e244d27f2834eb6382c5f6b9cbf2a38681b685514a1b2e86f8f3d2592d614959 body_s240000.ckpt pose
8e3eec71dbd6bb745eba8c6debe3e4b97bcfd1d01f300099f2eedf50b9a80c8e vitpose.pth points
c7790f4587e518bcea40cb8281c9be2233d37f6caa668835462542760dcf82aa motion_native77_e774_s292175.ckpt motion
EOF
  get b7719b634e0fc1f001005605d117d77448c8d4a110923149df58529c68112ed6 "$WEIGHTS/motion_stats_raw.npz" "$OUT/motion_stats_raw.npz"
  SOMA=$HF/nvidia/SOMA-X/resolve/d281db2d01553f7230c56e764cec00fe27ef23f7
  get 5829af4a5333abdba5ad449360b868faacee99d395971e62f35c0e7169432b63 "$SOMA/SOMA_neutral.npz" "$OUT/soma/SOMA_neutral.npz"
  get 9853e19ab51625ffaa7d9e7ccf0e443272c2740837604e6bacd66604e8edf509 "$SOMA/SOMA_procedural_transforms.json" "$OUT/soma/SOMA_procedural_transforms.json"
  get a952cb7bdf4ccd801e355d53122d395b985b69d0d9181439edad5081bb171856 "$SOMA/SOMA_template_rig.usda" "$OUT/soma/SOMA_template_rig.usda"
  get 21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f \
    https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx "$OUT/people.onnx"
fi
"$PY" -c 'import torch, transformers, soma; print("The skeleton models are ready.")'
"$ROOT/scripts/setup-done.sh" "$0" "$@"
