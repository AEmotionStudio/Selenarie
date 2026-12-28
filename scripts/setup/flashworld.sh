#!/usr/bin/env bash
# Set up FlashWorld, which makes up everything around a single photo. It runs in the environment of
# scripts/setup/place.sh and measures with SHARP. Safe to re-run; finished steps are skipped, and a stopped download goes
# on where it was. It needs 36 GB of free disk space for a while and keeps 11 GB.
#
# What it fetches, and under which terms:
#   FlashWorld, code and weights (21 GB)    CC BY-NC-SA 4.0: for non-commercial use
#     https://github.com/imlixinyang/FlashWorld, https://huggingface.co/imlixinyang/FlashWorld
#   the picture model of Wan 2.2 (2.8 GB)   Apache-2.0
#     https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers
# The FlashWorld weights come as a pickle file, which can run code when it is opened. Only the numbers in it are read,
# once, and written as safetensors; the original is deleted. Of the code only the model is used, never its programs.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/scripts/common.sh"
PY=$ROOT/stages/place/.venv/bin/python
CODE=$ROOT/stages/place/vendor/FlashWorld
COMMIT=424db4487de308a39e5137afbe85e7568a96193f
OUT=$ROOT/models/place/flashworld
FLASH=https://huggingface.co/imlixinyang/FlashWorld/resolve/6a8e88c6f88678ac098e4c82675f0aee555d6e5d
WAN=https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/resolve/b8fff7315c768468a5333511427288870b2e9635

"$ROOT/scripts/setup/sharp.sh"
"$PY" -c 'import diffusers, einops' 2>/dev/null || "$ROOT/scripts/setup/place.sh"
code https://github.com/imlixinyang/FlashWorld "$COMMIT" "$CODE"
mkdir -p "$OUT"

get d996c340fe9a7df5d7371f76a7d8d6956f6c98256080074d8434fa5eeac11360 "$WAN/vae/config.json" "$OUT/vae.json"
get dc00d9866e72cf77db6b531aaa33be4dc7148fef9338442bd0ae9181f7075e9b "$WAN/transformer/config.json" "$OUT/transformer.json"
if [ ! -s "$OUT/pictures.safetensors" ]; then
  get 62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b "$WAN/vae/diffusion_pytorch_model.safetensors" "$OUT/vae.safetensors"
  (cd "$OUT" && capped "$PY" "$ROOT/stages/place/flashworld_files.py" vae.safetensors "$OUT")
  rm "$OUT/vae.safetensors"
fi
if [ ! -s "$OUT/transformer.safetensors" ] || [ ! -s "$OUT/splats.safetensors" ]; then
  get 610a09a11917ae112ea71f2f42291d5c8f11f54ae501ec14a8740f22da2540bd "$FLASH/model.ckpt" "$OUT/model.ckpt"
  capped "$PY" "$ROOT/stages/place/flashworld_files.py" "$OUT/model.ckpt" "$OUT"
  rm "$OUT/model.ckpt"
fi
echo "FlashWorld is ready."
"$ROOT/scripts/setup/done.sh" "$0" "$@"
