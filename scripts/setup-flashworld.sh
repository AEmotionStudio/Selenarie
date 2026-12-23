#!/usr/bin/env bash
# Set up FlashWorld, which makes up everything around a single photo. It runs in the environment of
# scripts/setup-place.sh and measures with SHARP. Safe to re-run; finished steps are skipped, and a stopped download goes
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
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/stages/place/.venv/bin/python
CODE=$ROOT/stages/place/vendor/FlashWorld
COMMIT=424db4487de308a39e5137afbe85e7568a96193f
OUT=$ROOT/models/place/flashworld
FLASH=https://huggingface.co/imlixinyang/FlashWorld/resolve/6a8e88c6f88678ac098e4c82675f0aee555d6e5d
WAN=https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/resolve/b8fff7315c768468a5333511427288870b2e9635

"$ROOT/scripts/setup-sharp.sh"
"$PY" -c 'import diffusers, einops' 2>/dev/null || "$ROOT/scripts/setup-place.sh"
if [ ! -f "$CODE/models/transformer_wan.py" ]; then
  mkdir -p "$(dirname "$CODE")"
  [ -d "$CODE/.git" ] || git clone --filter=blob:none --no-checkout https://github.com/imlixinyang/FlashWorld "$CODE"
  git -C "$CODE" checkout -q "$COMMIT"
fi
mkdir -p "$OUT"

get() { # address, sha256, target
  if [ -s "$3" ]; then return; fi
  echo "$(basename "$3")"
  curl -fL -C - --retry 5 -sS -o "$3.part" "$1"
  if [ "$(sha256sum "$3.part" | cut -d' ' -f1)" != "$2" ]; then
    rm -f "$3.part"
    echo "$(basename "$3") is not the file Selenarie was tested with, or it arrived damaged. Run this again." >&2
    exit 1
  fi
  mv "$3.part" "$3"
}
get "$WAN/vae/config.json" d996c340fe9a7df5d7371f76a7d8d6956f6c98256080074d8434fa5eeac11360 "$OUT/vae.json"
get "$WAN/transformer/config.json" dc00d9866e72cf77db6b531aaa33be4dc7148fef9338442bd0ae9181f7075e9b "$OUT/transformer.json"
if [ ! -s "$OUT/pictures.safetensors" ]; then
  get "$WAN/vae/diffusion_pytorch_model.safetensors" 62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b "$OUT/vae.safetensors"
  (cd "$OUT" && "$PY" "$ROOT/stages/place/flashworld_files.py" vae.safetensors "$OUT")
  rm "$OUT/vae.safetensors"
fi
if [ ! -s "$OUT/transformer.safetensors" ] || [ ! -s "$OUT/splats.safetensors" ]; then
  get "$FLASH/model.ckpt" 610a09a11917ae112ea71f2f42291d5c8f11f54ae501ec14a8740f22da2540bd "$OUT/model.ckpt"
  "$ROOT/scripts/capped.sh" "$PY" "$ROOT/stages/place/flashworld_files.py" "$OUT/model.ckpt" "$OUT"
  rm "$OUT/model.ckpt"
fi
echo "FlashWorld is ready."
"$ROOT/scripts/setup-done.sh" "$0" "$@"
