#!/usr/bin/env bash
# Set up SHARP, which makes a place from a single photo. It runs in the environment of scripts/setup/place.sh.
# Safe to re-run; finished steps are skipped, and a stopped download goes on where it was.
#
# What it fetches, and under which terms:
#   SHARP, code                Apple Software License
#     https://github.com/apple/ml-sharp
#   SHARP, weights (2.8 GB)    Apple Machine Learning Research Model License: for non-commercial research only
#     https://huggingface.co/apple/Sharp
# The weights come as a pickle file, which can run code when it is opened. Only the numbers in it are read, once, and
# written as safetensors; the original is deleted. When your ComfyUI has them already, those are used.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/scripts/common.sh"
PY=$ROOT/stages/place/.venv/bin/python
CODE=$ROOT/stages/place/vendor/ml-sharp
COMMIT=aed6527499ef91cba3b54c18d49a870f25947190
OUT=$ROOT/models/place/sharp.safetensors
THEIRS_SUM=1fae99cd7c6bb888a91f5f6e2cca0dd8673fe1680c8f724f0b784ac2626e21b8
URL=https://huggingface.co/apple/Sharp/resolve/50753d96c1f7ad0bae4184ddfb6aa98bca975f29/sharp_2572gikvuh.pt
SUM=94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d

"$PY" -c 'import timm, torchvision, safetensors, plyfile' 2>/dev/null || "$ROOT/scripts/setup/place.sh"
code https://github.com/apple/ml-sharp "$COMMIT" "$CODE"
mkdir -p "$(dirname "$OUT")"
THEIRS=$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from modelfiles import find_model_path; print(find_model_path("sharp", "sharp.safetensors") or "")' "$ROOT/stages")
if [ ! -s "$OUT" ] && [ -f "$THEIRS" ] && [ "$(sha256sum "$THEIRS" | cut -d' ' -f1)" = "$THEIRS_SUM" ]; then
  echo "Using the weights in $THEIRS"
  link "$THEIRS" "$OUT"
fi
if [ ! -s "$OUT" ]; then
  echo "sharp_2572gikvuh.pt (2.8 GB)"
  if [ -e "$OUT.pt" ]; then mv "$OUT.pt" "$OUT.pt.part"; fi # not checked yet, or left by an older version
  get "$SUM" "$URL" "$OUT.pt"
  capped "$PY" -I -c 'import sys, torch
from safetensors.torch import save_file
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
save_file({k: v.contiguous().clone() for k, v in state.items()}, sys.argv[2])' "$OUT.pt" "$OUT.part"
  mv "$OUT.part" "$OUT"
  rm "$OUT.pt"
fi
echo "SHARP is ready."
"$ROOT/scripts/setup/done.sh" "$0" "$@"
