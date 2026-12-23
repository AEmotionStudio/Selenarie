#!/usr/bin/env bash
# Set up ZipSplat, which makes a place from a few photos at once. It runs in the environment of scripts/setup-place.sh.
# Safe to re-run; finished steps are skipped, and a stopped download goes on where it was.
#
# What it fetches, and under which terms:
#   ZipSplat, code             Apache-2.0
#     https://github.com/cvg/ZipSplat
#   ZipSplat, weights (6 GB)   CC BY-NC 4.0: for non-commercial use only
#     https://huggingface.co/veichta/zipsplat
# The weights come as a pickle file, which can run code when it is opened. Only the numbers in it are read, once, and
# written as safetensors (3.3 GB); the original is deleted.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/stages/place/.venv/bin/python
CODE=$ROOT/stages/place/vendor/ZipSplat
COMMIT=73ab63f048fcc15ee54ada4ef9cdd79b925611a8
OUT=$ROOT/models/place/zipsplat.safetensors
URL=https://huggingface.co/veichta/zipsplat/resolve/35733db63a77d6b2b88389a5979383a3403abd84/zipsplat-da3g-504.tar
SUM=85d28887dbaee3f2116cf464ab0a15053a40b2f88bff69aa09e7b0f6fda46fd4

"$PY" -c 'import gsplat.csrc, einops, tqdm, triton, safetensors, plyfile' 2>/dev/null || "$ROOT/scripts/setup-place.sh"
if [ ! -f "$CODE/zipsplat/predictor.py" ]; then
  mkdir -p "$(dirname "$CODE")"
  [ -d "$CODE/.git" ] || git clone --filter=blob:none --no-checkout https://github.com/cvg/ZipSplat "$CODE"
  git -C "$CODE" checkout -q "$COMMIT"
fi
mkdir -p "$(dirname "$OUT")"
if [ ! -s "$OUT" ]; then
  echo "zipsplat-da3g-504.tar (6 GB)"
  curl -fL -C - --retry 5 -sS -o "$OUT.tar" "$URL"
  if [ "$(sha256sum "$OUT.tar" | cut -d' ' -f1)" != "$SUM" ]; then
    rm -f "$OUT.tar"
    echo "The weights are not the file Selenarie was tested with, or they arrived damaged. Run this again." >&2
    exit 1
  fi
  "$PY" "$ROOT/stages/place/zipsplat_files.py" "$OUT.tar" "$OUT"
  rm "$OUT.tar"
fi
echo "ZipSplat is ready."
"$ROOT/scripts/setup-done.sh" "$0" "$@"
