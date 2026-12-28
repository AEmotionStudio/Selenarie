#!/usr/bin/env bash
# Set up ZipSplat, which makes a place from a few photos at once. It runs in the environment of scripts/setup/place.sh.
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
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/scripts/common.sh"
PY=$ROOT/stages/place/.venv/bin/python
CODE=$ROOT/stages/place/vendor/ZipSplat
COMMIT=73ab63f048fcc15ee54ada4ef9cdd79b925611a8
OUT=$ROOT/models/place/zipsplat.safetensors
URL=https://huggingface.co/veichta/zipsplat/resolve/35733db63a77d6b2b88389a5979383a3403abd84/zipsplat-da3g-504.tar
SUM=85d28887dbaee3f2116cf464ab0a15053a40b2f88bff69aa09e7b0f6fda46fd4

"$PY" -c 'import gsplat.csrc, einops, tqdm, triton, safetensors, plyfile' 2>/dev/null || "$ROOT/scripts/setup/place.sh"
code https://github.com/cvg/ZipSplat "$COMMIT" "$CODE"
mkdir -p "$(dirname "$OUT")"
if [ ! -s "$OUT" ]; then
  echo "zipsplat-da3g-504.tar (6 GB)"
  if [ -e "$OUT.tar" ]; then mv "$OUT.tar" "$OUT.tar.part"; fi # not checked yet, or left by an older version
  get "$SUM" "$URL" "$OUT.tar"
  capped "$PY" "$ROOT/stages/place/zipsplat_files.py" "$OUT.tar" "$OUT"
  rm "$OUT.tar"
fi
echo "ZipSplat is ready."
"$ROOT/scripts/setup/done.sh" "$0" "$@"
