#!/usr/bin/env bash
# Set up BEN3 for the cut-out stage: cuts the object out of its background.
# Safe to re-run; finished steps are skipped. It runs in ComfyUI's
# Python environment, so run scripts/setup-comfy.sh first.
#
# What it fetches, and under which terms:
#   BEN3's code                https://github.com/PramaLLC/BEN3 (MIT, says its README)
#   BEN3's weights, 0.5 GB     https://huggingface.co/PramaLLC/BEN3
#     MIT, "subject to applicable third-party licensing terms". They contain
#     Meta's DINOv3, which has a licence of its own.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/cutout
PY=$STAGE/.venv/bin/python
CODE=$STAGE/vendor/ben3
WEIGHTS=$STAGE/vendor/ben3_model/ben3.safetensors
export HF_HUB_CACHE=${HF_HUB_CACHE:-$ROOT/models/hf/hub}

# Pinned sources. Change these deliberately, then re-run. The code was read at this commit.
CODE_REPO=https://github.com/PramaLLC/BEN3.git
CODE_COMMIT=4187bdda0c63b1d294a1d695f226b1ef683c4c8f
MODEL_REPO=PramaLLC/BEN3
MODEL_REVISION=65375e59851e9ce58ca5033bfa44f4ff75aa00d5
MODEL_SHA256=07f3d2081eed076edc66ee9fd70531f507f6b9ee6d56e9ebc0627889b6d5dc9e

say() { printf '\n== %s\n' "$*"; }

[ -x "$PY" ] || { echo "ComfyUI's Python environment is missing; run scripts/setup-comfy.sh first" >&2; exit 1; }

say "Python packages"
"$PY" -c 'import cv2' 2>/dev/null || uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/comfy.txt" opencv-python-headless

say "BEN3's code"
if [ ! -d "$CODE/.git" ]; then
  mkdir -p "$CODE"
  git -C "$CODE" init --quiet
  git -C "$CODE" remote add origin "$CODE_REPO"
fi
if [ "$(git -C "$CODE" rev-parse HEAD 2>/dev/null)" != "$CODE_COMMIT" ]; then
  git -C "$CODE" fetch --quiet --depth 1 origin "$CODE_COMMIT"
  git -C "$CODE" -c advice.detachedHead=false checkout --quiet FETCH_HEAD
fi
echo "ben3 at $(git -C "$CODE" rev-parse --short HEAD)"

say "Weights (0.5 GB; skipped when already present)"
if [ ! -e "$WEIGHTS" ]; then
  got=$("$PY" "$ROOT/scripts/fetch.py" "$MODEL_REPO" ben3.safetensors "$MODEL_REVISION" "$MODEL_SHA256")
  mkdir -p "$(dirname "$WEIGHTS")"
  ln -sfn "$got" "$WEIGHTS"
fi
echo "$WEIGHTS"

say "Check"
"$PY" - "$ROOT/stages" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import cutlib
cutlib._ben3("cpu")
print("BEN3 is ready")
EOF
"$ROOT/scripts/setup-done.sh" "$0" "$@"
