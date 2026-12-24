#!/usr/bin/env bash
# Set up the private ComfyUI that runs the splat models: core nodes only, in its own
# uv environment. Other ComfyUI folders on this computer are only read, never written.
# Safe to re-run; finished steps are skipped.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/common.sh"
STAGE=$ROOT/stages/comfy
COMFY=$STAGE/ComfyUI
PY=$STAGE/.venv/bin/python

COMFY_REPO=https://github.com/comfyanonymous/ComfyUI.git
COMFY_VERSION=v0.48.2
COMFY_COMMIT=d17e3b67206f516a278a7b4b22bd312cdb0ec2ca
TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }

say "ComfyUI $COMFY_VERSION"
code "$COMFY_REPO" "$COMFY_COMMIT" "$COMFY"
[ -f "$COMFY/comfy_extras/nodes_triposplat.py" ] || { echo "This ComfyUI has no TripoSplat nodes." >&2; exit 1; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/comfy.txt" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/comfy.txt" -r "$COMFY/requirements.txt" \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --extra-index-url "$TORCH_INDEX"

# For the face finder of the splat step.
"$PY" -c 'import cv2' 2>/dev/null || uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/comfy.txt" opencv-python-headless

say "Model search paths"
"$ROOT/scripts/model-paths.sh"

say "Check"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available())"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
