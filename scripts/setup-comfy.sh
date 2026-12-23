#!/usr/bin/env bash
# Set up the private ComfyUI that runs the splat models: core nodes only, in its own
# uv environment. Other ComfyUI folders on this computer are only read, never written.
# Safe to re-run; finished steps are skipped.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/comfy
COMFY=$STAGE/ComfyUI
PY=$STAGE/.venv/bin/python
MODELS=$ROOT/models/comfy
# Read-only extra model folders, used when they exist.
MAIN_COMFY_MODELS=${MAIN_COMFY_MODELS:-$HOME/ComfyUI/models}
ANAZURIE_MODELS=${ANAZURIE_MODELS:-$ROOT/../3DStudio/models/comfy}

COMFY_REPO=https://github.com/comfyanonymous/ComfyUI.git
COMFY_TAG=v0.48.2
TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130
FOLDERS="diffusion_models loras embeddings vae text_encoders clip_vision background_removal checkpoints"

say() { printf '\n== %s\n' "$*"; }

say "ComfyUI $COMFY_TAG"
[ -d "$COMFY/.git" ] || git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$COMFY_TAG" "$COMFY_REPO" "$COMFY"
echo "ComfyUI at $(git -C "$COMFY" describe --tags --always)"
[ -f "$COMFY/comfy_extras/nodes_triposplat.py" ] || { echo "This ComfyUI has no TripoSplat nodes." >&2; exit 1; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/comfy.txt" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/comfy.txt" -r "$COMFY/requirements.txt" \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --extra-index-url "$TORCH_INDEX"

# For the face finder of the splat step.
"$PY" -c 'import cv2' 2>/dev/null || uv pip install --python "$PY" --constraint "$ROOT/scripts/versions/comfy.txt" opencv-python-headless

say "Model search paths"
section() { # name, folder
  echo "$1:"
  echo "  base_path: $2"
  if [ "$1" = studio ]; then echo "  is_default: true"; fi
  for d in $FOLDERS; do echo "  $d: $d"; done
}
for d in $FOLDERS; do mkdir -p "$MODELS/$d"; done
{
  echo "# Written by scripts/setup-comfy.sh. Only the first folder is ever written to."
  section studio "$MODELS"
  printf 'studio_nodes:\n  base_path: %s\n  custom_nodes: nodes\n' "$STAGE"
  if [ -d "$ANAZURIE_MODELS" ]; then section anazurie "$(realpath "$ANAZURIE_MODELS")"; fi
  if [ -d "$MAIN_COMFY_MODELS" ]; then section main_comfyui "$MAIN_COMFY_MODELS"; fi
} > "$STAGE/extra_model_paths.yaml"
echo "wrote $STAGE/extra_model_paths.yaml"

say "Check"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available())"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
