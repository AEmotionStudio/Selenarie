#!/usr/bin/env bash
# Write down for ComfyUI where the models are. scripts/setup-comfy.sh runs this, and scripts/studio.sh when the folder of
# Selenarie has been moved. Other ComfyUI folders on this computer are only read, never written.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/comfy
MODELS=$ROOT/models/comfy
# Read-only extra model folders, used when they exist.
MAIN_COMFY_MODELS=${MAIN_COMFY_MODELS:-$HOME/ComfyUI/models}
ANAZURIE_MODELS=${ANAZURIE_MODELS:-$ROOT/../3DStudio/models/comfy}
FOLDERS="diffusion_models loras embeddings vae text_encoders clip_vision background_removal checkpoints"

source "$ROOT/scripts/common.sh"

# Links written by older versions name the folder where Selenarie was before.
before=$(sed -n '0,/^  base_path: /s|^  base_path: \(.*\)/models/comfy$|\1|p' "$STAGE/extra_model_paths.yaml" 2>/dev/null || true)
if [ -n "$before" ] && [ "$before" != "$ROOT" ]; then
  find "$ROOT/models/" "$ROOT"/stages/*/vendor -maxdepth 8 -name '.git' -prune -o -xtype l -print0 2>/dev/null | while IFS= read -r -d '' dead; do
    to=$(readlink "$dead")
    case $to in "$before"/*) link "$ROOT${to#"$before"}" "$dead" ;; esac
  done
fi

section() { # name, folder
  echo "$1:"
  echo "  base_path: $2"
  if [ "$1" = studio ]; then echo "  is_default: true"; fi
  for d in $FOLDERS; do echo "  $d: $d"; done
}
for d in $FOLDERS; do mkdir -p "$MODELS/$d"; done
{
  echo "# Written by scripts/model-paths.sh. Only the first folder is ever written to."
  section studio "$MODELS"
  printf 'studio_nodes:\n  base_path: %s\n  custom_nodes: nodes\n' "$STAGE"
  if [ -d "$ANAZURIE_MODELS" ]; then section anazurie "$(realpath "$ANAZURIE_MODELS")"; fi
  if [ -d "$MAIN_COMFY_MODELS" ]; then section main_comfyui "$MAIN_COMFY_MODELS"; fi
} > "$STAGE/extra_model_paths.yaml.part"
mv "$STAGE/extra_model_paths.yaml.part" "$STAGE/extra_model_paths.yaml"
echo "wrote $STAGE/extra_model_paths.yaml"
