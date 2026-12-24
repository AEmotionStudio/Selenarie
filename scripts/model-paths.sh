#!/usr/bin/env bash
# Write down where the models are: in models/folders.txt for Selenarie (stages/modelfiles.py and the server read it), and
# in stages/comfy/extra_model_paths.yaml for its private ComfyUI. scripts/studio.sh runs this at every start, so a moved
# folder or a new ComfyUI is noticed. Other ComfyUI folders on this computer are only read, never written.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/comfy
MODELS=$ROOT/models/comfy
LIST=$ROOT/models/folders.txt
# Read-only extra model folders, used when they exist.
MAIN_COMFY_MODELS=${MAIN_COMFY_MODELS:-$HOME/ComfyUI/models}
ANAZURIE_MODELS=${ANAZURIE_MODELS:-$ROOT/../3DStudio/models/comfy}
FOLDERS="diffusion_models loras embeddings vae text_encoders clip_vision background_removal checkpoints"

source "$ROOT/scripts/common.sh"
if [ -L "$ROOT/models" ] && [ ! -d "$ROOT/models" ]; then
  echo "The folder of the models, $(readlink "$ROOT/models"), is not there. Is its disk connected?" >&2
  exit 1
fi

# Links written by older versions name the folder where Selenarie was before.
before=$(sed -n '0,/^\//s|^\(/.*\)/models/comfy$|\1|p' "$LIST" 2>/dev/null || true)
if [ -z "$before" ]; then before=$(sed -n '0,/^  base_path: /s|^  base_path: \(.*\)/models/comfy$|\1|p' "$STAGE/extra_model_paths.yaml" 2>/dev/null || true); fi
if [ -n "$before" ] && [ "$before" != "$ROOT" ]; then
  places=("$ROOT/models/")
  for d in "$ROOT"/stages/*/vendor; do if [ -d "$d" ]; then places+=("$d"); fi; done
  { find "${places[@]}" -maxdepth 8 -name '.git' -prune -o -xtype l -print0 2>/dev/null || true; } | while IFS= read -r -d '' dead; do
    to=$(readlink "$dead")
    case $to in "$before"/*) link "$ROOT${to#"$before"}" "$dead" ;; esac
  done
fi

for d in $FOLDERS; do mkdir -p "$MODELS/$d"; done
others=()
if [ -d "$ANAZURIE_MODELS" ]; then others+=("$(realpath "$ANAZURIE_MODELS")"); fi
if [ -d "$MAIN_COMFY_MODELS" ]; then others+=("$(realpath -s "$MAIN_COMFY_MODELS")"); fi

{
  echo "# Written by scripts/model-paths.sh. Only the first folder is ever written to."
  printf '%s\n' "$MODELS" "${others[@]}"
} > "$LIST.part"
mv "$LIST.part" "$LIST"

section() { # name, folder
  echo "$1:"
  echo "  base_path: $2"
  if [ "$1" = studio ]; then echo "  is_default: true"; fi
  for d in $FOLDERS; do
    case $d in # ComfyUI's older names for two of them
      diffusion_models) printf '  %s: |\n    %s\n    unet\n' "$d" "$d" ;;
      text_encoders) printf '  %s: |\n    %s\n    clip\n' "$d" "$d" ;;
      *) echo "  $d: $d" ;;
    esac
  done
}
mkdir -p "$STAGE"
{
  echo "# Written by scripts/model-paths.sh. Only the first folder is ever written to."
  section studio "$MODELS"
  for i in "${!others[@]}"; do section "other_$i" "${others[$i]}"; done
} > "$STAGE/extra_model_paths.yaml.part"
mv "$STAGE/extra_model_paths.yaml.part" "$STAGE/extra_model_paths.yaml"
