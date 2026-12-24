#!/usr/bin/env bash
# Set up ActionMeshV2 for the motion stage: makes a splat follow a video.
# Safe to re-run; finished steps are skipped. Run scripts/setup-comfy.sh first.
#
# What it fetches, and under which terms:
#   ActionMeshV2, code and weights (10.5 GB)   FAIR Noncommercial Research License, results included
#     https://github.com/facebookresearch/actionmeshv2, https://huggingface.co/facebook/ActionMeshV2
#   DINOv2 large (1.2 GB)                      Apache-2.0
#   parts of TripoSplat (1.6 GB)               MIT
#   gsplat, built for this version of PyTorch  Apache-2.0
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/common.sh"
STAGE=$ROOT/stages/motion
PY=$STAGE/.venv/bin/python
COMFY_PY=$ROOT/stages/comfy/.venv/bin/python
CODE=$STAGE/vendor/actionmeshv2
MODELS=$ROOT/models/motion
VERSIONS=$ROOT/scripts/versions/motion.txt

# Pinned sources. Change these deliberately, then re-run. The three submodules are pinned by the commit itself.
CODE_REPO=https://github.com/facebookresearch/actionmeshv2.git
CODE_COMMIT=faa3d3c092b989f65af71afe911b18751c54abd8
TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1
TORCH_INDEX=https://download.pytorch.org/whl/cu130
AM=(facebook/ActionMeshV2 72506f48bfa2f7179dd31c2f8cca6eafd29d113c)
DINO=(facebook/dinov2-large 47b73eefe95e8d44ec3623f8890bd894b6ea2d6c)
TS=(VAST-AI/TripoSplat 56a96e603204ec410c4da60c13ea4fa09a2169a9)

say() { printf '\n== %s\n' "$*"; }

[ -x "$COMFY_PY" ] || { echo "ComfyUI's Python environment is missing; run scripts/setup-comfy.sh first" >&2; exit 1; }

say "ActionMeshV2's code"
code "$CODE_REPO" "$CODE_COMMIT" "$CODE"
git -C "$CODE" submodule update --quiet --init --depth 1
echo "actionmeshv2 at $(git -C "$CODE" rev-parse --short HEAD)"

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
grep -v '^gsplat\|^torch==\|^torchvision==' "$VERSIONS" | uv pip install --python "$PY" -r - --extra-index-url "$TORCH_INDEX"

say "gsplat"
"$ROOT/scripts/setup-gsplat.sh" "$PY"

say "Weights (13 GB; skipped when already present)"
fetch() { # repo, revision, file, sha256, target folder
  local target=$5/$3
  if [ -e "$target" ]; then return; fi
  local got
  got=$("$COMFY_PY" "$ROOT/scripts/fetch.py" "$1" "$3" "$2" "$4" | tail -n 1)
  link "$got" "$target"
  echo "$target"
}
small() { # the same for a small text file, which has no checksum in the list
  local target=$4/$3
  if [ -e "$target" ]; then return; fi
  mkdir -p "$(dirname "$target")"
  curl -sfL --retry 3 -o "$target.part" "https://huggingface.co/$1/resolve/$2/$3"
  mv "$target.part" "$target"
}
for f in config.json LICENSE.txt motion_diffusion_model/config.json gaussians/decoupler/config.json gaussians/coupler/config.json; do small "${AM[@]}" "$f" "$MODELS/ActionMeshV2"; done
for f in config.json preprocessor_config.json; do small "${DINO[@]}" "$f" "$MODELS/dinov2-large"; done
fetch "${AM[@]}" motion_diffusion_model/model.safetensors 7320dc0d22ead951fffacf251db242cb2ab83f44f9e8b94554cd3d95ad7c6d95 "$MODELS/ActionMeshV2"
fetch "${AM[@]}" gaussians/decoupler/model.safetensors 94fe05d6fda677c52671efe286c63972ce7614372199608ceb70bce5a2b1f1ac "$MODELS/ActionMeshV2"
fetch "${AM[@]}" gaussians/coupler/model.safetensors e288b37b3160f7b1bc0c60bbc1639d02893874a328013d938db9494662babfd0 "$MODELS/ActionMeshV2"
fetch "${DINO[@]}" model.safetensors 399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23 "$MODELS/dinov2-large"
# TripoSplat's own flux2-vae: ComfyUI's file of that name is another one.
fetch "${TS[@]}" vae/flux2-vae.safetensors d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5 "$MODELS/TripoSplat"
fetch "${TS[@]}" vae/triposplat_vae_encoder_fp16.safetensors 602625a8027b9ed48c6bb817f773b70877038f05349c71be1117c1fca7e2ded7 "$MODELS/TripoSplat"
# These two may be in a ComfyUI folder already.
"$COMFY_PY" - "$ROOT" "$MODELS/TripoSplat" <<'EOF'
import sys
from pathlib import Path
root, target = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(root / "stages"), str(root / "scripts")]
from comfylib import find_model_path
from fetch import link as name_it
for folder, name in (("vae", "triposplat_vae_decoder_fp16.safetensors"), ("clip_vision", "dino_v3_vit_h.safetensors")):
    link, found = target / folder / name, find_model_path(folder, name)
    if found and not link.exists():
        name_it(found, link)
EOF
fetch "${TS[@]}" vae/triposplat_vae_decoder_fp16.safetensors ed0d0c3d43b599e326845d0ec70f3cf77be9a55e2d97627ac3b34d2830763cc8 "$MODELS/TripoSplat"
fetch "${TS[@]}" clip_vision/dino_v3_vit_h.safetensors a29ef35101a16966972a0d50732a6f3a608ff7cfffb2afa9bbe9007cb842cc53 "$MODELS/TripoSplat"

say "Check"
PYTHONPATH=$CODE:$CODE/third_party/TripoSG "$PY" -c "import gsplat.csrc, actionmeshv2.pipeline; print('ActionMeshV2 is ready')"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
