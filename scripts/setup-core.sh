#!/usr/bin/env bash
# Set up the Python environment that most steps share: cut-out, splats, clean-up, film, export and the downloads.
# Safe to re-run; finished steps are skipped.
#
# What it fetches: Python packages, among them PyTorch and NVIDIA's CUDA libraries, each under its publisher's licence.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/scripts/common.sh"
STAGE=$ROOT/stages/core
PY=$STAGE/.venv/bin/python
VERSIONS=$ROOT/scripts/versions/core.txt
TORCH_INDEX=https://download.pytorch.org/whl/cu130

say() { printf '\n== %s\n' "$*"; }

say "Python environment"
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
grep '^torch==\|^torchvision==' "$VERSIONS" | uv pip install --python "$PY" --constraint "$VERSIONS" -r - --index-url "$TORCH_INDEX"
uv pip install --python "$PY" -r "$VERSIONS" --extra-index-url "$TORCH_INDEX"

say "Model search paths"
"$ROOT/scripts/model-paths.sh"

say "Check"
"$PY" -c "import torch, torchvision, transformers, cv2, av, scipy; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available())"
"$ROOT/scripts/setup-done.sh" "$0" "$@"
