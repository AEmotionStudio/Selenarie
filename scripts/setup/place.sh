#!/usr/bin/env bash
# Set up the place stage: rooms and gardens from many photos. Safe to re-run; finished steps are skipped.
#
# What it fetches, and under which terms. There are no model weights: it works from your pictures alone.
#   COLMAP, as pycolmap (finds where the pictures were taken)   BSD-3-Clause
#   gsplat (fits the splats)                                    Apache-2.0
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
STAGE=$ROOT/stages/place
PY=$STAGE/.venv/bin/python

[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python "$PY" -r "$ROOT/scripts/versions/place.txt"
"$ROOT/scripts/setup/gsplat.sh" "$PY"

"$PY" -c 'import gsplat.csrc, pycolmap, scipy, PIL; print("The place stage is ready, with COLMAP", pycolmap.__version__)'
"$ROOT/scripts/setup/done.sh" "$0" "$@"
