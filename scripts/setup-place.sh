#!/usr/bin/env bash
# Set up the place stage: rooms and gardens from many photos. Safe to re-run; finished steps are skipped.
#
# What it fetches, and under which terms. There are no model weights: it works from your pictures alone.
#   COLMAP, as pycolmap (finds where the pictures were taken)   BSD-3-Clause
#   gsplat (fits the splats)                                    Apache-2.0
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/place
PY=$STAGE/.venv/bin/python
WHEEL=gsplat-1.6.0-cp312-cp312-linux_x86_64.whl
BUILT_FOR=8.9 # RTX 40

[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python "$PY" -r "$ROOT/scripts/versions/place.txt"

# gsplat has to fit this computer: the wheel that comes along was built for cards of one generation. scripts/setup-motion.sh may have built another.
fits() { "$PY" -c 'import sys, torch; sys.exit("%d.%d" % torch.cuda.get_device_capability() != sys.argv[1])' "$BUILT_FOR" 2>/dev/null; }
works() { "$PY" -c 'import torch, gsplat.csrc' 2>/dev/null; }
if ! works && [ -f "$ROOT/stages/motion/wheels/$WHEEL" ]; then uv pip install --python "$PY" --no-deps "$ROOT/stages/motion/wheels/$WHEEL"; fi
if ! works && [ -f "$ROOT/vendor/wheels/$WHEEL" ] && fits; then uv pip install --python "$PY" --no-deps "$ROOT/vendor/wheels/$WHEEL"; fi
if ! works; then
  export CUDA_HOME=${CUDA_HOME:-/opt/cuda} MAX_JOBS=${MAX_JOBS:-2}
  export PATH=$CUDA_HOME/bin:$PATH
  command -v nvcc >/dev/null || {
    echo "There is no ready-made gsplat for this computer, and building it needs NVIDIA's CUDA toolkit 13 (nvcc)." >&2; exit 1; }
  echo "No ready-made gsplat for this computer: building it. This takes about three hours and keeps the processor busy."
  uv pip install --python "$PY" pip wheel setuptools
  mkdir -p "$ROOT/stages/motion/wheels"
  STUDIO_MEM_MAX=${STUDIO_MEM_MAX:-12G} "$ROOT/scripts/capped.sh" "$PY" -m pip wheel --no-build-isolation --no-deps --no-binary gsplat \
    -w "$ROOT/stages/motion/wheels" gsplat==1.6.0
  uv pip install --python "$PY" --no-deps --reinstall "$ROOT"/stages/motion/wheels/gsplat-*.whl
fi

"$PY" -c 'import gsplat.csrc, pycolmap, scipy, PIL; print("The place stage is ready, with COLMAP", pycolmap.__version__)'
"$ROOT/scripts/setup-done.sh" "$0" "$@"
