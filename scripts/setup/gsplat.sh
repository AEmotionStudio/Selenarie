#!/usr/bin/env bash
# Put gsplat into a Python environment that has PyTorch. The setup scripts of the place and motion stages run this.
# The one in vendor/wheels is for the RTX 20 to 50 series (and GTX 16) on Ubuntu 22.04 or anything as new. For other
# cards it is built here, which needs NVIDIA's CUDA toolkit 13.
#
#   scripts/setup/gsplat.sh <the environment's python>
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY=$1
OWN=$ROOT/stages/motion/wheels

# The generation of the card, such as 8.9. Without a card there is nothing to build for, and the ready-made one is taken.
card=$("$PY" -c 'import torch
print("%d.%d" % torch.cuda.get_device_capability() if torch.cuda.is_available() else "")')
# Loads, and for this card: it draws one splat. A card that other programs have filled says nothing against it.
works() {
  "$PY" - 2>/dev/null <<'END'
import torch
import gsplat.csrc
from gsplat import rasterization
if torch.cuda.is_available():
    try:
        one = lambda *v: torch.tensor([v], device="cuda", dtype=torch.float32)
        lens = torch.tensor([[[50.0, 0, 16], [0, 50, 16], [0, 0, 1]]], device="cuda")
        picture, cover, _ = rasterization(one(0, 0, 2), one(1, 0, 0, 0), one(0.1, 0.1, 0.1), torch.ones(1, device="cuda"), one(1, 0, 0), torch.eye(4, device="cuda")[None], lens, 32, 32)
        assert cover[0, 16, 16, 0] > 0.5 and picture[0, 16, 16, 0] > 0.5
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
END
}
add() { if [ -f "$1" ]; then uv pip install --python "$PY" --no-deps --reinstall "$1"; fi; }

works && exit 0
for wheel in "$ROOT"/vendor/wheels/gsplat-*.whl "$OWN"/gsplat-*.whl; do
  add "$wheel"
  works && exit 0
done
if ! command -v nvcc >/dev/null && [ ! -x "${CUDA_HOME:-/opt/cuda}/bin/nvcc" ]; then
  echo "The ready-made gsplat does not work on this computer (graphics card of generation ${card:-unknown}); building one for it needs NVIDIA's CUDA toolkit 13 (nvcc)." >&2
  # What Python says about it helps whoever looks into it.
  "$PY" -c 'import torch, gsplat.csrc' || true
  exit 1
fi
echo "The ready-made gsplat does not work on this computer: building one. That takes ten minutes to an hour and keeps the processor busy."
CARDS=${CARDS:-$card} "$ROOT/scripts/build-wheels.sh" "$PY" "$OWN"
for wheel in "$OWN"/gsplat-*.whl; do add "$wheel"; done
works || { echo "gsplat was built, but it does not work here:" >&2; "$PY" -c 'import torch, gsplat.csrc' || true; exit 1; }
