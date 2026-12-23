#!/usr/bin/env bash
# Set up NeoVerse's reconstructor, which turns a short video into a scene that moves. It runs in the environment of
# scripts/setup-place.sh. Safe to re-run; finished steps are skipped, and a stopped download goes on where it was. It needs 11 GB of free disk space for a while and keeps 3.5 GB.
#
# What it fetches, and under which terms:
#   NeoVerse, code and the weights of its reconstructor (6 GB)   Apache-2.0
#     https://github.com/IamCreateAI/NeoVerse, https://huggingface.co/Yuppie1204/NeoVerse
# The weights come as a pickle file, which can run code when it is opened. Only the numbers in it are read, once, and
# written as safetensors; the original is deleted. Of the code only the model is used, never its programs, and the large
# video model that belongs to it is not fetched.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/stages/place/.venv/bin/python
CODE=$ROOT/stages/place/vendor/NeoVerse
COMMIT=bb97880d3f6d5cb06b2fcccc8ca889e0988daa4d
OUT=$ROOT/models/place/neoverse.safetensors
URL=https://huggingface.co/Yuppie1204/NeoVerse/resolve/d6d6990358b088c960175243a33a45ba38ecf1de/reconstructor.ckpt
SUM=fd87ca703cf026c19e345e08f68292ae5a43e34d77ff20c7b49b78907e10f5c9

"$PY" -c 'import einops, gsplat, safetensors, scipy' 2>/dev/null || "$ROOT/scripts/setup-place.sh"
if [ ! -f "$CODE/diffsynth/auxiliary_models/worldmirror/models/models/visual_transformer.py" ]; then
  mkdir -p "$(dirname "$CODE")"
  [ -d "$CODE/.git" ] || git clone --filter=blob:none --no-checkout https://github.com/IamCreateAI/NeoVerse "$CODE"
  # Its example videos are large and not needed.
  git -C "$CODE" sparse-checkout set --no-cone '/LICENSE.txt' '/README.md' '/diffsynth/auxiliary_models/worldmirror/'
  git -C "$CODE" checkout -q "$COMMIT"
fi
# Which splat belongs to which moment is written down by the motion stage. That needs little; scripts/setup-motion.sh adds the rest when it is run.
MOTION=$ROOT/stages/motion/.venv
[ -x "$MOTION/bin/python" ] || uv venv --python 3.12 "$MOTION"
"$MOTION/bin/python" -c 'import numpy, scipy, PIL' 2>/dev/null || uv pip install --python "$MOTION/bin/python" numpy scipy pillow
mkdir -p "$(dirname "$OUT")"
if [ ! -s "$OUT" ]; then
  if [ ! -s "$OUT.ckpt" ]; then
    echo "reconstructor.ckpt (6 GB)"
    curl -fL -C - --retry 5 -sS -o "$OUT.download" "$URL"
    mv "$OUT.download" "$OUT.ckpt"
  fi
  if [ "$(sha256sum "$OUT.ckpt" | cut -d' ' -f1)" != "$SUM" ]; then
    rm -f "$OUT.ckpt"
    echo "The weights are not the file Selenarie was tested with, or they arrived damaged. Run this again." >&2
    exit 1
  fi
  "$ROOT/scripts/capped.sh" "$PY" -I -c 'import sys, torch
from safetensors.torch import save_file
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True)
names = {"gs_renderer.gs_head_dynamic.": "splats."}
used = ("visual_geometry_transformer.", "cam_head.", "gs_head.", "velocity_fwd_head.", "velocity_bwd_head.", *names)
out = {}
for key, value in state.items():
    if key.startswith(used):
        for old, new in names.items():
            key = key.replace(old, new) if key.startswith(old) else key
        half = key.startswith("visual_geometry_transformer.")
        out[key] = value.to(torch.bfloat16 if half else value.dtype).contiguous().clone()
save_file(out, sys.argv[2])' "$OUT.ckpt" "$OUT.part"
  mv "$OUT.part" "$OUT"
  rm "$OUT.ckpt"
fi
echo "NeoVerse is ready."
"$ROOT/scripts/setup-done.sh" "$0" "$@"
