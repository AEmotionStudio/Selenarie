#!/usr/bin/env bash
# Set up 4DAnyone, which turns a video of one person into a splat that moves as they did, clothes and hair included. It
# runs in the environment of scripts/setup-place.sh, and needs GEM-X (scripts/setup-body.sh video) and BEN3
# (scripts/setup-ben3.sh). Safe to re-run; finished steps are skipped, and a stopped download goes on where it was.
# It needs 28 GB of free disk space for a while and keeps 13 GB.
#
# What it fetches, and under which terms:
#   4DAnyone, code and weights (12.3 GB)            Apache-2.0
#     https://github.com/robbyant-research/4DAnyone, https://huggingface.co/AntResearch/4DAnyone
#     The names and order of the body's points in its code are from Meta's Sapiens2, under the Sapiens2 License.
#   its four-step part, Wan2.2-TI2V-5B-Turbo (0.3 GB)   CC BY-NC-SA 4.0: for non-commercial use only
#   Wan2.2's film coder (2.8 GB) and the words it is asked with   Apache-2.0
#   TAEHV, a small decoder (23 MB)                  MIT
#     https://github.com/madebyollin/taehv
# The film coder comes as a pickle file, which can run code when it is opened. Only the numbers in it are read, once, and
# the half that is needed is written as safetensors; the original is deleted. Its body model SMPL-X and GVHMR, which
# need a registration, are not used: GEM-X stands in for both.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/stages/place/.venv/bin/python
VENDOR=$ROOT/stages/place/vendor
OUT=$ROOT/models/place/4danyone
HF=https://huggingface.co/AntResearch/4DAnyone/resolve/4c80e87b805a5f8461cf339cdbe2fb4249e585aa/4danyone

"$PY" -c 'import einops, gsplat.csrc, safetensors, scipy' 2>/dev/null || "$ROOT/scripts/setup-place.sh"
uv pip install --python "$PY" -r "$ROOT/scripts/versions/filmed.txt"

code() { # address, commit, folder, and which files, when not all
  if [ "$(git -C "$3" rev-parse HEAD 2>/dev/null)" = "$2" ]; then return; fi
  mkdir -p "$3"
  [ -d "$3/.git" ] || { git -C "$3" init -q; git -C "$3" remote add origin "$1"; }
  if [ $# -gt 3 ]; then git -C "$3" sparse-checkout set --no-cone "${@:4}"; fi
  git -C "$3" fetch -q --depth 1 --filter=blob:none origin "$2"
  git -C "$3" -c advice.detachedHead=false checkout -q FETCH_HEAD
}
get() { # sha256, address, target
  if [ ! -s "$3" ]; then
    echo "$(basename "$2")"
    curl -fL -C - --retry 5 -sS -o "$3.part" "$2"
    mv "$3.part" "$3"
  fi
  if [ "$(sha256sum "$3" | cut -d' ' -f1)" != "$1" ]; then
    rm -f "${3:?}"
    echo "$(basename "$2") is not the file Selenarie was tested with, or it arrived damaged. Run this again." >&2
    exit 1
  fi
}
code https://github.com/robbyant-research/4DAnyone 7b297a117221b30f51722551bb6114e24b814e27 "$VENDOR/4DAnyone"
code https://github.com/madebyollin/taehv 9055eee0391548d1787938d040a161cbe396bf98 "$VENDOR/taehv" /LICENSE /taehv.py /safetensors/taew2_2.safetensors # its example films are large

# Which splat belongs to which moment is written down by the motion stage. That needs little; scripts/setup-motion.sh adds the rest when it is run.
MOTION=$ROOT/stages/motion/.venv
[ -x "$MOTION/bin/python" ] || uv venv --python 3.12 "$MOTION"
"$MOTION/bin/python" -c 'import numpy, scipy, PIL' 2>/dev/null || uv pip install --python "$MOTION/bin/python" numpy scipy pillow

mkdir -p "$OUT/new"
[ -s "$OUT/words.safetensors" ] || { get 50a71c4447c2121837f09619946a8190e2bddd76ed1baffac0a5f1b3b430a669 "$HF/prompt_context.safetensors" "$OUT/new/words"; mv "$OUT/new/words" "$OUT/words.safetensors"; }
[ -s "$OUT/pictures.safetensors" ] || cp "$VENDOR/taehv/safetensors/taew2_2.safetensors" "$OUT/pictures.safetensors"
if [ ! -s "$OUT/film.safetensors" ]; then
  get 20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36 "$HF/Wan2.2_VAE.pth" "$OUT/new/film.pth"
  "$ROOT/scripts/capped.sh" "$PY" "$ROOT/stages/place/filmed_files.py" film "$OUT/new/film.pth" "$OUT/new/film"
  chmod 644 "$OUT/new/film"
  mv "$OUT/new/film" "$OUT/film.safetensors"
  rm "$OUT/new/film.pth"
fi
if [ ! -s "$OUT/network.safetensors" ]; then
  get 0ace5244e3d1256f884662c261b017249796cf5b95f05d5ed93cc02a478967b8 "$HF/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors" "$OUT/new/turbo.safetensors"
  get aff60b0db2d333bd9e960a9cf3333cc8dd40fe76614a22f75a0da72be4e8289f "$HF/model.safetensors" "$OUT/new/model.safetensors"
  "$ROOT/scripts/capped.sh" "$PY" "$ROOT/stages/place/filmed_files.py" network "$OUT/new/model.safetensors" "$OUT/new/turbo.safetensors" "$OUT/new/network"
  mv "$OUT/new/network" "$OUT/network.safetensors"
  rm "$OUT/new/model.safetensors" "$OUT/new/turbo.safetensors"
fi
rmdir "$OUT/new"
echo "4DAnyone is ready."
"$ROOT/scripts/setup-done.sh" "$0" "$@"
