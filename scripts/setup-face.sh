#!/usr/bin/env bash
# Set up talking heads (see stages/face): UIKA, which makes a head that can move its face from one to eight photos, and
# what moves it: a video of a face, a recording of a voice, or words that are spoken for you.
# Safe to re-run; finished steps are skipped, and a stopped download goes on where it was.
# Needs the programs of LHM++ (scripts/setup-people.sh programs), in which UIKA runs.
#
# What it fetches, and under which terms:
#   UIKA, code and weights (4.9 GB)                MIT
#     https://github.com/robbyant-research/UIKA, https://huggingface.co/Yuukki/UIKA
#   the head FLAME 2023 and its 51 expressions (60 MB)   for non-commercial research only
#     as LAM's authors publish them: https://huggingface.co/3DAIGC/LAM-assets
#   LAM Audio2Expression (0.4 GB)                  Apache-2.0
#     https://github.com/aigc3d/LAM_Audio2Expression, https://huggingface.co/3DAIGC/LAM_audio2exp
#   Kokoro-82M with ten voices (0.3 GB)            Apache-2.0
#     https://huggingface.co/hexgrad/Kokoro-82M
#   MediaPipe's Face Landmarker (4 MB)             Apache-2.0
#     https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
# Some of these come as pickle files, which can run code when they are opened. Only the numbers in them are read, once,
# and written as safetensors; the originals are deleted.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=$ROOT/stages/face
PY=$STAGE/.venv/bin/python
PEOPLE=$ROOT/stages/people
MODELS=$ROOT/models/face
CUDA=https://download.pytorch.org/whl/cu130
UIKA=c539f41df842ff21faba49cd60e65e73774e8fbd

if [ ! -x "$PEOPLE/.venv/bin/python" ]; then
  echo "Run scripts/setup-people.sh programs first." >&2
  exit 1
fi
[ -x "$PY" ] || uv venv --python 3.12 "$STAGE/.venv"
uv pip install --python "$PY" --index-strategy unsafe-best-match --extra-index-url "$CUDA" -r "$ROOT/scripts/versions/face.txt"

CODE=$STAGE/vendor/UIKA
if [ "$(git -C "$CODE" rev-parse HEAD 2>/dev/null)" != "$UIKA" ]; then
  mkdir -p "$CODE"
  [ -d "$CODE/.git" ] || { git -C "$CODE" init -q; git -C "$CODE" remote add origin https://github.com/robbyant-research/UIKA; }
  git -C "$CODE" fetch -q --depth 1 origin "$UIKA"
  git -C "$CODE" -c advice.detachedHead=false checkout -q FETCH_HEAD
fi
get() { # sha256, address, target
  if [ -s "$3" ]; then return; fi
  mkdir -p "$(dirname "$3")"
  echo "$(basename "$3")"
  curl -fL -C - --retry 5 -sS -o "$3.part" "$2"
  if [ "$(sha256sum "$3.part" | cut -d' ' -f1)" != "$1" ]; then
    rm -f "${3:?}.part"
    echo "$(basename "$3") is not the file Selenarie was tested with, or it arrived damaged. Run this again." >&2
    exit 1
  fi
  mv "$3.part" "$3"
}
HF=https://huggingface.co
NEW=$MODELS/original
FLAME=$MODELS/flame

get a1d7f56e0e8073de5699f9ad247c08c88f203c79bff37babdfdc84e7641eb46a "$HF/Yuukki/UIKA/resolve/8ee9cb54a4b444845d389046e7c459b8e3ad0f2b/uika.safetensors" "$MODELS/uika.safetensors"
get 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task "$MODELS/face_landmarker.task"
if [ ! -s "$FLAME/head_template_mesh.obj" ]; then
  get 37c3a43694df81a764481a38a488a725bc481f4f45e8f4e48e34402312034f27 "$HF/Yuukki/UIKA/resolve/8ee9cb54a4b444845d389046e7c459b8e3ad0f2b/human_parametric_models.tar" "$NEW/meshes.tar"
  mkdir -p "$FLAME"
  tar -xf "$NEW/meshes.tar" -C "$FLAME" --no-same-owner --strip-components=2 --wildcards '*.obj' '*.json'
fi
if [ ! -s "$MODELS/shapes.safetensors" ]; then
  get f8a1e10301937ac9d6169bf46d1bb9a1e73725a31e380f67d5fca3f12f92ef24 "$HF/3DAIGC/LAM-assets/resolve/284d3198e8a89cefba386ef83cb5f19034ff3910/LAM_human_model.tar" "$NEW/flame.tar"
  tar -xf "$NEW/flame.tar" -C "$NEW" --no-same-owner --strip-components=3 --wildcards '*/flame/flame2023.pkl' '*/flame/flame_arkit_bs.npy'
  "$PEOPLE/.venv/bin/python" "$PEOPLE/safefiles.py" "$NEW/flame" "$FLAME" flame2023.pkl
  "$PEOPLE/.venv/bin/python" "$PEOPLE/safefiles.py" "$NEW/flame" "$NEW" flame_arkit_bs.npy
  mv "$NEW/flame_arkit_bs.npy.safetensors" "$MODELS/shapes.safetensors"
fi
if [ ! -s "$MODELS/voice.safetensors" ]; then
  get 0877f419b1b7b6856479b743b71625ad478f97434404e91288f9f0d6d516b97a "$HF/3DAIGC/LAM_audio2exp/resolve/0fe5f4dbb283ec7d9c01688681e6e4b6ac314858/LAM_audio2exp_streaming.tar" "$NEW/voice.tar"
  tar -xf "$NEW/voice.tar" -C "$NEW" --no-same-owner --strip-components=1 pretrained_models/lam_audio2exp_streaming.tar
  "$PY" "$STAGE/files.py" voice "$NEW/lam_audio2exp_streaming.tar" "$NEW/voice.safetensors"
  mv "$NEW/voice.safetensors" "$MODELS/voice.safetensors"
fi
KOKORO=$HF/hexgrad/Kokoro-82M/resolve/f3ff3571791e39611d31c381e3a41a3af07b4987
get 5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f "$KOKORO/config.json" "$MODELS/kokoro/config.json"
if [ ! -s "$MODELS/kokoro/voices.safetensors" ]; then
  get 496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4 "$KOKORO/kokoro-v1_0.pth" "$NEW/kokoro.pth"
  while read -r sum name; do get "$sum" "$KOKORO/voices/$name.pt" "$NEW/voices/$name.pt"; done <<'EOF'
8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6 af_bella
0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff af_heart
c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da af_nicole
98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a am_fenrir
9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37 am_michael
dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223 am_puck
d0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701 bf_emma
cdd4c37003805104d1d08fb1e05855c8fb2c68de24ca6e71f264a30aaa59eefd bf_isabella
d44935f3135257a9064df99f007fc1342ff1aa767552b4a4fa4c3b2e6e59079c bm_fable
f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b bm_george
EOF
  "$PY" "$STAGE/files.py" speech "$NEW/kokoro.pth" "$NEW/voices" "$MODELS/kokoro"
fi
rm -rf "${NEW:?}"

"$PY" -c 'import kokoro, mediapipe, torch; print("Talking heads are ready.")'
"$ROOT/scripts/setup-done.sh" "$0" "$@"
