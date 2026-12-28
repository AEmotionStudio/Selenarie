#!/usr/bin/env bash
# Set up the splat converter (PlayCanvas splat-transform, MIT) that cleans, films and exports splats.
# playcanvas and webgpu come with it; stages/tools/film.mjs uses them to film splats that move.
# The versions are pinned in stages/tools/pnpm-lock.yaml. Safe to re-run.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
source "$ROOT/scripts/common.sh"
for tool in node pnpm ffmpeg; do
  have "$tool" || { echo "$tool is missing or too old; ./install.sh gets it." >&2; exit 1; }
done
(cd "$ROOT/stages/tools" && pnpm install --frozen-lockfile)
"$ROOT/stages/tools/node_modules/.bin/splat-transform" --list-gpus
"$ROOT/scripts/setup/done.sh" "$0" "$@"
