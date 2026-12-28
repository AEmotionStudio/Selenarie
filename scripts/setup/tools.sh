#!/usr/bin/env bash
# Set up the splat converter (PlayCanvas splat-transform, MIT) that cleans, films and exports splats.
# playcanvas and webgpu come with it; stages/tools/film.mjs uses them to film splats that move.
# The versions are pinned in stages/tools/pnpm-lock.yaml. Safe to re-run.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
for tool in node pnpm ffmpeg; do
  command -v "$tool" > /dev/null || { echo "$tool is missing; install it with your system's package manager first." >&2; exit 1; }
done
if ! node -e 'const [a, b] = process.versions.node.split(".").map(Number); process.exit(a > 22 || (a === 22 && b >= 12) ? 0 : 1)'; then echo "Node.js 22.12 or newer is needed; this is $(node --version)." >&2; exit 1; fi
(cd "$ROOT/stages/tools" && pnpm install --frozen-lockfile)
"$ROOT/stages/tools/node_modules/.bin/splat-transform" --list-gpus
"$ROOT/scripts/setup/done.sh" "$0" "$@"
