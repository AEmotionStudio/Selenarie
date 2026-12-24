#!/usr/bin/env bash
# Build what is missing, then start Selenarie.
#
#   scripts/studio.sh                 serve the browser UI (default)
#   scripts/studio.sh run photo.png   make one splat from the command line
#   scripts/studio.sh --help
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

# What has to be on the computer, all said at once.
missing=()
need() { command -v "$1" >/dev/null || missing+=("$1 ($2)"); }
need git "to fetch the programs"
need uv "for Python, https://docs.astral.sh/uv"
need node "22.12 or newer, https://nodejs.org"
need pnpm "https://pnpm.io"
need ffmpeg "for the films"
need curl "for the downloads"
need cargo "Rust 1.89 or newer, https://rustup.rs"
need cc "a C compiler, such as gcc; Rust links with it"
if command -v node >/dev/null && ! node -e 'const [a, b] = process.versions.node.split(".").map(Number); process.exit(a > 22 || (a === 22 && b >= 12) ? 0 : 1)'; then
  missing+=("a newer Node.js (22.12 or newer; this is $(node --version)), https://nodejs.org")
fi
if [ ${#missing[@]} -gt 0 ]; then
  echo "Selenarie needs these first:" >&2
  printf '  - %s\n' "${missing[@]}" >&2
  exit 1
fi

# The folder was moved: ComfyUI needs the new place of the models.
if [ -f stages/comfy/extra_model_paths.yaml ] && ! grep -qxF "  base_path: $root/models/comfy" stages/comfy/extra_model_paths.yaml; then
  scripts/model-paths.sh >&2
fi

if [ ! -f app/ui/dist/index.html ] || [ ! -f app/ui/dist/player.js ] || [ -n "$(find app/ui/src app/ui/index.html -newer app/ui/dist/index.html -print -quit)" ]; then
  if [ -t 2 ] && [ -z "${NO_COLOR:-}" ]; then printf '\033[1;36m━━\033[0m Building the page…\n' >&2; else echo "Building the page…" >&2; fi
  (cd app/ui && pnpm install --frozen-lockfile --silent && pnpm build >&2)
fi
cargo build --release --quiet --manifest-path app/server/Cargo.toml

[ $# -eq 0 ] && set -- serve
exec app/server/target/release/studio --root "$root" "$@"
