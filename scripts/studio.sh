#!/usr/bin/env bash
# Build what is missing, then start Selenarie.
#
#   scripts/studio.sh                 serve the browser UI (default)
#   scripts/studio.sh run photo.png   make one splat from the command line
#   scripts/studio.sh --help
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

if [ ! -f app/ui/dist/index.html ] || [ ! -f app/ui/dist/player.js ] || [ -n "$(find app/ui/src app/ui/index.html -newer app/ui/dist/index.html -print -quit)" ]; then
  if [ -t 2 ] && [ -z "${NO_COLOR:-}" ]; then printf '\033[1;36m━━\033[0m Building the page…\n' >&2; else echo "Building the page…" >&2; fi
  (cd app/ui && pnpm install --frozen-lockfile --silent && pnpm build >&2)
fi
cargo build --release --quiet --manifest-path app/server/Cargo.toml

[ $# -eq 0 ] && set -- serve
exec app/server/target/release/studio --root "$root" "$@"
