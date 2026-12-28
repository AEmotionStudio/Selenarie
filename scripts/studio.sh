#!/usr/bin/env bash
# Build what is missing, then start Selenarie. ./install.sh does the rest: it gets the programs this needs.
#
#   scripts/studio.sh                 serve the browser UI (default)
#   scripts/studio.sh run photo.png   make one splat from the command line
#   scripts/studio.sh --help
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

# From the applications menu: open the page, and keep the window when something goes wrong, so that it can be read.
if [ "${1:-}" = window ]; then
  scripts/studio.sh serve --open && exit
  read -rp "Selenarie did not start. Press Enter to close this window. " _ || true
  exit 1
fi

ROOT=$root
source scripts/programs.sh
missing=$(lacks_system; lacks_ours)
if [ -n "$missing" ]; then
  echo "Selenarie still needs: $(echo $missing). ./install.sh gets what is missing." >&2
  exit 1
fi

# This folder may be somewhere else now.
scripts/moved.sh >&2 || echo "Some links to the models still lead to where this folder was; what needs them will not run." >&2
scripts/menu.sh moved || true

if [ ! -f app/ui/dist/index.html ] || [ ! -f app/ui/dist/player.js ] || [ -n "$(find app/ui/src app/ui/index.html -newer app/ui/dist/index.html -print -quit)" ]; then
  if [ -t 2 ] && [ -z "${NO_COLOR:-}" ]; then printf '\033[1;36m━━\033[0m Building the page…\n' >&2; else echo "Building the page…" >&2; fi
  (cd app/ui && pnpm install --frozen-lockfile --silent && pnpm build >&2)
fi
cargo build --release --quiet --manifest-path app/server/Cargo.toml

[ $# -eq 0 ] && set -- serve
exec app/server/target/release/studio --root "$root" "$@"
