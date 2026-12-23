#!/usr/bin/env bash
# Run a command with a hard memory limit, in its own systemd scope.
#
#   scripts/capped.sh <command> [args...]
#
# If the command (with all its children) goes over the limit, only it is
# stopped; the desktop, the editor and other programs are left alone.
#   STUDIO_MEM_MAX   RAM limit           (default 20G)
#   STUDIO_SWAP_MAX  swap on top of that (default 4G)
#   STUDIO_UNIT      name for the scope, so it can be stopped by name (optional)
set -euo pipefail
if ! command -v systemd-run >/dev/null; then
  echo "capped.sh: systemd-run not found; running without a memory limit" >&2
  exec "$@"
fi
exec systemd-run --user --scope --quiet --collect ${STUDIO_UNIT:+--unit="$STUDIO_UNIT"} \
  -p MemoryMax="${STUDIO_MEM_MAX:-20G}" -p MemorySwapMax="${STUDIO_SWAP_MAX:-4G}" \
  -- "$@"
