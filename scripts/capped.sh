#!/usr/bin/env bash
# Run a command with a hard memory limit, in its own systemd scope.
#
#   scripts/capped.sh <command> [args...]
#
# If the command (with all its children) goes over the limit, only it is
# stopped; the desktop, the editor and other programs are left alone.
#   STUDIO_MEM_MAX   RAM limit           (default 20G). 3 GB of the computer's memory are always left to other programs.
#   STUDIO_SWAP_MAX  swap on top of that (default 4G)
#   STUDIO_UNIT      name for the scope, so it can be stopped by name (optional)
set -euo pipefail
if ! command -v systemd-run >/dev/null; then
  echo "capped.sh: systemd-run not found; running without a memory limit" >&2
  exec "$@"
fi
if ! systemctl --user show-environment >/dev/null 2>&1; then
  echo "capped.sh: there is no systemd session here; running without a memory limit" >&2
  exec "$@"
fi
max=${STUDIO_MEM_MAX:-20G}
if [[ $max =~ ^([0-9]+)G$ ]]; then
  most=$(($(awk '/^MemTotal:/ { print $2 }' /proc/meminfo) / 1048576 - 3))
  if [ "$most" -lt 2 ]; then most=2; fi
  if [ "${BASH_REMATCH[1]}" -gt "$most" ]; then max=${most}G; fi
fi
exec systemd-run --user --scope --quiet --collect ${STUDIO_UNIT:+--unit="$STUDIO_UNIT"} \
  -p MemoryMax="$max" -p MemorySwapMax="${STUDIO_SWAP_MAX:-4G}" \
  -- "$@"
