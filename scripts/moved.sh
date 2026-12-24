#!/usr/bin/env bash
# When this folder was moved, let the links in it lead to its new place. scripts/studio.sh runs this at every start.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NOTE=$ROOT/stages/.setup/place # where the folder was at the last start
source "$ROOT/scripts/common.sh"

before=$(cat "$NOTE" 2>/dev/null || true)
if [ "$before" = "$ROOT" ]; then exit; fi
if [ -z "$before" ]; then before=$(sed -n '0,/^\//s|^\(/.*\)/models/comfy$|\1|p' "$ROOT/models/folders.txt" 2>/dev/null || true); fi # an older version's
if [ "$before" = "$ROOT" ]; then before=; fi
if [ -L "$ROOT/models" ] && [ ! -d "$ROOT/models" ]; then exit; fi # its disk is not connected; next time

# Links written by older versions name the whole path.
if [ -n "$before" ]; then
  places=("$ROOT/models/")
  for d in "$ROOT"/stages/*/vendor; do if [ -d "$d" ]; then places+=("$d"); fi; done
  { find "${places[@]}" -maxdepth 8 -name '.git' -prune -o -xtype l -print0 2>/dev/null || true; } | while IFS= read -r -d '' dead; do
    to=$(readlink "$dead")
    case $to in "$before"/*) link "$ROOT${to#"$before"}" "$dead" ;; esac
  done
fi
mkdir -p "$(dirname "$NOTE")"
printf '%s\n' "$ROOT" > "$NOTE"
