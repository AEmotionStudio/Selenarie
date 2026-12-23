#!/usr/bin/env bash
# The last line of every setup script: note in stages/.setup that it got to its end, and with which text.
# The note is a copy of the script and of its list of versions. No note: the setup broke off. Another text: the setup has
# changed since. In both cases `scripts/studio.sh models` offers to run it. `setup` in app/server/src/models.rs reads this.
#
#   scripts/setup-done.sh <setup script> [its arguments]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
script=$(basename "$1" .sh)
shift
notes=$ROOT/stages/.setup
mkdir -p "$notes"
name=$script$(printf '%s' "$@")
versions=$ROOT/scripts/versions/${script#setup-}.txt
{
  cat "$ROOT/scripts/$script.sh"
  if [ -f "$versions" ]; then cat "$versions"; fi
} > "$notes/$name.part"
mv "$notes/$name.part" "$notes/$name"
