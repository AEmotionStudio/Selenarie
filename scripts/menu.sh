#!/usr/bin/env bash
# Put Selenarie into the applications menu, or correct the entry after the folder was moved.
#   scripts/menu.sh            make the entry
#   scripts/menu.sh moved      only when there is one already
#   scripts/menu.sh remove
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
entry=${XDG_DATA_HOME:-$HOME/.local/share}/applications/selenarie.desktop
case ${1:-} in
  remove) rm -f "$entry"; exit ;;
  moved) [ -f "$entry" ] || exit 0 ;;
esac
# In Exec a path stands in quotes, where these four need a backslash; the file itself doubles each backslash, and % is %%.
path=$(printf '%s' "$ROOT/scripts/studio.sh" | sed -e 's/[\\"`$]/\\&/g' -e 's/\\/\\\\/g' -e 's/%/%%/g')
mkdir -p "$(dirname "$entry")"
cat > "$entry.part" << END
[Desktop Entry]
Type=Application
Name=Selenarie
Comment=Photo to Gaussian splat, on your own computer
Exec="$path" window
Icon=$(printf '%s' "$ROOT/app/ui/public/icon.svg" | sed 's/\\/\\\\/g')
Terminal=true
Categories=Graphics;3DGraphics;
END
mv "$entry.part" "$entry"
