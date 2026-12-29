# What the setup scripts share. Each of them reads this file after setting ROOT.
# shellcheck shell=bash

# Get someone's code at one exact commit; when a script names another commit than the one that is there, that one.
code() { # address, commit, folder, and which files, when not all
  if [ "$(git -C "$3" rev-parse --show-toplevel 2>/dev/null)" = "$(realpath -m "$3")" ] &&
    [ "$(git -C "$3" rev-parse HEAD 2>/dev/null)" = "$2" ] && [ ! -e "$3/.git/unfinished" ] &&
    [ -e "$3/.git/index" ] && [ -z "$(git -C "$3" ls-files -d | head -n 1)" ]; then return; fi
  mkdir -p "$3"
  [ -d "$3/.git" ] || git -C "$3" init -q
  touch "$3/.git/unfinished"
  git -C "$3" config remote.origin.url "$1"
  if [ $# -gt 3 ]; then git -C "$3" sparse-checkout set --no-cone "${@:4}"; fi
  git -C "$3" fetch -q --depth 1 --filter=blob:none origin "$2"
  git -C "$3" -c advice.detachedHead=false checkout -q -f FETCH_HEAD
  rm "$3/.git/unfinished"
}

# Where our mirror has the file with this SHA-256; nothing when it does not have it. stages/mirror.json has one file a line.
mirror() {
  local list=$ROOT/stages/mirror.json path
  path=$(sed -n "s/^{\"sha256\": \"$1\", .*\"path\": \"\([^\"]*\)\"}.*/\1/p" "$list" | head -n 1)
  if [ -n "$path" ]; then
    echo "https://huggingface.co/$(sed -n 's/^"repo": "\(.*\)",$/\1/p' "$list")/resolve/$(sed -n 's/^"revision": "\(.*\)",$/\1/p' "$list")/$path"
  fi
}

# Download one file, from our mirror if it is there, and from its publisher when that fails. It gets its name only when it
# is complete and the right one; a stopped download goes on where it was, from either place.
get() { # sha256, the publisher's address (or nothing), target
  if [ -s "$3" ]; then return; fi
  mkdir -p "$(dirname "$3")"
  echo "$(basename "$3")"
  local from
  if [ "$(sum "$3.part")" != "$1" ]; then
    for from in "$(mirror "$1")" "$2"; do
      if [ -z "$from" ]; then continue; fi
      if curl -fL -C - --retry 5 -sS -o "$3.part" "$from"; then
        if [ "$(sum "$3.part")" = "$1" ]; then break; fi
        rm -f "${3:?}.part"
        echo "$(basename "$3") from $from is not the file Selenarie was tested with, or it arrived damaged." >&2
      else
        echo "$(basename "$3") could not be downloaded from $from" >&2
      fi
    done
    if [ "$(sum "$3.part")" != "$1" ]; then return 1; fi
  fi
  mv "$3.part" "$3"
}
sum() { if [ -s "$1" ]; then sha256sum "$1" | cut -d' ' -f1; fi; }

# A link that still works when the whole folder is moved. To places outside of it the full path is kept.
link() { # what is there, the name it gets
  mkdir -p "$(dirname "$2")"
  local from to
  from=$(realpath -ms "$1") to=$(realpath -ms "$2")
  case $from in
    "$ROOT"/*) from=$(realpath -ms --relative-to="$(dirname "$to")" "$from") ;; # `models` may itself be a link to another disk
  esac
  ln -sfn "$from" "$to"
}

# Large files are opened with a limit on the memory, so that a small computer does not freeze.
capped() { "$ROOT/scripts/capped.sh" "$@"; }

# uv, node and the others may be Selenarie's own.
source "$ROOT/scripts/programs.sh"
