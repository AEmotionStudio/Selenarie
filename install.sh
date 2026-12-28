#!/usr/bin/env bash
# Install Selenarie and start it. This is all there is to run:
#
#   curl -fsSL https://raw.githubusercontent.com/AEmotionStudio/Selenarie/main/install.sh | bash
#
# or, in a copy of the folder you already have, ./install.sh. Safe to run again; what is there already is kept.
#
# It gets the missing programs (uv, Node.js, pnpm, Rust, ffmpeg) into the folder .programs beside this file, builds
# Selenarie, puts it into the applications menu, starts it and opens the page. Models are chosen there, not here.
# Only when git, curl, a C compiler, xz or the Vulkan loader is missing does it ask for your password, to install those.
#
#   --no-start       install only
#   --no-menu        no entry in the applications menu
#   SELENARIE_DIR    where the folder goes when it is fetched (default: ~/Selenarie)
set -euo pipefail

say() { printf '\n\033[1;36m━━\033[0m %s\n' "$*"; }
stop() { printf '\n%s\n' "$*" >&2; exit 1; }

# All of it is one function, so that a download that breaks off halfway runs nothing.
main() {
  local start=1 menu=1 a
  for a in "$@"; do
    case $a in
      --no-start) start= ;;
      --no-menu) menu= ;;
      *) stop "install.sh does not know $a. It knows --no-start and --no-menu." ;;
    esac
  done
  [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || stop "Selenarie runs on 64-bit Linux with an Intel or AMD processor; this is $(uname -s) on $(uname -m)."
  [ "$(id -u)" != 0 ] || [ -n "${SELENARIE_AS_ROOT:-}" ] || stop "Run this as yourself, without sudo. It asks for your password only if it needs it."

  # Beside the rest of Selenarie, or alone?
  ROOT=
  if [ -f "${BASH_SOURCE[0]:-}" ]; then ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); fi
  if [ ! -f "$ROOT/scripts/programs.sh" ]; then ROOT=; fi

  system_programs
  if [ -z "$ROOT" ]; then
    ROOT=${SELENARIE_DIR:-$HOME/Selenarie}
    if [ -f "$ROOT/scripts/programs.sh" ]; then
      say "Selenarie is in $ROOT already; updating it"
      git -C "$ROOT" pull --ff-only || echo "It could not be updated; going on with the version that is there." >&2
    else
      [ ! -e "$ROOT" ] || [ -z "$(ls -A "$ROOT")" ] || stop "$ROOT exists and is something else. Name another folder: SELENARIE_DIR=/some/folder"
      say "Fetching Selenarie into $ROOT"
      git clone -q "${SELENARIE_FROM:-https://github.com/AEmotionStudio/Selenarie.git}" "$ROOT"
    fi
  fi
  cd "$ROOT"
  source scripts/common.sh
  source scripts/programs.sh

  local p missing
  missing=$(lacks_ours)
  for p in $missing; do
    say "Getting $p"
    get_program "$p"
  done

  say "Building Selenarie (the first time takes a few minutes)"
  scripts/studio.sh --version
  if [ -n "$menu" ]; then scripts/menu.sh; fi

  if ! command -v nvidia-smi > /dev/null; then
    printf '\n%s\n' "NVIDIA's driver was not found. The page opens, but making a splat needs an NVIDIA card and driver 580 or newer. Install it with your system's driver tool, then restart the computer." >&2
  fi
  say "Selenarie is installed in $ROOT"
  if [ -n "$menu" ]; then echo "Start it from your applications menu, or with: $(printf '%q' "$ROOT/scripts/studio.sh")"; fi
  if [ -n "$start" ]; then exec scripts/studio.sh serve --open < /dev/null; fi
}

# What only the system's package manager can give. Named and shown before the password is asked for.
system_programs() {
  local lack=() names=() p how sudo=sudo libraries
  for p in git curl cc xz; do command -v "$p" > /dev/null || lack+=("$p"); done
  libraries=$(ldconfig -p 2> /dev/null || /sbin/ldconfig -p 2> /dev/null || true)
  case $libraries in *libvulkan.so.1*) ;; *) lack+=(vulkan) ;; esac
  if [ ${#lack[@]} = 0 ]; then return; fi
  if command -v apt-get > /dev/null; then how=apt
  elif command -v dnf > /dev/null; then how=dnf
  elif command -v pacman > /dev/null; then how=pacman
  elif command -v zypper > /dev/null; then how=zypper
  else stop "These are missing, and this system's package manager is not one install.sh knows: ${lack[*]}. Install them, then run this again."; fi
  for p in "${lack[@]}"; do
    case $how-$p in
      apt-cc) names+=(gcc libc6-dev) ;;
      apt-xz) names+=(xz-utils) ;;
      apt-vulkan | zypper-vulkan) names+=(libvulkan1) ;;
      dnf-vulkan) names+=(vulkan-loader) ;;
      pacman-vulkan) names+=(vulkan-icd-loader) ;;
      *-cc) names+=(gcc) ;;
      *) names+=("$p") ;;
    esac
  done
  if [ "$(id -u)" = 0 ]; then sudo=; fi
  say "Your system needs these first: ${names[*]}. It may ask for your password."
  case $how in
    apt) $sudo apt-get update -q && $sudo apt-get install -y -q ca-certificates "${names[@]}" ;;
    dnf) $sudo dnf install -y "${names[@]}" ;;
    pacman) $sudo pacman -S --needed --noconfirm "${names[@]}" ;;
    zypper) $sudo zypper --non-interactive install "${names[@]}" ;;
  esac || stop "They could not be installed. Install ${names[*]} yourself, then run this again."
}

main "$@"
