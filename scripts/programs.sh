# The programs Selenarie is built and run with. What the computer lacks, install.sh gets into .programs, in this folder:
# nothing on the computer itself changes, and an own copy that is new enough is used. Read after setting ROOT.
# shellcheck shell=bash
OWN=$ROOT/.programs
case :$PATH: in *":$OWN/bin:"*) ;; *) export PATH="$OWN/bin:$PATH" ;; esac
if [ -x "$OWN/bin/cargo" ]; then export RUSTUP_HOME=$OWN/rustup CARGO_HOME=$OWN/cargo; fi

# Is this version at least the other one?
at_least() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n 1)" = "$2" ]; }

# Is it there, and new enough?
have() {
  command -v "$1" > /dev/null || return 1
  case $1 in
    node) at_least "$(node --version 2> /dev/null | tr -d v)" 22.12 ;;
    pnpm) at_least "$(cd / && pnpm --version 2> /dev/null)" 12 ;;
    cargo) at_least "$(cargo --version 2> /dev/null | cut -d' ' -f2)" 1.89 ;;
    ffmpeg) command -v ffprobe > /dev/null ;;
  esac
}

# These come from the system's package manager (see install.sh).
lacks_system() { local p; for p in git curl cc; do command -v "$p" > /dev/null || echo "$p"; done; }
OURS=(uv node pnpm cargo ffmpeg)
lacks_ours() { local p; for p in "${OURS[@]}"; do have "$p" || echo "$p"; done; }

# Get one of OURS into .programs. The versions and checksums are those Selenarie was tested with.
get_program() {
  local new=$OWN/new
  rm -rf "$new"
  mkdir -p "$OWN/bin" "$new"
  case $1 in
    uv)
      get 5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9 https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz "$OWN/get/uv-0.14.0.tar.gz"
      tar -xf "$OWN/get/uv-0.14.0.tar.gz" -C "$new" --strip-components 1 ;;
    node)
      get e18f625c59096773a08eabc889e41a9b44a265478ca3ad36441b66f8216dde17 https://nodejs.org/dist/v24.24.0/node-v24.24.0-linux-x64.tar.xz "$OWN/get/node-24.24.0.tar.xz"
      tar -xf "$OWN/get/node-24.24.0.tar.xz" -C "$new" --strip-components 1 ;;
    pnpm)
      get 00ba7af7b68c4d5ad38960cfd746c41b543991542e1c3462a0fc83e0aefd926a https://registry.npmjs.org/@pnpm/exe.linux-x64/-/exe.linux-x64-12.31.0.tgz "$OWN/get/pnpm-12.31.0.tgz"
      tar -xf "$OWN/get/pnpm-12.31.0.tgz" -C "$new" --strip-components 1 ;;
    ffmpeg)
      get 1baa4ab43583a6c9882e7c7e61ed3bf16f8f09254c9a4265d616c30fe1fdf173 https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n9.1-7-gb19b76de55-linux64-gpl-9.1.tar.xz "$OWN/get/ffmpeg-9.1.tar.xz"
      tar -xf "$OWN/get/ffmpeg-9.1.tar.xz" -C "$new" --strip-components 1 --exclude '*/ffplay' ;;
    cargo)
      get dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13 https://static.rust-lang.org/rustup/archive/1.29.4/x86_64-unknown-linux-gnu/rustup-init "$OWN/get/rustup-init"
      chmod +x "$OWN/get/rustup-init"
      export RUSTUP_HOME=$OWN/rustup CARGO_HOME=$OWN/cargo
      # The other Rust on this computer, if there is one, is left as it is.
      RUSTUP_INIT_SKIP_PATH_CHECK=yes "$OWN/get/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain 1.101.0 > "$OWN/get/said" 2>&1 ||
        { cat "$OWN/get/said" >&2; return 1; } ;;
  esac
  if [ "$1" = cargo ]; then
    ln -sfn ../cargo/bin/cargo "$OWN/bin/cargo"
    ln -sfn ../cargo/bin/rustc "$OWN/bin/rustc"
  else
    rm -rf "${OWN:?}/$1"
    mv "$new" "$OWN/$1"
    local names=("$1") at
    case $1 in uv) names+=(uvx) ;; ffmpeg) names+=(ffprobe) ;; esac
    at=$1; if [ -d "$OWN/$1/bin" ]; then at=$1/bin; fi
    for name in "${names[@]}"; do ln -sfn "../$at/$name" "$OWN/bin/$name"; done
  fi
  rm -rf "$new" "$OWN/get"
  hash -r
  have "$1" || { echo "$1 was fetched but does not run on this computer." >&2; return 1; }
}
