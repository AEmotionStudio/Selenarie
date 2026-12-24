#!/usr/bin/env bash
# Build the gsplat (Apache-2.0) in vendor/wheels, so that nobody else needs NVIDIA's CUDA toolkit. Only for whoever changes
# the version of PyTorch or of gsplat, and for cards the ready-made one is not for: scripts/setup-gsplat.sh runs it then.
# Needs CUDA 13 (CUDA_HOME, default /opt/cuda) and an environment with that PyTorch.
#
#   scripts/build-wheels.sh [the environment's python] [folder for the wheel]
#   CARDS     the generations it is for      (default: RTX 20 and GTX 16, RTX 30 and 40, RTX 50 and later)
#   MAX_JOBS  files compiled at a time       (default 2; each takes up to 3 GB of memory)
#   WORK      a folder for the build, on a disk and without a space in its path; it is kept (default: a new one, removed)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$(realpath -s "${1:-$ROOT/stages/place/.venv/bin/python}")
OUT=${2:-$ROOT/vendor/wheels}
# Pinned: gsplat 1.6.0 has no release of its own, only this state of its code.
REPO=https://github.com/nerfstudio-project/gsplat.git
COMMIT=512d366b67073d77ca099ede742683c165dfc23b
export CUDA_HOME=${CUDA_HOME:-/opt/cuda} MAX_JOBS=${MAX_JOBS:-2}
export PATH=$CUDA_HOME/bin:$PATH
# Code for 8.6 (RTX 30) also runs on 8.9 (RTX 40).
export TORCH_CUDA_ARCH_LIST=${CARDS:-7.5;8.6;12.0+PTX}
# Only what the stages use: pictures of 1 to 9 channels, by splatting. With all 23 sizes and the other ways to render,
# the build takes hours instead of minutes, and the file is several times as large.
export NUM_CHANNELS=1,2,3,4,5,6,8,9 BUILD_EXPERIMENTAL=0 BUILD_2DGS=0 BUILD_3DGUT=0

command -v nvcc >/dev/null || { echo "Building gsplat needs NVIDIA's CUDA toolkit 13 (nvcc)." >&2; exit 1; }
if [ -z "${WORK:-}" ]; then
  # nvcc takes no spaces in an option, and /tmp may lie in memory.
  WORK=$(mktemp -d "${XDG_CACHE_HOME:-$HOME/.cache}/selenarie-build.XXXXXX")
  trap 'rm -rf "$WORK"' EXIT
fi
case $WORK in *" "*) echo "The folder for the build must have no space in its path: $WORK" >&2; exit 1 ;; esac
mkdir -p "$WORK" "$OUT"

SOURCE=$WORK/gsplat
if [ "$(git -C "$SOURCE" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
  [ -d "$SOURCE/.git" ] || { git init -q "$SOURCE"; git -C "$SOURCE" remote add origin "$REPO"; }
  git -C "$SOURCE" fetch -q --depth 1 origin "$COMMIT"
  git -C "$SOURCE" -c advice.detachedHead=false checkout -q FETCH_HEAD
fi
git -C "$SOURCE" submodule update -q --init --depth 1 gsplat/cuda/csrc/third_party/glm

# Tools for the build, beside the environment and not in it.
uv pip install -q --python "$PY" --target "$WORK/tools" "setuptools==78.1.0" "wheel==0.45.1" "ninja==1.13.0" "pip==25.3"
export PYTHONPATH=$WORK/tools PATH=$WORK/tools/bin:$PATH
# Without the paths of this computer in the files.
ln -sfn "$(dirname "$(dirname "$PY")")" "$WORK/venv"
BASE=$("$PY" -c 'import sys; print(sys.base_prefix)')
cat > "$WORK/cxx" <<END
#!/usr/bin/env bash
# the last one that fits counts
exec ${CXX:-g++} "\$@" -fno-math-errno "-ffile-prefix-map=$HOME=." "-ffile-prefix-map=$BASE=python" "-ffile-prefix-map=$ROOT=." "-ffile-prefix-map=$WORK=."
END
cp "$WORK/cxx" "$WORK/cc"
chmod +x "$WORK/cxx" "$WORK/cc"
export CC=$WORK/cc CXX=$WORK/cxx CUDAHOSTCXX=$WORK/cxx CXXFLAGS="-g0" CFLAGS="-g0"
# GCC 14 and later call a function that only their own libstdc++ has. With one of our own the file also loads on Ubuntu 22.04.
echo '#include <exception>
extern "C" __attribute__((visibility("hidden"))) void __cxa_call_terminate(void*) noexcept { std::terminate(); }' > "$WORK/terminate.cpp"
"$WORK/cxx" -O2 -fPIC -c "$WORK/terminate.cpp" -o "$WORK/terminate.o"
export LDFLAGS="-Wl,-s $WORK/terminate.o"

rm -rf "$WORK/out"
(cd "$SOURCE" && STUDIO_MEM_MAX=${STUDIO_MEM_MAX:-12G} "$ROOT/scripts/capped.sh" nice "$WORK/venv/bin/python" -m pip wheel \
  --no-build-isolation --no-deps -w "$WORK/out" .)

"$PY" - "$WORK"/out/gsplat-*.whl "$HOME" <<'END'
import re, sys, zipfile
newest = {"GLIBC": (2, 35), "GLIBCXX": (3, 4, 30), "CXXABI": (1, 3, 13)}  # what Ubuntu 22.04 has
with zipfile.ZipFile(sys.argv[1]) as z:
    for name in z.namelist():
        data = z.read(name)
        if sys.argv[2].encode() in data:
            sys.exit(f"{name} still holds a path of this computer; do not ship it")
        if name.endswith(".so"):
            for lib, version in set(re.findall(rb"\b(GLIBC|GLIBCXX|CXXABI)_([0-9.]+)\0", data)):
                if tuple(map(int, version.decode().split("."))) > newest[lib.decode()]:
                    print(f"Note: {name} needs {lib.decode()} {version.decode()}, which is newer than Ubuntu 22.04 has.", file=sys.stderr)
END
mv "$WORK"/out/gsplat-*.whl "$OUT/"
cp "$SOURCE/LICENSE" "$OUT/gsplat-LICENSE"
ls -l "$OUT"/gsplat-*.whl
