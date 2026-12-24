#!/bin/bash
# Build llama.cpp for Apple silicon Macs with both GPUs: Metal (the Mac's own) and CUDA (an NVIDIA card through
# Jacket), in one set of programs, with the Jacket SDK's nvcc (github.com/sebula/jacket-sdk). llama.cpp's own
# source at the tag and its own CMake, with one change: card_first/ (a model goes to the NVIDIA card first).
#
#   JACKET_SDK=~/src/sdk ./build.sh b12858                          llama.cpp's own (github.com/ggml-org/llama.cpp)
#   JACKET_SDK=~/src/sdk ./build.sh unsloth-b13171-mix-036ab38     Unsloth's: the source archive its release of that
#                                                                   tag publishes (github.com/unslothai/llama.cpp,
#                                                                   MIT), sha256 checked against the release's own
#
# Settings (environment):
#   JACKET_SDK   checkout of the SDK (required)
#   ARCHS        GPU generations, as CMAKE_CUDA_ARCHITECTURES (default 86;89;120a: RTX 30, 40, 50)
#   WORK         work folder (default ./work)
#   MAX_JOBS     parallel compile jobs (default: number of cores)
#   GH_TOKEN     a GitHub token, for the one question to GitHub's API (optional)
# Out: $WORK/dist/llama.cpp-<tag>-macos-arm64.tar.gz, the programs and libraries of build/bin (each backend a
# library of its own, chosen at start: CUDA0, MTL0, CPU; llama.cpp's -dev and -ts split a model between them).
set -euo pipefail

TAG=${1:?usage: build.sh <llama.cpp tag, e.g. b12858>}
HERE=$(cd "$(dirname "$0")" && pwd)
SDK=${JACKET_SDK:?set JACKET_SDK to a checkout of github.com/sebula/jacket-sdk}
W=${WORK:-$HERE/work}
ARCHS=${ARCHS:-86;89;120a}
JOBS=${MAX_JOBS:-$(sysctl -n hw.ncpu)}
PY=${PYTHON:-python3}
mkdir -p "$W"

# 1. NVIDIA's toolkit: Linux arm64 wheels from PyPI, unpacked (each holds nvidia/cu13/{include,lib})
if [ ! -f "$W/toolkit/.done" ]; then
  rm -rf "$W/toolkit" "$W/toolkit-dl"; mkdir -p "$W/toolkit-dl"
  # every glibc NVIDIA tags its arm64 wheels with (2_17 to 2_28): pip takes a platform only as written
  PLATFORMS="--platform manylinux2014_aarch64"; for g in $(seq 17 28); do PLATFORMS="$PLATFORMS --platform manylinux_2_${g}_aarch64"; done
  "$PY" -m pip download -q --no-deps --only-binary=:all: $PLATFORMS \
    --python-version 3.12 -r "$HERE/toolkit.txt" -d "$W/toolkit-dl"
  for f in "$W"/toolkit-dl/*.whl; do unzip -qo "$f" 'nvidia/*' -d "$W/toolkit"; done
  # the SDK's nvcc reads the toolkit's version from here: nvidia-cuda-nvcc's version in toolkit.txt
  sed -n 's/^nvidia-cuda-nvcc==\([0-9]*\.[0-9]*\.[0-9]*\).*/\1/p' "$HERE/toolkit.txt" > "$W/toolkit/nvidia/cu13/.jacket-cuda-version"
  touch "$W/toolkit/.done"
fi
export CUDA_PATH=$W/toolkit/nvidia/cu13

# 2. llama.cpp's source at the tag
SRC=$W/llama.cpp-$TAG
case "$TAG" in
  unsloth-*)
    RT=${TAG#unsloth-}
    if [ ! -d "$SRC" ]; then
      A="llama.cpp-source-$RT.tar.gz"
      # signed in when GH_TOKEN is set: GitHub refuses the runners' shared addresses without it (403, too many requests)
      WANT=$(curl -fsSL --retry 5 --retry-all-errors ${GH_TOKEN:+-H "Authorization: Bearer $GH_TOKEN"} "https://api.github.com/repos/unslothai/llama.cpp/releases/tags/$RT" |
        "$PY" -I -c "import json,sys; print(next(a['digest'] for a in json.load(sys.stdin)['assets'] if a['name']==sys.argv[1]))" "$A")
      curl -fsSL --retry 5 -o "$W/$A" "https://github.com/unslothai/llama.cpp/releases/download/$RT/$A"
      [ "sha256:$(shasum -a 256 "$W/$A" | cut -d' ' -f1)" = "$WANT" ] || { echo "$A: sha256 differs from the release's"; exit 1; }
      rm -rf "$SRC.x"; mkdir -p "$SRC.x"; tar -xzf "$W/$A" -C "$SRC.x"
      mv "$SRC.x/llama.cpp-$RT" "$SRC"; rm -rf "$SRC.x" "$W/$A"
    fi
    NUM=$(echo "$RT" | sed -n 's/^b\([0-9]*\).*/\1/p'); COMMIT=${RT##*-} ;;
  *)
    [ -d "$SRC" ] || git clone -q --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$SRC"
    NUM=${TAG#b}; COMMIT=$(git -C "$SRC" rev-parse --short=9 HEAD) ;;
esac

# the one change (its two places in common/ must be there, or the build stops)
"$PY" "$HERE/card_first/apply.py" "$SRC"

# 3. its own CMake (its build number and commit given: a shallow or archived source has no git history to count): Metal and CUDA together, each backend loadable (GGML_BACKEND_DL), no probing of this machine
B=$W/build-$TAG
cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
  -DCMAKE_CUDA_COMPILER="$SDK/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_NUMBER="$NUM" -DLLAMA_BUILD_COMMIT="$COMMIT" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=@loader_path
# programs and libraries find each other next to themselves (@loader_path), wherever bin is unpacked; the SDK's
# own folder (only on the build machine) is left out, so Jacket's installed runtime is where the forwarder is found
JACKET_CC_SDK_RPATH=0 cmake --build "$B" -j "$JOBS"

# 4. the archive
mkdir -p "$W/dist"
tar -C "$B" -czf "$W/dist/llama.cpp-$TAG-macos-arm64.tar.gz" bin
ls -la "$W/dist"
