#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="$ROOT/.build"
STAGE_DIR="$BUILD_ROOT/ggml-stage"
BIN_DIR="$BUILD_ROOT/bin"
TARBALL=""
GGML_VERSION="1.2.0"
GGML_SHA256="ed0e3f032e719572b14b420f4c01b16ac3cc38e8164c2ed4e0f7ea126102db42"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ggml-tarball) TARBALL="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$BUILD_ROOT" "$BIN_DIR"

HOMEBREW_PREFIX="${HOMEBREW_PREFIX:-/opt/homebrew}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-$HOMEBREW_PREFIX/bin/llama-server}"

if [[ -z "$TARBALL" ]]; then
  TARBALL="$BUILD_ROOT/ggml-v${GGML_VERSION}.tar.gz"
  if [[ ! -f "$TARBALL" ]]; then
    echo ">>> Downloading ggml v${GGML_VERSION} source tarball..."
    curl -fsSL "https://github.com/ggml-org/ggml/archive/refs/tags/v${GGML_VERSION}.tar.gz" -o "$TARBALL"
  fi
fi

ACTUAL_SHA="$(shasum -a 256 "$TARBALL" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$GGML_SHA256" ]]; then
  echo "ERROR: ggml tarball SHA-256 mismatch ($ACTUAL_SHA != $GGML_SHA256)" >&2
  exit 1
fi

SRC_DIR="$BUILD_ROOT/ggml-${GGML_VERSION}"
if [[ ! -d "$SRC_DIR" ]]; then
  echo ">>> Extracting ggml v${GGML_VERSION} and applying Metal4 patch..."
  tar -xzf "$TARBALL" -C "$BUILD_ROOT"
  patch -d "$SRC_DIR" -p1 < "$ROOT/patches/ggml-1.2.0-metal.patch"
fi

echo ">>> Building isolated patched ggml-metal (AppleClang)..."
cmake -S "$SRC_DIR" -B "$BUILD_ROOT/ggml-build" \
  -DCMAKE_C_COMPILER=/usr/bin/clang \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$STAGE_DIR" \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_BACKEND_DL=ON \
  -DGGML_BACKEND_DIR="$STAGE_DIR/libexec" \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_BLAS=ON \
  -DGGML_OPENMP=OFF \
  -DGGML_CCACHE=OFF \
  -DGGML_BUILD_EXAMPLES=OFF \
  -DGGML_BUILD_TESTS=OFF

cmake --build "$BUILD_ROOT/ggml-build" --target ggml ggml-metal ggml-cpu ggml-blas -j "$(sysctl -n hw.ncpu)"
cmake --install "$BUILD_ROOT/ggml-build" --prefix "$STAGE_DIR"

echo ">>> Building SIP-proof llama-server-patched launcher..."
/usr/bin/clang -O2 \
  -DDATALAB_GGML_LIB_DIR="\"$STAGE_DIR/lib\"" \
  -DLLAMA_SERVER_BIN="\"$LLAMA_SERVER_BIN\"" \
  "$ROOT/native/llama_server_launcher.c" \
  -o "$BIN_DIR/llama-server-patched"

echo ">>> Building zero-HTTP native C++ engine (datalab-infer-native)..."
/usr/bin/clang++ -O3 -std=c++17 \
  -I"$HOMEBREW_PREFIX/include" \
  -L"$HOMEBREW_PREFIX/lib" \
  -Wl,-rpath,"$HOMEBREW_PREFIX/lib" \
  "$ROOT/native/datalab_infer_native.cpp" \
  -lllama -lmtmd -lggml \
  -o "$BIN_DIR/datalab-infer-native"

echo ">>> Build complete:"
ls -lh "$STAGE_DIR/libexec/libggml-metal.so" "$BIN_DIR/llama-server-patched" "$BIN_DIR/datalab-infer-native"
