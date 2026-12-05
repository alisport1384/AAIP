#!/usr/bin/env bash
# AAIP — build and PROVE a 32-bit ARMv7 (`armeabi-v7a`) llama.cpp runtime.
#
# Why this file exists (measured, not assumed):
#   * llama.cpp cross-compiles for armv7, but ONLY with a real cross toolchain file and with
#     `GGML_LLAMAFILE=OFF` (llamafile's sgemm uses `vld1q_f16`, which does not exist without
#     `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC`; upstream #11636, and the repo's own cycle-13 note).
#   * Passing `-arch=armv7-a` as CMAKE_C_FLAGS on a native host detects SSE/AVX flags instead
#     (`-msse4.2`, `-mf16c`, ...) and fails. A CMAKE_TOOLCHAIN_FILE fixes the detection.
#   * A binary that merely *links* is not proof. This script runs it under qemu-arm and asserts
#     the pointer size is 4 bytes, then (best effort) generates tokens from a 1.1 MB GGUF.
#
# Usage:
#   scripts/aaip_build_armv7.sh [--out DIR] [--jobs N]
#
# Exit codes: 0 = built AND executed on a 32-bit ABI; 1 = build failed; 2 = built but did not run.
set -euo pipefail

OUT_DIR="${OUT_DIR:-$PWD/artifacts/armv7}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"
LLAMA_SRC_URL="https://github.com/ggml-org/llama.cpp.git"
TINY_GGUF_URL="https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf"

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

log() { echo "[armv7] $*"; }

need() {
  command -v "$1" >/dev/null 2>&1 || { echo "❌ missing tool: $1" >&2; exit 1; }
}
need cmake
need git
need arm-linux-gnueabihf-gcc
need arm-linux-gnueabihf-g++
QEMU="$(command -v qemu-arm-static || command -v qemu-arm || true)"
[ -n "$QEMU" ] || { echo "❌ missing tool: qemu-arm-static (or qemu-arm)" >&2; exit 1; }

WORK="${WORK_DIR:-/tmp/aaip_armv7}"
SRC="$WORK/llama.cpp"
BUILD="$WORK/build-armv7"
mkdir -p "$WORK" "$OUT_DIR"

if [ ! -d "$SRC/.git" ]; then
  log "cloning llama.cpp (shallow)"
  git clone --depth 1 "$LLAMA_SRC_URL" "$SRC"
fi
LLAMA_COMMIT="$(git -C "$SRC" rev-parse --short HEAD)"
log "llama.cpp commit: $LLAMA_COMMIT"

cat > "$WORK/armv7.cmake" <<'CMAKE'
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR armv7l)
set(CMAKE_C_COMPILER arm-linux-gnueabihf-gcc)
set(CMAKE_CXX_COMPILER arm-linux-gnueabihf-g++)
set(CMAKE_FIND_ROOT_PATH /usr/arm-linux-gnueabihf)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
CMAKE

log "configuring (armeabi-v7a class: armv7-a + NEON, hard float, no OpenMP, no llamafile)"
cmake -B "$BUILD" -S "$SRC" \
  -DCMAKE_TOOLCHAIN_FILE="$WORK/armv7.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF \
  -DGGML_CPU_ARM_ARCH=armv7-a+neon \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DGGML_BUILD_TESTS=OFF \
  > "$WORK/cmake-config.log" 2>&1 || { echo "❌ cmake configure failed (see $WORK/cmake-config.log)" >&2; tail -20 "$WORK/cmake-config.log" >&2; exit 1; }

log "building llama-cli llama-server llama-quantize (-j $JOBS)"
cmake --build "$BUILD" --target llama-cli llama-server llama-quantize -j "$JOBS" \
  > "$WORK/build.log" 2>&1 || { echo "❌ build failed (see $WORK/build.log)" >&2; grep -iE "error" "$WORK/build.log" | head -20 >&2; exit 1; }

for bin in llama-cli llama-server llama-quantize; do
  test -x "$BUILD/bin/$bin" || { echo "❌ missing $bin" >&2; exit 1; }
  file "$BUILD/bin/$bin" | grep -q "ELF 32-bit" || { echo "❌ $bin is not a 32-bit ELF" >&2; exit 1; }
done
log "✅ all three binaries are ELF 32-bit ARM"

# --- EXECUTION PROOF (this is the part that makes the claim real) ------------------------------
# The hard evidence is the ABI probe: a native 32-bit ARM program that prints sizeof(void*).
# It cannot pass unless the process really has an ILP32 ABI.
log "ABI probe under $QEMU (aarch32) - must print ptr=4"
cat > "$WORK/abi_probe.c" <<'C'
#include <stdio.h>
int main(void){ printf("ptr=%zu\n", sizeof(void *)); return 0; }
C
arm-linux-gnueabihf-gcc -O2 "$WORK/abi_probe.c" -o "$WORK/abi_probe"
PROBE="$($QEMU -L /usr/arm-linux-gnueabihf "$WORK/abi_probe" 2>&1 | tr -d "\r")"
[ "$PROBE" = "ptr=4" ] || { echo "❌ ABI probe did NOT report a 32-bit pointer: $PROBE" >&2; exit 2; }
log "✅ ABI probe: $PROBE"

log "executing llama-cli (the real artifact) under $QEMU"
VER="$($QEMU -L /usr/arm-linux-gnueabihf "$BUILD/bin/llama-cli" --version 2>&1 | tr '\n' ' ')"
echo "$VER" | grep -q "armv7l" || { echo "❌ llama-cli did not report an armv7l build: $VER" >&2; exit 2; }
log "✅ $VER"

# Best effort: real generation from a 1.1 MB toy model. A CI network hiccup must not hide the
# fact that the binary already ran, so this block only *adds* evidence.
TINY="$WORK/stories260K.gguf"
if [ ! -f "$TINY" ]; then
  curl -sSL --max-time 120 -o "$TINY" "$TINY_GGUF_URL" || rm -f "$TINY"
fi
TOKENS=""
if [ -f "$TINY" ]; then
  TOKENS="$($QEMU -L /usr/arm-linux-gnueabihf "$BUILD/bin/llama-cli" \
      -m "$TINY" -p "Once upon a time" -n 16 --no-warmup -t 2 2>&1 | grep -E "Generation:" | tail -1)"
  log "generation: ${TOKENS:-<none captured>}"
else
  log "⚠️ toy GGUF unavailable - generation step skipped (binary execution still verified)"
fi

# Publish the binaries + a machine-readable receipt.
cp "$BUILD/bin/llama-cli" "$BUILD/bin/llama-server" "$BUILD/bin/llama-quantize" "$OUT_DIR/" 2>/dev/null || true
for lib in "$BUILD"/bin/*.so*; do [ -e "$lib" ] && cp -P "$lib" "$OUT_DIR/" 2>/dev/null || true; done
cat > "$OUT_DIR/armv7_receipt.json" <<JSON
{
  "target": "armeabi-v7a (armv7-a + NEON, hard-float)",
  "llama_cpp_commit": "$LLAMA_COMMIT",
  "binaries": ["llama-cli", "llama-server", "llama-quantize"],
  "elf": "32-bit ARM EABI5",
  "executed_under": "qemu-arm-static",
  "version_line": "$(echo "$VER" | sed 's/"/\\"/g')",
  "generation": "$(echo "${TOKENS:-}" | sed 's/"/\\"/g')",
  "training_note": "Inference only. Training needs a 64-bit host (x86_64 or aarch64): PyPI ships torch/numpy wheels for aarch64 but none for armv7l."
}
JSON
log "✅ receipt written to $OUT_DIR/armv7_receipt.json"
