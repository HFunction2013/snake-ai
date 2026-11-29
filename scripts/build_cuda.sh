#!/usr/bin/env bash
# Build snake-ai with the CUDA backend enabled.
#
# Requires the CUDA toolkit (nvcc) and a host C compiler. Set CUDA_ARCH to target
# a specific GPU generation, e.g. CUDA_ARCH=sm_86 (default: whatever nvcc picks).
set -euo pipefail
cd "$(dirname "$0")/.."

CC=${CC:-gcc}
NVCC=${NVCC:-nvcc}
mkdir -p build
ARCH_FLAG=()
if [ -n "${CUDA_ARCH:-}" ]; then
  ARCH_FLAG=("-arch=${CUDA_ARCH}")
fi

(
  cd build
  "$CC" -O3 -std=c11 -Wall -Wextra -DSNAKE_CUDA -D__USE_MINGW_ANSI_STDIO=1 -D_POSIX_C_SOURCE=200809L -I../src -c ../src/*.c
  "$NVCC" -O3 -DSNAKE_CUDA "${ARCH_FLAG[@]}" -I../src -c ../src/net_cuda.cu -o net_cuda.o
  "$NVCC" -o ../snake-ai ./*.o -lcudart -lm
)

echo "built ./snake-ai with CUDA backend"
echo "verify with: ./snake-ai selftest --device cuda"
