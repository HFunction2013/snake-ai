#!/usr/bin/env bash
# Build snake-ai with the host C compiler.
set -euo pipefail
cd "$(dirname "$0")/.."

CC=${CC:-gcc}
EXTRA=${EXTRA_CFLAGS:-}
"$CC" -O3 -std=c11 -Wall -Wextra -D__USE_MINGW_ANSI_STDIO=1 -D_POSIX_C_SOURCE=200809L $EXTRA -Isrc src/*.c -o snake-ai -lm
echo "built ./snake-ai"
