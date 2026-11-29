#!/usr/bin/env bash
# Train a 12x12 snake policy with 4 parallel actors. Extra arguments are passed
# straight to the binary, so later flags override the defaults below.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x ./snake-ai ]; then
  ./scripts/build.sh
fi

mkdir -p models runs
./snake-ai train \
  --workers 4 \
  --width 12 --height 12 \
  --steps 250000 \
  --min-replay 3000 \
  --eps-decay 200000 \
  --save models/snake-12.dqn \
  --save-every 25000 \
  --save-replay 0 \
  --log runs/train.csv \
  "$@"
