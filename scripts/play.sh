#!/usr/bin/env bash
# Watch a trained model play. Keys: q = quit, p = pause, r = restart episode.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x ./snake-ai ]; then
  ./scripts/build.sh
fi

MODEL=${MODEL:-models/snake-12.dqn}
./snake-ai play --model "$MODEL" --fps 15 --visual "$@"
