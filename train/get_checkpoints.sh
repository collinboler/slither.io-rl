#!/bin/bash
# Downloads what the paper's fine-tuning started from into runs/checkpoints: the base agent and the clones of human players.
cd "$(dirname "$0")/.." && mkdir -p runs/checkpoints
for f in base.pt human_clones.pt human_clones_v2.pt; do
  [ -f runs/checkpoints/$f ] || curl -fL -o runs/checkpoints/$f https://github.com/collinboler/slither.io-rl/releases/download/checkpoints/$f || exit 1
done
