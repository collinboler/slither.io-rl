#!/bin/bash
# Fine-tuning, with a quarter of the training starting from recorded live games (runs/death_scenes, from real_eval.py).
# Starts from the paper's own base agent and human clones; the paper's agent is update 75 of this stage.
# usage: ./finetune.sh [START_CHECKPOINT] [more ppo.py options]
cd "$(dirname "$0")"
./get_checkpoints.sh || exit 1
C=../runs/checkpoints
START=${1:-$C/base.pt}; shift
[ -d ../runs/death_scenes ] || { echo "no recordings yet: play some games first, e.g. python real_eval.py --games 50"; exit 1; }
python ppo.py --out ../runs/finetune --init-from "$START" --resume --critic-warmup 10 --scene-dir ../runs/death_scenes \
  --clones $C/human_clones.pt --scene-clones $C/human_clones_v2.pt "$@"
