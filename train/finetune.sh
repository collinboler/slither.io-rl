#!/bin/bash
# Fine-tuning, with a quarter of the training starting from recorded live games (runs/death_scenes, from real_eval.py).
# The paper's agent is update 75 of this stage. usage: ./finetune.sh [START_CHECKPOINT]
cd "$(dirname "$0")"
START=${1:-../runs/base/latest.pt}
python ppo.py --out ../runs/finetune --init-from "$START" --resume --critic-warmup 10 --scene-dir ../runs/death_scenes
