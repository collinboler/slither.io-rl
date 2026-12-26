#!/bin/bash
# Fine-tuning with a quarter of the training streams starting from recorded live games (runs/death_scenes, from real_eval.py).
# The paper's agent is update 75 of this stage. usage: ./finetune.sh [START_CHECKPOINT]
cd "$(dirname "$0")"
START=${1:-../runs/base/latest.pt}; CLONES=../runs/bc_opponent.pt
[ -f $CLONES ] || { echo "needs $CLONES: record games with real_eval.py, then run bc_opponents.py"; exit 1; }
python ppo.py --sim arena --envs 20 --snakes 480 --n-policy 160 --n-frozen 160 --n-cutters 25 --n-encirclers 40 \
  --n-humanlike 80 --humanlike-actor $CLONES \
  --encircler-size 3000 30000 --arena 14300 --food-center-pow 0.62 --spawn-big 0.02 --spawn-big-max 40000 --churn 120 \
  --death-drop 1.0 --big-respawn-p 0.15 --churn-drop 0.5 --food-density 79e-6 --K 48 \
  --utility sqrt --death-coef 2.0 --kill-coef 0.5 --upset-coef 0.5 --encircle-coef 0.2 --crowd-coef 0.003 --boost-crowd-coef 0.03 \
  --lr 1e-4 --ent 0.005 --T 128 --minibatches 8 --macro-encircle --obs-v2 --out ../runs/finetune --init-from "$START" --resume \
  --critic-warmup 10 --scene-dir ../runs/death_scenes --scene-frac 0.25 --scene-death-lead 2 6 \
  --scene-actor-bc $CLONES --scene-others mix --scene-replay-p 0.5
