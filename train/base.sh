#!/bin/bash
# Base self-play training (one 24 GB GPU). Continues where it stopped; Ctrl-C any time.
# The paper's run was warm-started from earlier versions of itself, so a run from scratch needs longer.
cd "$(dirname "$0")"
CLONES=../runs/bc_opponent.pt   # clones of human players (bc_opponents.py); without them those 80 snakes are heuristic bots
[ -f $CLONES ] && HUMANS="--n-humanlike 80 --humanlike-actor $CLONES"
python ppo.py --sim arena --envs 20 --snakes 480 --n-policy 160 --n-frozen 160 --n-cutters 25 --n-encirclers 40 $HUMANS \
  --encircler-size 3000 30000 --arena 14300 --food-center-pow 0.62 --spawn-big 0.02 --spawn-big-max 40000 --churn 120 \
  --death-drop 1.0 --big-respawn-p 0.15 --churn-drop 0.5 --food-density 79e-6 --K 48 \
  --utility sqrt --death-coef 2.0 --kill-coef 0.5 --upset-coef 0.5 --encircle-coef 0.2 --crowd-coef 0.003 --boost-crowd-coef 0.03 \
  --lr 1e-4 --ent 0.005 --T 128 --minibatches 8 --macro-encircle --obs-v2 --out ../runs/base --resume "$@"
