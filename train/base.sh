#!/bin/bash
# Base self-play training on one 24 GB GPU, with the paper's settings (the defaults in options.py).
# Continues where it stopped; Ctrl-C any time. The paper's run was warm-started from earlier versions of itself,
# so a run from scratch needs longer.
cd "$(dirname "$0")"
python ppo.py --out ../runs/base --resume "$@"
