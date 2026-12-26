# slither.io-rl

An AI that taught itself slither.io and now plays real people in your browser.

**Paper:** [Outperforming Existing Slither.io Bots with Sim-to-Real Reinforcement Learning](paper/slitherai-paper.pdf) (arXiv soon)

![The agent (green) gets surrounded and escapes](demo.gif)

*The agent is green. It gets surrounded, waits it out, and climbs to 4th out of about 450 players.*

| Agent | Mean length |
|---|---|
| Best published learned agent (NEAT, 2019) | 502 |
| Open-source hand-written bot, our test setup | 903 |
| Best published hand-written bot (2019) | 4,461 |
| **This agent, 218 live games** | **7,079** |

Half of its 283 live games passed 7,300.

## Watch it play

**No install:** [open the demo in Google Colab](https://colab.research.google.com/github/collinboler/slither.io-rl/blob/main/demo.ipynb) and press Run all. It plays in the simulator.

**The real game:**

1. Download this repo (Code → Download ZIP) and unzip it.
2. In Chrome, open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and pick the `extension` folder.
3. Open [slither.io](http://slither.io) and press Play. It drives.

The trained agent from the paper is included. Turn the extension off to play yourself.

## Run the code

You need Python 3.10+. No GPU needed for this part:

```bash
git clone https://github.com/collinboler/slither.io-rl && cd slither.io-rl
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cd train
python render.py ../extension/policy.json play.gif --seconds 10   # GIF of the agent in the simulator
python evaluate.py ../extension/policy.json --minutes 1            # against scripted snakes
python ppo.py --dry-run                                            # a few training steps, as a self-check
```

It starts slow and wins by not dying, so give `evaluate.py` 12 minutes of game time (about 10 real minutes on a laptop) for a fair test. I got an average length of 1,965, against 441 for the scripted snakes.

Play real games from Python (scores go to `runs/real_eval.jsonl`):

```bash
playwright install chromium
python real_eval.py --games 5
```

## Train your own

You need an NVIDIA GPU with about 24 GB of memory. I used an RTX 3090. Lower `--envs` if yours is smaller.

```bash
./base.sh                    # 1. self-play in the simulator, writes runs/base/policy.json
python real_eval.py ../runs/base/policy.json --games 50   # 2. play live games and record them
python bc_opponents.py       # 3. clone the human players it met, to use as opponents
./finetune.sh                # 4. fine-tune from situations recorded in live games
```

To play with your own agent, copy its `policy.json` into `extension/`. Repeat steps 2 to 4 as often as you like.

Your scores will differ from mine: I started from earlier versions of the agent, and I didn't include the recordings of other players.

## Where things are

| Paper | Code |
|---|---|
| Simulator | `train/sim.py` (physics, observations, reward), `train/arena.py` (480-snake arena) |
| Agent | `train/ppo_model.py`, `extension/` (the same agent in the browser; start at `bot.js`) |
| Training | `train/ppo.py`, `train/opponents.py`, `train/options.py` (every setting), `train/base.sh` |
| Human clones | `train/bc_opponents.py` |
| Fine-tuning on real situations | `train/scene_envs.py`, `train/scenes.py`, `train/replay.py`, `train/finetune.sh` |
| Live evaluation | `train/real_eval.py` |
| Figures and statistics | `paper/analysis/` (`python paper/analysis/stats.py`, `figures.py`) |

To check that the browser agent matches the simulator (needs Node):

```bash
python tests/dump_state.py extension/policy.json --out parity.json && node tests/parity.mjs parity.json extension/policy.json
```

## Please play fair

You're playing against real people, so don't flood servers with bots, and respect the game's terms. Not affiliated with slither.io.

## Cite

```bibtex
@misc{boler2026slither,
  title  = {Outperforming Existing Slither.io Bots with Sim-to-Real Reinforcement Learning},
  author = {Boler, Collin},
  year   = {2026},
  url    = {https://github.com/collinboler/slither.io-rl}
}
```

MIT license.
