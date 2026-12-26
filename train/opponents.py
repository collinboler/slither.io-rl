"""The snakes the learning policy trains against.

Slots in each arena: [ policy | past versions | human clones | heuristic bots | cutters | encirclers ]"""
import os

import torch
import torch.nn.functional as F

from ppo_model import Actor, actor_input, dist
from shield import shield_select, shield_table
from sim import N_STEER, cutter_action, encircler_action, heuristic_action


class Humanlike:
    """Snakes driven by a network cloned from recorded human players (bc_opponents.py). It is never trained here.

    Actions are sampled, not maximised, so the snakes stay as varied as the players they were cloned from.
    shield > 0 replaces a sampled move that would crash within that many seconds, since real players see the crash coming.
    """

    def __init__(self, path, device, seed=0, shield=0.0):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        weights = saved.get("actor", saved.get("state_dict", saved))
        self.net = Actor(weights["l1.weight"].shape[0], weights["l2.weight"].shape[0], in_dim=weights["l1.weight"].shape[1])
        self.net.load_state_dict(weights)
        self.net.to(device).eval().requires_grad_(False)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.shield = {"horizon": float(shield), "margin": 6.0} if shield > 0 else None
        self.steps, self.held_boost = 0, None

    def sample(self, logits):
        probs = F.softmax(logits.float(), -1).reshape(-1, logits.shape[-1])
        return torch.multinomial(probs, 1, generator=self.gen).view(logits.shape[:-1])

    @torch.no_grad()
    def act(self, sim, slots, obs):
        """Steering index and boost flag, both [envs, snakes], for the snakes in `slots`. Call once per simulator step."""
        steer_logits, boost_logits = self.net(actor_input(self.net, obs[:, slots]))
        steer, boost = self.sample(steer_logits), self.sample(boost_logits) == 1
        # Boost was recorded at 10 Hz and the simulator runs at 20 Hz: keep each choice for two steps, or it flickers.
        self.steps += 1
        if self.held_boost is not None and self.held_boost.shape == boost.shape and self.steps % 2 == 0:
            boost = self.held_boost
        self.held_boost = boost
        if self.shield:
            hit_step, horizon = shield_table(sim, slots, N_STEER, self.shield)
            safe_steer, safe_boost, _ = shield_select(hit_step, horizon, steer_logits.reshape(-1, N_STEER).float(),
                                                      steer.reshape(-1), boost.reshape(-1))
            steer, boost = safe_steer.view(steer.shape), safe_boost.view(boost.shape)
        return steer, boost


class Opponents:
    """Chooses the moves of every snake that is not being trained."""

    def __init__(self, args, device):
        self.frozen = None  # network holding a past version of the policy, set by the trainer
        self.clones = None
        if args.n_humanlike and os.path.isfile(args.clones):
            self.clones = Humanlike(args.clones, device, seed=args.seed + 2)
        elif args.n_humanlike:
            print(f"no human clones at {args.clones}: using heuristic bots in their place")
        n_clones = args.n_humanlike if self.clones else 0
        first_bot = args.n_policy + args.n_frozen + n_clones
        first_encircler = args.snakes - args.n_encirclers
        first_cutter = first_encircler - args.n_cutters
        self.slots = {
            "frozen": slice(args.n_policy, args.n_policy + args.n_frozen),
            "human": slice(args.n_policy + args.n_frozen, first_bot),
            "bot": slice(first_bot, first_cutter),
            "cutter": slice(first_cutter, first_encircler),
            "encircler": slice(first_encircler, args.snakes),
        }
        self.gen = torch.Generator(device=device).manual_seed(args.seed + 1)

    @torch.no_grad()
    def act(self, sim, obs):
        """Moves for all opponent slots, in slot order."""
        s, moves = self.slots, {}
        count = {k: v.stop - v.start for k, v in s.items()}
        if count["frozen"]:
            steer, boost = dist(self.frozen, obs[:, s["frozen"]])
        moves["bot"] = heuristic_action(obs[:, s["bot"]], self.gen)
        if count["cutter"]:
            moves["cutter"] = cutter_action(sim, s["cutter"], obs, self.gen)
        if count["encircler"]:
            moves["encircler"] = encircler_action(sim, s["encircler"], obs, self.gen)
        if self.clones:
            moves["human"] = self.clones.act(sim, s["human"], obs)
        if count["frozen"]:
            moves["frozen"] = steer.sample(), boost.sample().bool()
        order = [moves[k] for k in s if k in moves]
        return torch.cat([m[0] for m in order], 1), torch.cat([m[1] for m in order], 1)
