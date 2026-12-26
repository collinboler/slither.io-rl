"""Training episodes that start from recorded live games (--scene-dir).

The simulator does not reach every situation that real games do, so a share of each training batch starts from recorded
ones, often a few seconds before the agent died. The policy in training then plays our snake. In half of the episodes the
other snakes are clones of human players; in the other half they repeat what they really did, for as long as that makes
sense (scene_replay.py).

  scenes.py        reads the recordings and picks start states
  replay.py        turns recordings into paths for the other snakes, in worker processes
  scene_sim.py     the simulator and observations for scenes; scene_replay.py and scene_clones.py move the other snakes"""
import random, time
from types import SimpleNamespace

import torch

from ppo_model import dist
from replay import ReplayPlanner
from scene_clones import Clones
from scene_replay import ReplayedSnakes
from scene_sim import CLONE, OFF, POLICY, SceneSim, observe, observe_far, pad_trails
from scenes import SceneLibrary, food_schedule, split_dirs
from sim import DELAY_P, DT, K, OBS_V2

MAX_SNAKES = 24  # per scene: ours and the nearest others
EARLY_STEPS = 3  # deaths before this step are not the policy's doing, since actions take effect with a delay
REWARD_SETTINGS = ("utility", "kill_coef", "upset_coef", "crowd_coef", "boost_crowd_coef", "death_coef", "boost_reward_scale",
                   "death_drop", "food_scale", "eat_mult", "boost_pellets", "enc_coef")
LOG_COLUMNS = ["scene_envs", "scene_files", "scene_death_p_death", "scene_death_p_mid", "scene_ret", "scene_len_s", "scene_sec",
               "scene_early_drop", "scene_rp_envs", "scene_rp_death_p_death", "scene_rp_death_p_mid", "scene_rp_dropped",
               "scene_rp_wait", "scene_rp_react"]


class SceneEnvs:
    """n recorded scenes played side by side for T steps."""

    def __init__(self, n, P, T, dev, seed, humanlike):
        self.n, self.N, self.P, self.T, self.dev = n, MAX_SNAKES, P, T, dev
        self.sim = SceneSim(n, self.N, P, dev, seed)
        self.clones = Clones(humanlike)

    def load(self, draws, plans):
        """Set up one episode per (Scene, StartFrame) in draws. plans: replay plan per env, None = clones drive the others."""
        sim, starts = self.sim, [start for _, start in draws]
        sim.clear()
        sim.Rv = torch.tensor([scene.R for scene, _ in draws], dtype=torch.float32, device=self.dev)
        e = torch.tensor([e for e, s in enumerate(starts) for _ in s.ids], device=self.dev)
        j = torch.tensor([j for s in starts for j in range(len(s.ids))], device=self.dev)
        trails = [t for s in starts for t in s.trails]
        count = torch.tensor([len(t) for t in trails], device=self.dev)
        trails = pad_trails(torch.cat(trails).to(self.dev), count, self.P)
        states = torch.cat([s.states for s in starts]).float().to(self.dev)
        sim.place(e, j, states, trails)
        # what our snake observes as its previous action
        sim.prev_off[:, 0] = torch.tensor([s.act_off for s in starts], device=self.dev)
        sim.q_boost[:, 0, -1] = torch.tensor([s.act_boost for s in starts], device=self.dev)
        u = sim.rand(self.n, self.N)
        sim.delay = torch.where(u < DELAY_P[0], 1, torch.where(u < DELAY_P[0] + DELAY_P[1], 2, 3))

        self.present = torch.zeros(self.n, self.N, dtype=torch.bool, device=self.dev)
        self.present[e, j] = True
        self.dead = torch.zeros_like(self.present)
        self.replay = ReplayedSnakes(plans, trails[j == 0], self.N, self.T, self.dev)
        sim.replayed = self.replay.slots
        ours = sim.head[:, 0]
        r = ours.norm(dim=-1, keepdim=True)
        away = torch.where(r > 1, ours / r.clamp(min=1e-6), torch.tensor([1.0, 0.0], device=self.dev))
        self.park = -0.9 * sim.Rv[:, None] * away  # unused rows wait on the other side of the arena
        self._load_food(draws)

    def _load_food(self, draws):
        parts, self.food_overflow = [], 0
        for e, (scene, start) in enumerate(draws):
            step, slot, item, appears, overflow = food_schedule(scene, start.frame, self.T)
            food = scene.food[item.long()]
            parts.append((step.long(), torch.full_like(step, e).long(), slot.long(), food[:, :2].float(),
                          (food[:, 2] * food[:, 2] / 10).float() * appears))  # a value of 0 means no food
            self.food_overflow += overflow
        step, *rest = (torch.cat(x) for x in zip(*parts))
        step, order = torch.sort(step, stable=True)
        self.food = [x[order].to(self.dev) for x in rest]
        self.first_food = torch.searchsorted(step, torch.arange(self.T + 1)).tolist()

    def update_food(self, t):
        env, slot, pos, val = (x[self.first_food[t]:self.first_food[t + 1]] for x in self.food)
        self.sim.food_pos[env, slot] = pos
        self.sim.food_val[env, slot] = val
        self.sim.food_t[env, slot] = float(self.sim.t)

    def begin_step(self, t):
        """Decide who controls each slot at step t and apply that step's records. Returns sim.bodies()."""
        sim, before = self.sim, self.sim.mode
        replay_mode, removed = self.replay.modes(sim, t)
        self.dead |= removed
        mode = torch.where(self.replay.envs[:, None], replay_mode, torch.where(self.present, CLONE, OFF))
        mode[:, 0] = POLICY
        sim.mode = torch.where(self.dead, OFF, mode).to(torch.int8)
        sim.park(self.park)
        if t > 0:  # step 0 is the start state
            self.replay.apply_records(sim, t, before)
        return sim.bodies()

    def our_obs(self, basic, bodies):
        return torch.cat([basic, observe_far(self.sim, bodies)], -1)

    def play_step(self, t, actor):
        """One step of all envs. Returns our snakes' (observation, steer, boost, log prob, reward, died)."""
        sim = self.sim
        self.update_food(t)
        bodies = self.begin_step(t)
        self.replay.react(sim, t, bodies)
        if t == 0:  # so that surrounding a snake already at the start earns nothing
            sim.phi[:, :1] = sim.enc_coef * sim.encircle_potential(*bodies[:2])
        driven = sim.mode == CLONE
        driven[:, 0] = True
        e, n = driven.nonzero(as_tuple=True)
        obs = observe(sim, e, n, bodies)
        ours = self.our_obs(obs[n == 0], bodies)
        sim.last_near[:, 0] = ours[:, :K].amax(-1)  # for the penalty on boosting in a crowd
        steer_dist, boost_dist = dist(actor, ours)
        steer, boost = steer_dist.sample(), boost_dist.sample()
        logp = steer_dist.log_prob(steer) + boost_dist.log_prob(boost)

        all_steer = torch.zeros(self.n, self.N, dtype=torch.long, device=self.dev)
        all_boost = torch.zeros(self.n, self.N, dtype=torch.bool, device=self.dev)
        c = n > 0
        if bool(c.any()):
            all_steer[:, 1:], all_boost[:, 1:] = self.clones.act(sim, e[c], n[c], obs[c], self.park, bodies)
        all_steer[:, 0], all_boost[:, 0] = steer, boost.bool()
        reward, dead, _ = sim.step(*self.replay.controls(sim, t, bodies[3], all_steer, all_boost))
        self.replay.follow_paths(sim, t + 1)
        self.dead |= dead & sim.active
        return ours, steer, boost, logp, reward[:, 0], dead[:, 0]

    @torch.no_grad()
    def rollout(self, actor, critic):
        """Play the loaded episodes. Returns (buffers, outcome). Buffers [T, n]: obs, s (steer), b (boost), lp (log prob), v
        (value), r (reward), d (1 = over) and valid (our snake was alive), and last_v [n], the value of the final state."""
        T, n, dev = self.T, self.n, self.dev
        buf = {"obs": torch.zeros(T, n, OBS_V2, device=dev), **{k: torch.zeros(T, n, device=dev) for k in ("lp", "v", "r")},
               **{k: torch.zeros(T, n, dtype=torch.long, device=dev) for k in ("s", "b")}, "d": torch.ones(T, n, device=dev),
               "valid": torch.zeros(T, n, dtype=torch.bool, device=dev)}
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        died_at = torch.full((n,), T, device=dev)
        self.clones.reset()
        for t in range(T):
            obs, s, b, lp, reward, died = self.play_step(t, actor)
            buf["obs"][t], buf["s"][t], buf["b"][t], buf["lp"][t], buf["valid"][t] = obs, s, b, lp, alive
            buf["v"][t] = torch.where(alive, critic(obs), 0.0)
            buf["r"][t] = torch.where(alive, reward, 0.0)
            buf["d"][t] = (died | ~alive).float()
            died_at = torch.where(died & alive, t, died_at)
            alive = alive & ~died
            if not bool(alive.any()):
                break
        buf["last_v"] = torch.zeros(n, device=dev)
        if bool(alive.any()):
            bodies = self.begin_step(T)
            basic = observe(self.sim, torch.arange(n, device=dev), torch.zeros(n, dtype=torch.long, device=dev), bodies)
            buf["last_v"] = torch.where(alive, critic(self.our_obs(basic, bodies)), 0.0)
        early = died_at < EARLY_STEPS
        buf["valid"] &= ~early
        # summed step by step, so that the total does not depend on how torch groups a sum
        total = torch.zeros(n, device=dev)
        for r in buf["r"]:
            total += r
        return buf, SimpleNamespace(died=~alive, early=early, total_reward=total)


class SceneTrainer:
    """What the training loop uses: rollout() gives one batch of scene episodes per update."""

    cols = LOG_COLUMNS

    def __init__(self, args, dev, OD, A_arena, P, humanlike_cls, out_dir, seed=0, planner=None):
        """A_arena: training streams of the arena; args.scene_frac of all streams will be scenes. P: body points per snake."""
        assert OD == OBS_V2, "scene episodes need the full observation"
        self.reload_min, self.out_dir, self.T = args.scene_reload_min, out_dir, args.T
        self.n = max(1, int(round(args.scene_frac / (1 - args.scene_frac) * A_arena)))
        self.replay_share = {"bc": 0.0, "mix": args.scene_replay_p, "replay": 1.0}[args.scene_others]
        self.planner = planner or ReplayPlanner(args.scene_replay_workers)
        self.draw_rng, self.replay_rng = random.Random(seed + 5), random.Random(seed + 8)
        self.lib = SceneLibrary(split_dirs(args.scene_dir), args.scene_holdout, P, MAX_SNAKES, args.scene_death_lead)
        humanlike = humanlike_cls(args.scene_actor_bc, dev, seed=seed + 6, shield=0.0)  # Clones applies the shield
        self.env = SceneEnvs(self.n, P, self.T, dev, seed + 7, humanlike)
        self.next_batch, self.errors = None, set()
        self.scan()
        print(f"scene episodes: {self.n} per update, {self.replay_share:g} of them with replayed snakes, "
              f"{self.planner.workers} replay workers; {self.lib.summary()}")

    def scan(self):
        self.last_scan = time.time()
        self.lib.scan()
        self.lib.write_holdout(self.out_dir)

    def maybe_reload(self):
        if self.reload_min > 0 and time.time() - self.last_scan >= 60 * self.reload_min:
            self.scan()

    def prepare_batch(self):
        """Draw the start states of a batch and start building its replay plans. None while there are no scenes."""
        draws = self.lib.draw(self.n, self.draw_rng)
        if not draws:
            return None
        replayed = [self.replay_rng.random() < self.replay_share for _ in draws]
        jobs = []
        for e, (scene, start) in enumerate(draws):
            last = len(scene.times) - 1
            if replayed[e] and start.frame == last:  # nothing to replay after the last frame: take another start
                others = [s for s in scene.starts if s.frame < last]
                replayed[e] = bool(others)
                if others:
                    start = self.replay_rng.choices(others)[0]
                    draws[e] = (scene, start)
            if replayed[e]:
                jobs.append((scene.path, start.frame, start.ids, MAX_SNAKES, self.T + 2, self.env.P))
        return draws, replayed, self.planner.submit(jobs)

    def collect_plans(self, replayed, submitted):
        """(plan per env, snakes left out for lack of slots). Clones take over in envs whose plan failed (None)."""
        results = iter(self.planner.collect(submitted))
        plans, n_left_out = [None] * len(replayed), 0
        for e in range(len(replayed)):
            if replayed[e]:
                plan, error = next(results)
                if error is None:
                    plans[e] = plan[0]
                    n_left_out += plan[1]
                elif error not in self.errors:
                    self.errors.add(error)
                    print(f"scenes: a replay plan failed, clones drive that episode: {error}")
        return plans, n_left_out

    def rollout(self, actor, critic, sim):
        """The buffers of SceneEnvs.rollout and "stats", or None while there are no scenes. sim: the arena, whose reward settings
        are copied because some change during training."""
        t0 = time.time()
        batch = self.next_batch or self.prepare_batch()
        if batch is None:
            return None
        draws, replayed, submitted = batch
        plans, n_left_out = self.collect_plans(replayed, submitted)
        waited = time.time() - t0
        self.next_batch = self.prepare_batch()  # its plans are built while this batch plays
        for k in REWARD_SETTINGS:
            setattr(self.env.sim, k, getattr(sim, k))
        self.env.load(draws, plans)
        buf, outcome = self.env.rollout(actor, critic)
        buf["stats"] = {**self.stats(draws, buf, outcome), "scene_rp_dropped": n_left_out, "scene_rp_wait": waited,
                        "scene_sec": time.time() - t0}
        return buf

    def stats(self, draws, buf, outcome):
        used = ~outcome.early
        n_used = max(1, int(used.sum()))
        from_death = torch.tensor([scene.died for scene, _ in draws], device=used.device)
        replayed = self.env.replay.envs

        def death_rate(which):
            which = which & used
            return outcome.died[which].double().mean().item()  # nan if there are none

        return {"scene_envs": self.n, "scene_files": len(self.lib.scenes), "scene_death_p_death": death_rate(from_death & ~replayed),
                "scene_death_p_mid": death_rate(~from_death & ~replayed),
                "scene_ret": (outcome.total_reward * used).sum().item() / n_used,
                "scene_len_s": buf["valid"].sum().item() / n_used * DT, "scene_early_drop": int(outcome.early.sum()),
                "food_overflow": self.env.food_overflow, "scene_rp_envs": int(replayed.sum()),
                "scene_rp_death_p_death": death_rate(from_death & replayed),
                "scene_rp_death_p_mid": death_rate(~from_death & replayed),
                "scene_rp_react": self.env.replay.n_reacted[replayed].float().mean().item()}
