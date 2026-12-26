"""PPO self-play training in the simulated slither.io arena.

The policy plays against its own past versions, clones of human players and scripted snakes (opponents.py). Every life is
one episode. With --scene-dir, some episodes start from situations recorded in live games (scene_envs.py).
base.sh and finetune.sh hold the commands from the paper; `python ppo.py --dry-run` is a quick check on the CPU."""
import copy
import os
import random
import shutil
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn

from arena import ArenaSim
from opponents import Humanlike, Opponents
from options import parse_args
from ppo_model import Actor, Critic, dist, export_json
from sim import DT, MACRO_ENCIRCLE, N_STEER, OBS_V2

N_ACTIONS = N_STEER + 1  # the fixed turning angles, plus "encircle"
POOL_SIZE = 20  # past versions kept as opponents


class RunningStd:
    """Running standard deviation, used to keep rewards on a constant scale."""

    def __init__(self):
        self.n, self.mean, self.m2 = 1e-4, 0.0, 1.0

    def update(self, x):
        x = x.cpu().double()
        n, mean, var = x.numel(), x.mean().item(), x.var().item()
        delta, total = mean - self.mean, self.n + n
        self.mean += delta * n / total
        self.m2 = (self.m2 * self.n + var * n + delta * delta * self.n * n / total) / total
        self.n = total

    @property
    def std(self):
        return max(self.m2, 1e-8) ** 0.5


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"  # mps = the GPU in Apple computers


def make_sim(args, device):
    sim = ArenaSim(args.envs, args.snakes, K=args.K, P=128 if args.dry_run else 400, food_density=args.food_density,
                   F_dead=args.F_dead, F_boost=args.F_boost, R=args.arena, device=device, seed=args.seed,
                   spawn_big=args.spawn_big, obs_v2=True)
    sim.spawn_big_max, sim.big_respawn_p, sim.big_range = args.spawn_big_max, args.big_respawn_p, tuple(args.encircler_size)
    sim.death_drop, sim.churn_drop, sim.churn_tau = args.death_drop, args.churn_drop, args.churn
    sim.food_center_pow = args.food_center_pow
    sim.utility, sim.death_coef, sim.kill_coef = args.utility, args.death_coef, args.kill_coef
    sim.upset_coef, sim.crowd_coef, sim.boost_crowd_coef = args.upset_coef, args.crowd_coef, args.boost_crowd_coef
    sim.enc_coef, sim.enc_slots = args.encircle_coef, args.n_policy
    sim.churn_slots[args.n_policy:] = True
    sim.big_slots[args.snakes - args.n_encirclers:] = True
    sim.reset()
    return sim


def gae(rewards, values, dones, last_value, gamma, lam):
    """Generalised advantage estimates for [steps, streams]."""
    adv = torch.zeros_like(rewards)
    running = torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        next_value = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        alive = 1 - dones[t]
        delta = rewards[t] + gamma * next_value * alive - values[t]
        running = delta + gamma * lam * alive * running
        adv[t] = running
    return adv


class Trainer:
    def __init__(self, args, planner=None):
        self.args, self.dev = args, pick_device(args.device)
        os.makedirs(args.out, exist_ok=True)
        self.path = os.path.join(args.out, "latest.pt")
        self.use_clones()
        # Built before seeding, so the policy starts the same with or without human clones.
        self.opponents = Opponents(args, self.dev)
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

        self.sim = make_sim(args, self.dev)
        self.actor = Actor(n_steer=N_ACTIONS, in_dim=OBS_V2).to(self.dev)
        self.critic = Critic(in_dim=OBS_V2).to(self.dev)
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params, lr=args.lr, eps=1e-5)
        self.frozen = self.opponents.frozen = Actor(n_steer=N_ACTIONS, in_dim=OBS_V2).to(self.dev).eval()
        self.pool, self.reward_std, self.start = [], RunningStd(), 0
        self.load()

        self.streams = args.envs * args.n_policy
        self.scenes = None
        if args.scene_dir:
            from scene_envs import SceneTrainer
            self.scenes = SceneTrainer(args, self.dev, OBS_V2, self.streams, self.sim.P, Humanlike, args.out,
                                       seed=args.seed, planner=planner)
        self.scene_cols = self.scenes.cols if self.scenes else []
        self.make_buffers()
        self.obs = self.sim.obs()

    def use_clones(self):
        """Keep a copy of the clones in the run folder, so retraining them never changes a run that is resumed later."""
        args = self.args
        kept = os.path.join(args.out, "humanlike_actor.pt")
        if os.path.isfile(args.clones) and not (args.resume and os.path.isfile(kept)):
            shutil.copy(args.clones, kept)
        if os.path.isfile(kept):
            args.clones = kept
        elif args.scene_dir:
            raise SystemExit(f"--scene-dir needs human clones, and {args.clones} does not exist (see bc_opponents.py)")
        args.scene_actor_bc = args.scene_clones or args.clones

    def make_buffers(self):
        T, A = self.args.T, self.streams
        self.buf = {k: torch.zeros(T, A, device=self.dev) for k in ("lp", "v", "r", "d")}
        self.buf.update({k: torch.zeros(T, A, dtype=torch.long, device=self.dev) for k in ("s", "b")})
        self.buf["obs"] = torch.zeros(T, A, OBS_V2, device=self.dev)

    # ---------- checkpoints ----------
    def load(self):
        args = self.args
        resume = args.resume and os.path.exists(self.path)
        if resume or args.init_from:
            saved = torch.load(self.path if resume else args.init_from, map_location=self.dev, weights_only=False)
            self.actor.load_state_dict(saved["actor"])
            self.critic.load_state_dict(saved["critic"])
            self.pool = saved.get("pool", [])
            self.reward_std.__dict__.update(saved["ret_rms"])
            if resume:
                self.opt.load_state_dict(saved["opt"])
                self.start = saved["update"] + 1
            print(f"resumed at update {self.start}" if resume else f"started from {args.init_from}")
        if not self.pool:
            self.pool.append(copy.deepcopy(self.actor.state_dict()))
        self.frozen.load_state_dict(self.pool[-1])

    def save(self, update, steps):
        out = self.args.out
        self.pool.append({k: v.cpu().clone() for k, v in self.actor.state_dict().items()})
        self.pool = self.pool[-POOL_SIZE:]
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "opt": self.opt.state_dict(),
                    "pool": self.pool, "ret_rms": self.reward_std.__dict__, "update": update, "args": vars(self.args)},
                   self.path + ".tmp")
        os.replace(self.path + ".tmp", self.path)  # a crash while saving can't damage the last checkpoint
        torch.save(self.actor.state_dict(), os.path.join(out, f"actor_{update:06d}.pt"))
        export_json(self.actor, os.path.join(out, "policy.json"), {"update": update, "steps": steps})
        shutil.copy(os.path.join(out, "policy.json"), os.path.join(out, f"policy_{update:06d}.json"))

    # ---------- one update ----------
    @torch.no_grad()
    def rollout(self):
        """Play T steps in every arena. Fills the buffers; returns the value of the last state and some statistics."""
        args, sim, buf = self.args, self.sim, self.buf
        E, NP, first_bot = args.envs, args.n_policy, self.opponents.slots["bot"].start
        groups = {"pol": slice(0, NP), "frz": self.opponents.slots["frozen"], "bot": slice(first_bot, args.snakes)}
        lengths, ages, kills = {k: [] for k in groups}, [], 0.0
        boosting, encircling = torch.zeros((), device=self.dev), torch.zeros((), device=self.dev)
        for t in range(args.T):
            mine = self.obs[:, :NP].reshape(self.streams, OBS_V2)
            steer_dist, boost_dist = dist(self.actor, mine)
            steer, boost = steer_dist.sample(), boost_dist.sample()
            buf["obs"][t], buf["s"][t], buf["b"][t] = mine, steer, boost
            buf["lp"][t] = steer_dist.log_prob(steer) + boost_dist.log_prob(boost)
            buf["v"][t] = self.critic(mine)
            their_steer, their_boost = self.opponents.act(sim, self.obs)
            reward, done, info = sim.step(torch.cat([steer.view(E, NP), their_steer], 1),
                                          torch.cat([boost.view(E, NP).bool(), their_boost], 1))
            buf["r"][t], buf["d"][t] = reward[:, :NP].reshape(-1), done[:, :NP].reshape(-1).float()
            self.obs = sim.obs()

            boosting += sim.boosting[:, :NP].float().mean()
            encircling += (steer == MACRO_ENCIRCLE).float().mean()
            if t % 8 == 0:  # sampled, because reading a number back from the GPU is slow
                kills += 8 * sim.kills[:, :NP].sum().item()
            slot = info["dead"].nonzero(as_tuple=True)[1]
            for name, s in groups.items():
                lengths[name].append(info["death_S"][(slot >= s.start) & (slot < s.stop)])
            ages.append(info["death_age"][slot < NP].float())
        last_value = self.critic(self.obs[:, :NP].reshape(self.streams, OBS_V2))
        mean = lambda parts: torch.cat(parts).mean().item() if sum(map(len, parts)) else 0.0
        return last_value, {"death": {k: mean(v) for k, v in lengths.items()}, "life": mean(ages) * DT, "kills": kills,
                            "boost": boosting.item() / args.T, "encircle": encircling.item() / args.T}

    def make_batch(self, last_value, scene):
        """Flatten the arena streams, and the scene streams if there are any, into one batch."""
        args, buf = self.args, self.buf
        self.reward_std.update(buf["r"])
        adv = gae(buf["r"] / self.reward_std.std, buf["v"], buf["d"], last_value, args.gamma, args.lam)
        parts = [{**{k: buf[k].flatten(0, 1) for k in ("obs", "s", "b", "lp", "v")}, "adv": adv.flatten(),
                  "ret": (adv + buf["v"]).flatten()}]
        if scene is not None:
            adv = gae(scene["r"] / self.reward_std.std, scene["v"], scene["d"], scene["last_v"], args.gamma, args.lam)
            alive = scene["valid"].flatten()  # a scene stream ends when our snake dies
            parts.append({**{k: scene[k].flatten(0, 1)[alive] for k in ("obs", "s", "b", "lp", "v")},
                          "adv": adv.flatten()[alive], "ret": (adv + scene["v"]).flatten()[alive]})
        return {k: torch.cat([p[k] for p in parts]) if len(parts) > 1 else parts[0][k] for k in parts[0]}

    def optimise(self, batch, critic_only):
        """The PPO epochs over one batch. Returns mean entropy, value loss and KL divergence."""
        args, logs = self.args, []
        size = len(batch["obs"]) // args.minibatches
        for _ in range(args.epochs):
            order = torch.randperm(len(batch["obs"]), device=self.dev)
            for i in range(args.minibatches):
                mb = {k: v[order[i * size:(i + 1) * size]] for k, v in batch.items()}
                steer_dist, boost_dist = dist(self.actor, mb["obs"])
                log_ratio = steer_dist.log_prob(mb["s"]) + boost_dist.log_prob(mb["b"]) - mb["lp"]
                ratio = log_ratio.exp()
                adv = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8)
                policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                value = self.critic(mb["obs"])
                clipped = mb["v"] + (value - mb["v"]).clamp(-args.clip * 5, args.clip * 5)
                value_loss = 0.5 * torch.max((value - mb["ret"]) ** 2, (clipped - mb["ret"]) ** 2).mean()
                entropy = steer_dist.entropy().mean() + 0.5 * boost_dist.entropy().mean()
                loss = 0.5 * value_loss
                if not critic_only:
                    loss = policy_loss + loss - args.ent * entropy
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 0.5)
                self.opt.step()
                logs.append([entropy.item(), value_loss.item(), ((ratio - 1) - log_ratio).mean().item()])
        return np.mean(logs, 0)

    # ---------- the loop ----------
    def train(self):
        args, sim, NP = self.args, self.sim, self.args.n_policy
        columns = ["update", "steps", "sps", "pol_S", "pol_deathS", "pol_age", "frz_deathS", "bot_deathS", "pol_maxS",
                   "all_maxS", "pol_kills", "ent", "vloss", "kl", "boost_frac"] + self.scene_cols
        per_update = args.T * args.envs * args.snakes
        began = time.time()
        with open(os.path.join(args.out, "log.csv"), "a") as log:
            if self.start == 0:
                log.write(",".join(columns) + "\n")
            for update in range(self.start, args.updates):
                t0, steps = time.time(), (update + 1) * per_update
                if self.scenes:
                    self.scenes.maybe_reload()
                last_value, stats = self.rollout()
                scene = self.scenes.rollout(self.actor, self.critic, sim) if self.scenes else None
                entropy, value_loss, kl = self.optimise(self.make_batch(last_value, scene), update < args.critic_warmup)

                speed, scene_stats = int(per_update / (time.time() - t0)), scene["stats"] if scene else {}
                row = [update, steps, speed, sim.S[:, :NP].mean().item(), stats["death"]["pol"], stats["life"],
                       stats["death"]["frz"], stats["death"]["bot"], sim.S[:, :NP].max().item(), sim.S.max().item(),
                       stats["kills"], entropy, value_loss, kl, stats["boost"]]
                row += [float(scene_stats.get(c, float("nan"))) for c in self.scene_cols]
                log.write(",".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in row) + "\n")
                log.flush()
                if update % 5 == 0:
                    self.report(row, stats, scene_stats)
                if update % args.snap_every == 0 and update > 0:
                    self.save(update, steps)
                if update % 10 == 0:  # next past version to play against: often the newest, sometimes an old one
                    self.frozen.load_state_dict(self.pool[-1] if random.random() < 0.5 else random.choice(self.pool))
                if time.time() - began > args.hours * 3600:
                    break

    def report(self, row, stats, scene):
        text = (f"update {row[0]}  {row[1] / 1e6:.1f}M steps  {row[2]} steps/s  length at death: policy {row[4]:.0f}, "
                f"past {row[6]:.0f}, bots {row[7]:.0f}  life {row[5]:.1f}s  longest {row[8]:.0f}  boost {row[14]:.1%}  "
                f"encircle {stats['encircle']:.1%}  entropy {row[11]:.2f}  kl {row[13]:.4f}")
        if scene:
            text += f"  scenes {scene['scene_envs']} from {scene['scene_files']} files"
        print(text, flush=True)


def dry_run(args):
    """Train on synthetic recordings and random clones in a temporary folder, then check what was written."""
    from scenes import write_synthetic_scenes
    with tempfile.TemporaryDirectory() as tmp:
        args.out, args.clones, args.scene_dir = (os.path.join(tmp, x) for x in ("run", "clones.pt", "scenes"))
        args.scene_dir = [args.scene_dir]
        torch.save({"actor": Actor().state_dict()}, args.clones)
        write_synthetic_scenes(args.scene_dir[0], 6)
        Trainer(args).train()
        rows = open(os.path.join(args.out, "log.csv")).read().splitlines()
        assert len(rows) == 1 + args.updates and "nan" not in rows[-1].split(",")[:15], rows[-1]
        args.resume = True
        assert Trainer(args).start == args.updates, "the checkpoint did not resume where it stopped"
        assert os.path.getsize(os.path.join(args.out, "policy.json")) > 1e6
    print("dry run ok")


def main():
    args = parse_args()
    if args.dry_run:
        return dry_run(args)
    planner = None
    if args.scene_dir and args.scene_others != "bc" and args.scene_replay_workers > 0:
        # Worker processes are forked here, while this process is still small and hasn't touched the GPU.
        from replay import ReplayPlanner
        planner = ReplayPlanner(args.scene_replay_workers, start=True)
    Trainer(args, planner).train()


if __name__ == "__main__":
    main()
