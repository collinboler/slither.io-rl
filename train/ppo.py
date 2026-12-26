"""PPO self-play trainer for the simulated slither.io arena.

Snakes in one arena: [ learning policy | frozen past snapshots | clones of human players | heuristic bots | cutters | encirclers ].
Every life is an episode. With --scene-dir, a share of the episodes starts from recorded real game states (scene_train.py).
The commands used for the paper are base.sh and finetune.sh; `python ppo.py --dry-run` is a quick self-check on the CPU."""
import argparse, copy, json, os, random, shutil, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim import (SlitherSim, heuristic_action, cutter_action, encircler_action, OBS_DIM, N_STEER, N_SCALARS, MACRO_ENCIRCLE,
                 ACT_OFFSETS, wrap)
from ppo_model import (Actor, Critic, dist, export_json, expand_actor, expand_adam_state, steer_count, expand_input,
                       expand_adam_input, actor_input, in_dim_of)

HERE = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=256)
p.add_argument("--snakes", type=int, default=16)
p.add_argument("--n-policy", type=int, default=9)
p.add_argument("--n-frozen", type=int, default=3)
p.add_argument("--arena", type=float, nargs="+", default=[4500])
p.add_argument("--spawn-big", type=float, default=0.0)
p.add_argument("--init-from", default="")
p.add_argument("--n-cutters", type=int, default=0)
p.add_argument("--n-encirclers", type=int, default=0)
p.add_argument("--n-humanlike", type=int, default=0,
               help="snakes per env, taken from the heuristic-bot share, driven by the behaviour-cloned real-player Actor")
p.add_argument("--humanlike-actor", default="../runs/bc_opponent.pt",
               help="behaviour-cloned Actor checkpoint for --n-humanlike (relative paths: cwd, then this script's dir)")
p.add_argument("--humanlike-prev", default="action", choices=["action", "heading"],
               help="obs scalars 8-9 of human-like snakes: 'action' = the sim's own (last chosen offset), which is what "
                    "recorder format opp-v2 stores; 'heading' = heading change over the last 100 ms, only for a BC "
                    "model trained on opp-v1 recordings")
p.add_argument("--humanlike-hold", type=int, default=1,
               help="human-like snakes draw a new steering sample every this many sim steps (staggered by age) and in "
                    "between steer at the ABSOLUTE direction it chose, like a player's mouse; 1 = a fresh sample every "
                    "step (as before). The cloned label is the action ~180 ms ahead, so 4 (200 ms) matches its time scale")
p.add_argument("--humanlike-temp", type=float, default=1.0,
               help="softmax temperature of the human-like steer and boost sampling (1 = as cloned)")
p.add_argument("--humanlike-shield", type=float, default=0.0, metavar="SECONDS",
               help="collision shield for the human-like snakes (shield.py, sampled mode): a sampled action that would hit a "
                    "body / predicted head / the wall within this lookahead is replaced by the most likely safe one, like a "
                    "player who sees the screen; 0 = off (as before). Calibrates how often they blunder into bodies")
p.add_argument("--humanlike-shield-margin", type=float, default=6.0, help="px margin of --humanlike-shield (shield.py default 6)")
p.add_argument("--humanlike-mouse", action="store_true",
               help="human-like snakes keep an absolute target heading (the player's mouse): a sampled offset in the same "
                    "ACT_OFFSETS bin as the target's remaining offset keeps the target (the cloned label is the binned "
                    "wang - ang, which shrinks while the snake turns), any other bin moves it; the snake steers at the bin "
                    "nearest the target. Off (default): every sample is a new offset from the current heading, so a "
                    "repeated turn bin keeps turning past where the player would stop")
p.add_argument("--bot-shield", type=float, default=0.0, metavar="SECONDS",
               help="collision shield for the scripted cutters and encirclers (shield.py): their move is kept when it is "
                    "safe within this lookahead, else the safe steering offset nearest to it; 0 = off (as before)")
p.add_argument("--dry-run", action="store_true",
               help="check the slot layout and the human-like Actor on synthetic observations (CPU), then exit; with "
                    "--obs-v2 also widening checks and a few CPU updates on a tiny sim (temp dir)")
p.add_argument("--encircler-size", type=float, nargs=2, default=[1500, 8000])
p.add_argument("--encircler-boost-p", type=float, default=1.0,
               help="probability an engaged encircler bot boosts in a step (closer than 900 px to its prey); 1 = as before")
p.add_argument("--encircler-drop", type=float, default=1.0,
               help="encircler bots (big slots) drop this fraction of the normal --death-drop when they die or quit; "
                    "scripted hunters blunder into bodies far more often than skilled big players, so their mass would "
                    "flood the arena with orbs (1 = as before)")
p.add_argument("--encircler-target", default="nearest", choices=["nearest", "biggest"],
               help="encircler bots' prey among the snakes they can wrap (< 2x their size): the nearest one (as before) "
                    "or the biggest one within 1500 px that is not another encircler (real hunters go for mass)")
p.add_argument("--kill-coef", type=float, default=0.0)
p.add_argument("--utility", default="log", choices=["log", "sqrt"])
p.add_argument("--upset-coef", type=float, default=0.0, help="bonus for killing snakes bigger than you")
p.add_argument("--crowd-coef", type=float, default=0.0, help="per-step bonus for nearby enemy heads")
p.add_argument("--boost-crowd-coef", type=float, default=0.0, help="per-step cost for boosting next to enemy bodies")
p.add_argument("--churn", type=float, default=0.0, help="mean lifetime (s) of non-learning snakes (player churn)")
p.add_argument("--sim", default="pool", choices=["pool", "arena"], help="arena = real-scale ArenaSim")
p.add_argument("--encircle-coef", type=float, default=0.0, help="potential shaping for circling smaller snakes (arena)")
p.add_argument("--K", type=int, default=48)
p.add_argument("--food-density", type=float, default=79e-6)
p.add_argument("--F-dead", type=int, default=32768)
p.add_argument("--F-boost", type=int, default=65536)
p.add_argument("--no-boost-pellets", action="store_true")
p.add_argument("--spawn-big-max", type=float, default=6000)
p.add_argument("--death-drop", type=float, default=0.6)
p.add_argument("--food-scale", type=float, default=1.0)
p.add_argument("--churn-drop", type=float, default=0.0)
p.add_argument("--eat-mult", type=float, default=1.0)
p.add_argument("--death-coef", type=float, default=1.0, help="multiplier on the death penalty")
p.add_argument("--big-respawn-p", type=float, default=1.0)
p.add_argument("--spawn-frac", type=float, default=0.85,
               help="snakes (re)spawn uniformly within this fraction of the arena radius (best of 8 candidates); 0.85 = as before")
p.add_argument("--food-vis-sectors", type=int, default=-1,
               help="observation: only food within this many 480 px map sectors of our head's sector is known, for the v1 "
                    "food features and the far block (2 = a 5x5 window); -1 = as before (v1: all food, far block: 7x7)")
p.add_argument("--food-center-pow", type=float, default=0.5, help=">0.5 concentrates natural food toward the arena center")
p.add_argument("--kill-coef-final", type=float, default=None, help="anneal kill coef to this over --boost-anneal updates")
p.add_argument("--boost-scale0", type=float, default=1.0, help="initial boost-cost reward scale, annealed to 1")
p.add_argument("--boost-anneal", type=int, default=300, help="updates to anneal boost scale")
p.add_argument("--T", type=int, default=64)
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--minibatches", type=int, default=8)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--gamma", type=float, default=0.997)
p.add_argument("--lam", type=float, default=0.95)
p.add_argument("--clip", type=float, default=0.2)
p.add_argument("--ent", type=float, default=0.01)
p.add_argument("--updates", type=int, default=100000)
p.add_argument("--hours", type=float, default=1e9)
p.add_argument("--out", default="runs/r1")
p.add_argument("--resume", action="store_true")
p.add_argument("--snap-every", type=int, default=25)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--macro-encircle", action="store_true",
               help="17th steering action ENCIRCLE for the learning policy (scripted spiral around the best target, "
                    "sim.encircle_offsets); 16-steer checkpoints from --init-from/--resume are widened (expand_actor)")
p.add_argument("--macro-bias", type=float, default=-2.0,
               help="initial ENCIRCLE logit when a 16-steer learner is widened for --macro-encircle (zero weights)")
p.add_argument("--obs-v2", action="store_true",
               help="observation v2 (sim.OBS_V2 inputs: v1 + the FAR block) for the learner, critic and pool; 298-input "
                    "checkpoints from --init-from/--resume (and their pool, Adam moments) are widened (expand_input)")
p.add_argument("--critic-warmup", type=int, default=0, metavar="N",
               help="updates 0..N-1 (the absolute update index, so a --resume inside the warm-up finishes it) train only "
                    "the critic: no policy or entropy gradient, so the actor and its Adam moments stay as loaded; "
                    "rollouts, the reward normaliser, snapshots and the log run as usual (0 = off, as before)")
sp_ = p.add_argument_group("real-scene episodes (scene_train.py; off unless --scene-dir and --scene-frac > 0)")
sp_.add_argument("--scene-dir", action="append", default=[], metavar="DIR",
                 help="recorded scene directories (repeatable or a comma list), e.g. ../runs/death_scenes")
sp_.add_argument("--scene-frac", type=float, default=0.0, metavar="F",
                 help="share of the PPO batch's agent streams from scene envs: round(F / (1 - F) * envs * n-policy) scene "
                      "envs are added to the arena's streams (0 = off)")
sp_.add_argument("--scene-holdout", type=int, default=5, metavar="K",
                 help="scenes whose life has crc32(label|round(life_t0_ms)) %% K == 0 (file basename when missing) are held out (never trained on; listed in "
                      "<out>/scene_holdout.txt); 0 = none")
sp_.add_argument("--scene-start-bias", type=float, default=0.0, metavar="B",
                 help="death scenes: start frame weight exp(-B * (lead - LO)), lead = s from the start to the recorded "
                      "death in --scene-death-lead LO..HI (0 = uniform, > 0 favours starts close to the death)")
sp_.add_argument("--scene-death-lead", type=float, nargs=2, default=[2.0, 10.0], metavar=("LO", "HI"),
                 help="death scenes start LO..HI s before the recorded death (censored / mid scenes: any frame with >= 1 s "
                      "of history)")
sp_.add_argument("--scene-reload-min", type=float, default=15.0, metavar="M",
                 help="rescan --scene-dir every M minutes for new scenes (0 = never)")
sp_.add_argument("--scene-actor-bc", default="../runs/bc_opponent_v3.pt",
                 help="behaviour-cloned Actor driving the other snakes of a scene (relative paths: cwd, then this dir)")
sp_.add_argument("--scene-bc-shield", type=float, default=0.45, metavar="SECONDS", help="their collision shield (shield.py)")
sp_.add_argument("--scene-max-snakes", type=int, default=24,
                 help="slots per scene env: our snake + the nearest others of the start frame")
sp_.add_argument("--scene-mid-share", type=float, default=0.5,
                 help="share of scene draws from censored (mid) scenes when both kinds exist (the testers record mid scenes "
                      "several times faster than deaths); < 0 = uniform over the scene files")
sp_.add_argument("--scene-max-files", type=int, default=0, help="keep only the newest N training scene files (0 = all)")
sp_.add_argument("--scene-food-cap", type=int, nargs=2, default=[2048, 2048], metavar=("NAT", "ORB"),
                 help="recorded food slots per scene env (natural, death orbs); items beyond are dropped (counted)")
sp_.add_argument("--scene-others", choices=("bc", "replay", "mix"), default="bc",
                 help="the other snakes of a scene env: bc = the reactive behaviour-cloned policy (default, as before); "
                      "replay = LOG-REPLAYED like scene_bench --others replay (recorded paths from the start frame, later "
                      "snakes enter when recorded, hold their last heading / boost after the last frame; while replayed "
                      "they never die and drop no orbs; one that comes near our body where our recorded body was not, or "
                      "--scene-replay-tail-ms after its last record, turns reactive (the BC policy, mortal); encircle "
                      "reward is 0 in these envs); mix = replay in a share --scene-replay-p of the envs, drawn per env per "
                      "update")
sp_.add_argument("--scene-replay-p", type=float, default=0.5, metavar="P",
                 help="--scene-others mix: share of the scene envs with replayed others")
sp_.add_argument("--scene-replay-workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 2)), metavar="W",
                 help="processes building the replay plans one update ahead (0 = inline, in the training process)")
sp_.add_argument("--scene-replay-react-px", type=float, default=80.0, metavar="PX",
                 help="a replayed snake turns reactive (BC) when its head comes within PX of the hit radius of our body "
                      "where our body is not where the recorded one was (0 = never: replayed snakes pass through our body)")
sp_.add_argument("--scene-replay-tail-ms", type=float, default=1000.0, metavar="MS",
                 help="replayed snakes hold their last heading / boost for MS after their last record, then turn "
                      "reactive (BC); < 0 = hold to the end of the window")
args = p.parse_args()
SCENE = bool(args.scene_dir) and args.scene_frac > 0
if args.scene_dir and not args.scene_frac > 0:
    print(f"WARNING: --scene-dir {args.scene_dir} is ignored: --scene-frac is 0")
if args.scene_frac > 0 and not args.scene_dir:
    p.error("--scene-frac needs --scene-dir DIR (recorded scenes)")
if SCENE and not args.scene_frac < 1:
    p.error("--scene-frac must be < 1 (the arena keeps its own streams)")
if not 0 <= args.scene_replay_p <= 1 or args.scene_replay_workers < 0:
    p.error("--scene-replay-p must be in [0, 1] and --scene-replay-workers >= 0")
if args.critic_warmup < 0:
    p.error("--critic-warmup must be >= 0")
PLANNER = None  # replay plan workers: forked NOW, from this small process (no CUDA, no arena yet), see scene_train
if SCENE and args.scene_others != "bc" and args.scene_replay_workers > 0:
    import scene_train
    PLANNER = scene_train.ReplayPlanner(args.scene_replay_workers, start=True)
if args.obs_v2:
    from sim import OBS_V2
    OD = OBS_V2  # observation width of the learner, its critic and its pool
else:
    OD = OBS_DIM

# ---------- slot layout: [ policy NP | frozen NF | human-like NU | heuristic NH | cutters NC | encirclers NE ] ----------
E, N, NP, NF = args.envs, args.snakes, args.n_policy, args.n_frozen
NC, NE, NU = args.n_cutters, args.n_encirclers, args.n_humanlike
H0 = NP + NF + NU  # first plain heuristic slot (== NP + NF without human-like snakes)
NH = N - H0 - NC - NE  # plain heuristic bots
if min(NP, NF, NU, NC, NE) < 0 or NH < 0:
    p.error(f"slot layout does not fit --snakes {N}: policy {NP} + frozen {NF} + human-like {NU} + cutters {NC} + "
            f"encirclers {NE}; human-like snakes come out of the {N - NP - NF - NC - NE} heuristic-bot slots")
PREV_SIN = OBS_DIM - N_SCALARS + 8  # obs scalars 8, 9 = sin, cos of the previous steering offset
NS = MACRO_ENCIRCLE + 1 if args.macro_encircle else N_STEER  # steering logits of the learning policy (and its pool)
POOL_MACRO_BIAS = -30.0  # widened OLD pool snapshots never pick ENCIRCLE (they keep playing exactly as they were trained)


def resolve_path(path):
    """Relative paths: cwd first, then this script's directory (runs are launched from train/)."""
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(HERE, path))


class Humanlike:
    """Frozen behaviour-cloned Actor (real players' observation -> chosen action) driving non-learning snakes.

    Loaded once, eval mode, no grads, never trained or put in the snapshot pool. Steer and boost are SAMPLED from
    its distributions (not argmax) so the snakes stay as diverse as the players they were cloned from.
    Its snakes see the plain sim observation (its v1 part obs[..., :298], also in an --obs-v2 sim; prev='action'):
    obs scalars 8-9 are the last chosen offset, which is what bot.js recordOpponents stores for real players since
    recorder format opp-v2 (wrap(wang - ang) one tick earlier, snapped to ACT_OFFSETS). prev='heading' rewrites them to the opp-v1 recorder's semantics instead
    (heading change since that snake's previous record, 2 ticks = 100 ms; 0 for a new snake), for a model cloned
    from opp-v1 files. Call act() exactly once per sim step.
    """

    def __init__(self, path, device, prev="action", seed=0, hold=1, temp=1.0, shield=0.0, shield_margin=6.0,
                 mouse=False):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"human-like opponent Actor not found: {path}\n  train it first (behaviour cloning "
                                    f"on runs/opp_rec), pass --humanlike-actor PATH, or run with --n-humanlike 0")
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)  # our own checkpoint, may carry metadata
        except TypeError:  # torch < 1.13: no weights_only
            ck = torch.load(path, map_location="cpu")
        if isinstance(ck, nn.Module):
            ck = ck.state_dict()
        sd = ck.get("actor", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
        try:
            w1, w2, wo = sd["l1.weight"], sd["l2.weight"], sd["out.weight"]
            if w1.shape[1] not in (OBS_DIM, OBS_DIM + 1) or wo.shape[0] != N_STEER + 2:
                raise ValueError(f"{w1.shape[1]} inputs -> {wo.shape[0]} logits, expected {OBS_DIM} (+1 attack flag) -> "
                                 f"{N_STEER + 2}")
            net = Actor(w1.shape[0], w2.shape[0], in_dim=w1.shape[1])
            net.load_state_dict(sd)
        except (KeyError, TypeError, AttributeError, IndexError, ValueError, RuntimeError) as e:
            keys = list(sd)[:8] if isinstance(sd, dict) else type(sd).__name__
            raise ValueError(f"{path} is not a ppo_model.Actor checkpoint (state dict or {{'actor': state dict}}; "
                             f"found {keys}): {e}") from None
        self.net = net.to(device).eval().requires_grad_(False)
        self.path, self.prev, self.hist = path, prev, []
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.hold, self.temp = max(1, int(hold)), float(temp)  # --humanlike-hold / --humanlike-temp (1, 1.0 = as before)
        self.last_ls = None  # steer logits of the last act() (after temp), [E, n, N_STEER]
        self.mouse, self.m_tgt, self.m_age, self.m_cmd = bool(mouse), None, None, None  # --humanlike-mouse (False = as before)
        self.offs, self.tgt = torch.tensor(ACT_OFFSETS, device=device), None
        self.shield = {"horizon": float(shield), "margin": float(shield_margin)} if shield > 0 else None  # --humanlike-shield
        if self.shield:
            from shield import shield_table, shield_select
            self.shield_fns = (shield_table, shield_select)

    @torch.no_grad()
    def act(self, sim, sl, obs):
        """obs [E, N, D >= OBS_DIM] of all snakes (v1 or v2: the cloned Actor reads the first OBS_DIM features);
        returns steer [E, n] long and boost [E, n] bool for the slots in sl. hold > 1: a snake samples when its age is
        a multiple of hold (a new life at once) and fixes the absolute target ang + offset; on the steps in between it
        steers with the offset nearest to that target (a recorded offset wrap(wang - ang) also shrinks while turning)."""
        o = actor_input(self.net, obs[:, sl])
        if self.prev == "heading":
            ang = sim.ang[:, sl].clone()
            d = torch.zeros_like(ang)
            if len(self.hist) == 2:  # heading 2 steps ago, if it was the same life (respawn resets age to 0, then +1)
                d = torch.where(sim.age[:, sl] >= 3, ang - self.hist[0], d)
            o = o.clone()
            o[..., PREV_SIN], o[..., PREV_SIN + 1] = torch.sin(d), torch.cos(d)
            self.hist = (self.hist + [ang])[-2:]
        ls, lb = self.net(o)
        if self.temp != 1.0:
            ls, lb = ls / self.temp, lb / self.temp
        self.last_ls = ls
        steer = torch.multinomial(F.softmax(ls.float(), -1).reshape(-1, N_STEER), 1, generator=self.g).view(ls.shape[:-1])
        boost = torch.multinomial(F.softmax(lb.float(), -1).reshape(-1, 2), 1, generator=self.g).view(lb.shape[:-1]) == 1
        if self.hold > 1:
            ang = sim.ang[:, sl]
            fresh = sim.age[:, sl] % self.hold == 0
            tgt = ang + self.offs[steer]
            if self.tgt is not None and self.tgt.shape == tgt.shape:
                tgt = torch.where(fresh, tgt, self.tgt)
            self.tgt = tgt
            near = wrap(tgt[..., None] - ang[..., None] - self.offs).abs().argmin(-1)
            steer = torch.where(fresh, steer, near)
        elif self.mouse:  # the sample is a (binned) wang - ang: a repeat of the last command, or the bin of the tracked
            # mouse's remaining offset, means the mouse did not move (the snake then steers at the remaining offset, which
            # shrinks while it turns, instead of re-applying the same offset from its new heading); any other bin moves it
            ang, age = sim.ang[:, sl], sim.age[:, sl]
            tgt = ang + self.offs[steer]
            if self.m_tgt is not None and self.m_tgt.shape == tgt.shape:
                rem = wrap(self.m_tgt[..., None] - ang[..., None] - self.offs).abs().argmin(-1)  # bin of the remaining offset
                keep = ((rem == steer) | (self.m_cmd == steer)) & (age >= self.m_age)  # same life
                tgt = torch.where(keep, self.m_tgt, tgt)
            self.m_tgt, self.m_age = tgt, age.clone()
            steer = wrap(tgt[..., None] - ang[..., None] - self.offs).abs().argmin(-1)
            self.m_cmd = steer
        # boost labels are 10 Hz states: hold each sample for 2 sim steps (100 ms) so boosting doesn't flicker
        # (every onset costs a pellet in the sim)
        self.t = getattr(self, "t", 0) + 1
        if getattr(self, "held", None) is not None and self.held.shape == boost.shape and self.t % 2 == 0:
            boost = self.held
        self.held = boost
        if self.shield:  # veto sampled moves that collide within the lookahead (sim state of this step, after obs())
            table, select = self.shield_fns
            t_, H = table(sim, sl, N_STEER, self.shield)
            s_, b_, _ = select(t_, H, ls.reshape(-1, N_STEER).float(), steer.reshape(-1), boost.reshape(-1))
            s_ = s_.view(steer.shape)
            if self.mouse and self.m_tgt is not None:  # a vetoed move: the player moved the mouse to the safe offset
                self.m_tgt = torch.where(s_ != steer, sim.ang[:, sl] + self.offs[s_], self.m_tgt)
                self.m_cmd = s_
            steer, boost = s_, b_.view(boost.shape)
        return steer, boost


def shield_bots(sim, sl, steer, boost, cfg):
    """--bot-shield for scripted bots (slots sl): shield.py's veto with the bot's own choice as the preferred action and
    the other offsets preferred by angular closeness to it. steer [E, n] long, boost [E, n] bool -> same, shielded."""
    from shield import shield_table, shield_select
    t, H = shield_table(sim, sl, N_STEER, cfg)
    pref = -wrap(sim.act_off[None, None, :] - sim.act_off[steer][..., None]).abs()  # E, n, N_STEER
    s_, b_, _ = shield_select(t, H, pref.reshape(-1, N_STEER), steer.reshape(-1), boost.reshape(-1))
    return s_.view(steer.shape), b_.view(boost.shape)


def widen_adam_inputs(o_sd, actor, critic, d_actor, d_critic):
    """Adam state dict of a run whose actor / critic had d_actor / d_critic inputs -> one for actor / critic with OD
    inputs (ppo_model.expand_adam_input on both first layers; params ordered actor then critic, as opt is built)."""
    keys = o_sd["param_groups"][0]["params"]
    an, cn = [n for n, _ in actor.named_parameters()], [n for n, _ in critic.named_parameters()]
    if d_actor != OD:
        o_sd = expand_adam_input(o_sd, keys[an.index("l1.weight")], d_actor, OD)
    if d_critic != OD:
        o_sd = expand_adam_input(o_sd, keys[len(an) + cn.index("net.0.weight")], d_critic, OD)
    return o_sd


DRY_TRAIN = False  # --dry-run with --obs-v2: a few CPU updates of the real training code on a tiny sim
if args.dry_run:
    import math, tempfile
    from types import SimpleNamespace
    print(f"slots per env ({N}): policy [0,{NP}) | frozen [{NP},{NP + NF}) | human-like [{NP + NF},{H0}) | "
          f"heuristic [{H0},{H0 + NH}) | cutters [{H0 + NH},{N - NE}) | encirclers [{N - NE},{N})")
    print(f"churn_slots [{NP},{N}), big_slots [{N - NE},{N}), enc_slots = first {NP}")
    assert NP + NF + NU + NH + NC + NE == N
    De = 2
    if NH:
        hs_, hb_ = heuristic_action(torch.rand(De, NH, OD))
        assert hs_.shape == hb_.shape == (De, NH)
    if NU:
        path, tmp = resolve_path(args.humanlike_actor), None
        if not os.path.isfile(path):
            print(f"WARNING: human-like opponent Actor not found: {path} (a real run fails here)\n"
                  f"  dry run continues with a randomly initialised Actor")
            fd, tmp = tempfile.mkstemp(suffix=".pt"); os.close(fd)
            torch.save({"actor": Actor().state_dict()}, tmp)
        hl = Humanlike(tmp or path, "cpu", args.humanlike_prev, args.seed, hold=args.humanlike_hold, temp=args.humanlike_temp,
                       mouse=args.humanlike_mouse)
        if tmp:
            os.remove(tmp)
        fake = SimpleNamespace(ang=torch.rand(De, N) * 2 * math.pi, age=torch.zeros(De, N, dtype=torch.long),
                               head=torch.rand(De, N, 2) * 2000, S=torch.rand(De, N) * 1000)
        for t in range(5):
            s_, b_ = hl.act(fake, slice(NP + NF, H0), torch.rand(De, N, OD))
            assert s_.shape == b_.shape == (De, NU) and s_.dtype == torch.long and b_.dtype == torch.bool
            assert 0 <= s_.min().item() and s_.max().item() < N_STEER
            fake.ang = torch.remainder(fake.ang + 0.1, 2 * math.pi); fake.age += 1
        assert not any(q.requires_grad for q in hl.net.parameters())
        print(f"human-like: {NU}/env from {path}, prev={args.humanlike_prev}; sampled steer {s_[0].tolist()} "
              f"boost {b_[0].int().tolist()}")
    if args.macro_encircle:
        from sim import encircle_offsets, encircle_offset_ref
        # 1. widening a 16-steer Actor keeps every old logit; ENCIRCLE starts at --macro-bias
        a16 = Actor(); sd16 = a16.state_dict()
        sd17 = expand_actor(sd16, NS, args.macro_bias)
        assert steer_count(sd16) == N_STEER and steer_count(sd17) == NS and a16.out.weight.shape[0] == N_STEER + 2
        a17 = Actor(n_steer=NS); a17.load_state_dict(sd17)
        x = torch.rand(7, OBS_DIM)
        with torch.no_grad():
            (s16, b16), (s17, b17) = a16(x), a17(x)
        assert s17.shape == (7, NS) and b17.shape == (7, 2)
        assert torch.allclose(s17[:, :N_STEER], s16) and torch.allclose(b17, b16)
        assert torch.allclose(s17[:, MACRO_ENCIRCLE], torch.full((7,), args.macro_bias))
        # 2. resuming a 16-steer run: the Adam moments are widened the same way and training steps work
        c_ = Critic()
        o16 = torch.optim.Adam(list(a16.parameters()) + list(c_.parameters()), lr=1e-3, eps=1e-5)
        for a_, o_, act in ((a16, o16, 3), (a17, None, MACRO_ENCIRCLE)):
            if o_ is None:
                osd = o16.state_dict(); keys = osd["param_groups"][0]["params"]
                names = [n for n, _ in a17.named_parameters()]
                osd = expand_adam_state(osd, keys[names.index("out.weight")], keys[names.index("out.bias")], N_STEER, NS)
                o_ = torch.optim.Adam(list(a17.parameters()) + list(c_.parameters()), lr=1e-3, eps=1e-5)
                o_.load_state_dict(osd)
            ds_, db_ = dist(a_, x)
            loss = -(ds_.log_prob(torch.full((7,), act, dtype=torch.long)) + db_.log_prob(torch.ones(7, dtype=torch.long))).mean()
            o_.zero_grad(); (loss + c_(x).pow(2).mean()).backward(); o_.step()
        st_ = o_.state[a17.out.weight]
        assert st_["exp_avg"].shape == st_["exp_avg_sq"].shape == a17.out.weight.shape
        # 3. export: n_steer 17, the 16 fixed offsets, macro {"16": "encircle"}
        fd, tmp = tempfile.mkstemp(suffix=".json"); os.close(fd)
        export_json(a17, tmp, {"update": 0}); js = json.load(open(tmp)); os.remove(tmp)
        assert js["n_steer"] == NS and len(js["act_offsets"]) == N_STEER and js["macro"] == {str(MACRO_ENCIRCLE): "encircle"}
        assert js["layers"][-1]["out"] == NS + 2
        # 4. sim: index 16 steers by encircle_offsets (== the pure-python reference), 0..15 exactly as before
        Es, Ns = 2, 8
        sim_ = SlitherSim(Es, Ns, P=64, F_nat=64, F_dead=64, F_boost=64, R=3000.0, device="cpu", seed=args.seed)
        g_ = torch.Generator().manual_seed(args.seed)
        sim_.S = torch.exp(math.log(10.5) + torch.rand(Es, Ns, generator=g_) * math.log(300.0))
        sim_.S[1, 0] = 10.5; sim_.S[1, 1:] = sim_.S[1, 1:].clamp(min=25.0)  # (1, 0) has no target: offset 0
        sim_.head = (torch.rand(Es, Ns, 2, generator=g_) - 0.5) * 2400
        sim_.ang = torch.rand(Es, Ns, generator=g_) * 2 * math.pi
        sim_.sp = 5.4 + torch.rand(Es, Ns, generator=g_) * 8.6
        off, ti, has = encircle_offsets(sim_, return_target=True)
        assert off.shape == (Es, Ns) and not has[1, 0] and off[1, 0].item() == 0.0
        assert off.abs().max().item() <= math.pi + 1e-6
        sct_, worst = sim_.sct(), 0.0
        for e in range(Es):
            H, A_, S_, V_, C_ = sim_.head[e].tolist(), sim_.ang[e].tolist(), sim_.S[e].tolist(), sim_.sp[e].tolist(), sct_[e].tolist()
            for n in range(Ns):
                ro, rt = encircle_offset_ref(n, H, A_, S_, V_, C_)
                assert rt == (ti[e, n].item() if has[e, n] else -1), (e, n, rt, ti[e, n].item(), has[e, n].item())
                worst = max(worst, abs(math.remainder(ro - off[e, n].item(), 2 * math.pi)))
        assert worst < 1e-3, worst
        steer_ = torch.randint(0, NS, (Es, Ns), generator=g_)
        steer_[0, 0], steer_[0, 1] = MACRO_ENCIRCLE, 3
        want = torch.where(steer_ == MACRO_ENCIRCLE, off, sim_.act_off[steer_.clamp(max=N_STEER - 1)])
        _, dead_, _ = sim_.step(steer_, torch.zeros(Es, Ns, dtype=torch.bool))  # respawn zeroes prev_off of the dead
        assert torch.allclose(sim_.prev_off[~dead_], want[~dead_])
        hs_, _ = heuristic_action(sim_.obs())
        _, dead_, _ = sim_.step(hs_, torch.zeros(Es, Ns, dtype=torch.bool))  # no macro index: plain ACT_OFFSETS lookup
        assert torch.equal(sim_.prev_off[~dead_], sim_.act_off[hs_][~dead_])
        print(f"macro-encircle: {NS} steer logits (16 fixed + ENCIRCLE), widening/Adam/export ok; encircle_offsets == "
              f"reference (max |diff| {worst:.1e} rad, {int(has.sum())}/{Es * Ns} snakes with a target)")
    if args.obs_v2:
        # 1. widening the input: zero columns -> identical logits / values on a v1 observation padded with ANY far block
        a1, c1 = Actor(n_steer=NS), Critic()
        a2, c2 = Actor(n_steer=NS, in_dim=OD), Critic(in_dim=OD)
        sda, sdc = a1.state_dict(), c1.state_dict()
        a2.load_state_dict(expand_input(sda, OD)); c2.load_state_dict(expand_input(sdc, OD))
        assert in_dim_of(sda) == OBS_DIM and in_dim_of(a2) == in_dim_of(c2) == OD and expand_input(sda, OBS_DIM) is sda
        assert not a2.l1.weight[:, OBS_DIM:].any() and not c2.net[0].weight[:, OBS_DIM:].any()
        assert torch.equal(a2.l1.weight[:, :OBS_DIM], a1.l1.weight) and sda["l1.weight"].shape[1] == OBS_DIM
        x1, worst = torch.rand(64, OBS_DIM), 0.0
        for far in (torch.zeros(64, OD - OBS_DIM), torch.rand(64, OD - OBS_DIM), 1e3 * torch.randn(64, OD - OBS_DIM)):
            x2 = torch.cat([x1, far], -1)
            with torch.no_grad():
                (s1, b1), (s2, b2), v1_, v2_ = a1(x1), a2(x2), c1(x1), c2(x2)
                s1b, b1b = a1(actor_input(a1, x2))  # a v1 actor in a v2 sim reads obs[..., :298]
            assert torch.equal(s1b, s1) and torch.equal(b1b, b1) and actor_input(a2, x2) is x2
            worst = max(worst, (s1 - s2).abs().max().item(), (b1 - b2).abs().max().item(), (v1_ - v2_).abs().max().item())
        assert worst < 1e-5, worst
        try:
            actor_input(a2, x1)
            raise AssertionError("a v2 actor must refuse a v1 observation")
        except ValueError:
            pass
        # 2. resuming a v1 run: Adam moments of both first layers get new columns (exp_avg 0, exp_avg_sq row mean)
        o1 = torch.optim.Adam(list(a1.parameters()) + list(c1.parameters()), lr=1e-3, eps=1e-5)
        o2 = torch.optim.Adam(list(a2.parameters()) + list(c2.parameters()), lr=1e-3, eps=1e-5)
        for a_, c_, o_, x_ in ((a1, c1, o1, x1), (a2, c2, o2, x2)):
            if o_ is o2:
                o2.load_state_dict(widen_adam_inputs(o1.state_dict(), a2, c2, OBS_DIM, OBS_DIM))
                for w_ in (a2.l1.weight, c2.net[0].weight):
                    st_ = o2.state[w_]
                    assert st_["exp_avg"].shape == st_["exp_avg_sq"].shape == w_.shape == (w_.shape[0], OD)
                    assert not st_["exp_avg"][:, OBS_DIM:].any()
                    assert torch.allclose(st_["exp_avg_sq"][:, OBS_DIM:], st_["exp_avg_sq"][:, :OBS_DIM].mean(1, keepdim=True).expand(-1, OD - OBS_DIM))
            ds_, db_ = dist(a_, x_)
            loss = -(ds_.log_prob(torch.full((64,), 3, dtype=torch.long)) + db_.log_prob(torch.ones(64, dtype=torch.long))).mean()
            o_.zero_grad(); (loss + c_(x_).pow(2).mean()).backward(); o_.step()
        assert all(torch.isfinite(q).all() for q in list(a2.parameters()) + list(c2.parameters()))
        # 3. export: obs_dim = the actor's input width (298 for every v1 actor, as before)
        fd, tmp = tempfile.mkstemp(suffix=".json"); os.close(fd)
        for a_, d_ in ((a1, OBS_DIM), (a2, OD)):
            export_json(a_, tmp, {"update": 0}); js = json.load(open(tmp))
            assert js["obs_dim"] == js["layers"][0]["in"] == d_, (js["obs_dim"], d_)
        os.remove(tmp)
        print(f"obs-v2: {OBS_DIM} -> {OD} inputs; widened actor/critic == v1 on padded observations (max |diff| "
              f"{worst:.1e}), v1 actor reads obs[..., :{OBS_DIM}], Adam widening and export (obs_dim {OD}) ok")
    DRY_TRAIN = bool(args.obs_v2 or args.critic_warmup or SCENE)
    if not DRY_TRAIN:
        print("dry run ok")
        raise SystemExit(0)
    # a few CPU updates of the training code below, on a tiny sim, in a temp dir; checks at the end of this file
    DRY_DIR = tempfile.mkdtemp(prefix="ppo_dry_")
    E = args.envs = 2
    args.T, args.epochs, args.minibatches, args.updates, args.snap_every, args.hours = 16, 2, 2, 3, 1, 1e9
    args.arena, args.F_dead, args.F_boost, args.out, args.init_from = [2500.0], 512, 512, DRY_DIR, ""
    args.resume = bool(args.obs_v2)  # resumes a v1 (298-input, 16-steer) checkpoint written below: every widening path
    if NU and not os.path.isfile(resolve_path(args.humanlike_actor)):
        args.humanlike_actor = os.path.join(DRY_DIR, "bc_random.pt")
        torch.save({"actor": Actor().state_dict()}, args.humanlike_actor)
    if SCENE and not os.path.isfile(resolve_path(args.scene_actor_bc)):
        args.scene_actor_bc = os.path.join(DRY_DIR, "scene_bc_random.pt")
        torch.save({"actor": Actor().state_dict()}, args.scene_actor_bc)
    print(f"dry run: {args.updates} CPU updates, {E} envs x {N} snakes, T={args.T}, tiny {args.sim} sim, obs dim {OD}"
          + f", in {DRY_DIR}")

dev = "cuda" if torch.cuda.is_available() and not DRY_TRAIN else "cpu"
humanlike = None
if NU:  # loaded once, before seeding, so the learner's init does not depend on --n-humanlike
    args.humanlike_actor = resolve_path(args.humanlike_actor)  # absolute in the checkpoint args
    # snapshot the cloned opponent into the run dir so retraining runs/bc_opponent.pt never changes a running/resumed run
    _snap = os.path.join(os.path.abspath(args.out), "humanlike_actor.pt")
    if os.path.isfile(args.humanlike_actor) and not (args.resume and os.path.isfile(_snap)):
        os.makedirs(os.path.abspath(args.out), exist_ok=True); shutil.copy(args.humanlike_actor, _snap)
    if os.path.isfile(_snap):
        args.humanlike_actor = _snap
    try:
        humanlike = Humanlike(args.humanlike_actor, dev, args.humanlike_prev, seed=args.seed + 2, hold=args.humanlike_hold,
                              temp=args.humanlike_temp, shield=args.humanlike_shield, shield_margin=args.humanlike_shield_margin,
                              mouse=args.humanlike_mouse)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"--n-humanlike {NU}: {e}")
    print(f"human-like opponents: {NU}/env in slots [{NP + NF},{H0}) from {args.humanlike_actor} (prev={args.humanlike_prev}, "
          f"hold={args.humanlike_hold}, temp={args.humanlike_temp}, shield={args.humanlike_shield}, mouse={args.humanlike_mouse}"
          + ")")
torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
os.makedirs(args.out, exist_ok=True)


class RunningStd:
    def __init__(self):
        self.n, self.mean, self.m2 = 1e-4, 0.0, 1.0

    def update(self, x):
        x = x.double()
        bn, bm, bv = x.numel(), x.mean().item(), x.var().item()
        d = bm - self.mean
        tot = self.n + bn
        self.mean += d * bn / tot
        self.m2 = (self.m2 * self.n + bv * bn + d * d * self.n * bn / tot) / tot
        self.n = tot

    @property
    def std(self):
        return max(self.m2, 1e-8) ** 0.5


R_arg = args.arena[0] if len(args.arena) == 1 else tuple(args.arena)
sim_kw = {"obs_v2": True} if args.obs_v2 else {}  # empty without --obs-v2: the sims are built exactly as before
if args.sim == "arena":
    from arena import ArenaSim
    sim = ArenaSim(E, N, K=args.K, P=128 if DRY_TRAIN else 400, food_density=args.food_density, F_dead=args.F_dead, R=R_arg, device=dev, seed=args.seed, spawn_big=args.spawn_big, F_boost=args.F_boost, **sim_kw)
else:
    if DRY_TRAIN:
        sim_kw.update(P=128, F_nat=512, F_dead=512, F_boost=512)
    sim = SlitherSim(E, N, R=R_arg, device=dev, seed=args.seed, spawn_big=args.spawn_big, **sim_kw)
sim.spawn_big_max, sim.death_drop, sim.food_scale = args.spawn_big_max, args.death_drop, args.food_scale
sim.churn_drop, sim.big_respawn_p, sim.eat_mult = args.churn_drop, args.big_respawn_p, args.eat_mult
sim.death_coef = args.death_coef
sim.boost_pellets = not args.no_boost_pellets
sim.crowd_coef, sim.food_center_pow = args.crowd_coef, args.food_center_pow
sim.boost_crowd_coef = args.boost_crowd_coef
sim.churn_slots[NP:] = True  # every non-learning snake (frozen, human-like, bots) churns like a real player
sim.enc_coef, sim.enc_slots = args.encircle_coef, NP
sim.churn_tau = args.churn
if NE:
    sim.big_slots[N - NE :] = True
    sim.big_range = tuple(args.encircler_size)
sim.enc_target = args.encircler_target
sim.spawn_frac = args.spawn_frac
sim.big_drop = args.encircler_drop
sim.enc_boost_p = None if args.encircler_boost_p == 1.0 else args.encircler_boost_p
sim.food_vis = None if args.food_vis_sectors < 0 else args.food_vis_sectors
sim.reset()
actor, critic = Actor(n_steer=NS, in_dim=OD).to(dev), Critic(in_dim=OD).to(dev)
opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr, eps=1e-5)
frozen = Actor(n_steer=NS, in_dim=OD).to(dev).eval()
pool = []  # cpu state dicts of past actors
ret_rms = RunningStd()
update0 = 0
ck = os.path.join(args.out, "latest.pt")


def fit_input(sd, what, quiet=False):
    """Actor / Critic state dict with OD inputs: a 298-input one is widened for --obs-v2 (expand_input, zero columns)."""
    d = in_dim_of(sd)
    if d == OD:
        return sd
    if d > OD:
        raise SystemExit(f"{what}: network has {d} inputs (observation v2) but this run has {OD}; pass --obs-v2")
    if not quiet:
        print(f"{what}: widening a {d}-input network to {OD} inputs (zero weights on the new ones)")
    return expand_input(sd, OD)


def fit_actor(sd, what, bias, quiet=False):
    """Actor state dict with NS steering logits and OD inputs: a 16-steer one is widened for --macro-encircle
    (expand_actor), a 298-input one for --obs-v2 (expand_input)."""
    n = steer_count(sd)
    if n == NS and in_dim_of(sd) == OD:
        return sd
    if n > NS:
        raise SystemExit(f"{what}: actor has {n} steering logits (ENCIRCLE macro) but this run has {NS}; "
                         f"pass --macro-encircle")
    if n < NS:
        print(f"{what}: widening a {n}-steer actor to {NS} steering logits (new logit bias {bias})")
        sd = expand_actor(sd, NS, bias)
    return fit_input(sd, what, quiet)


def fit_pool(sds, what):
    """Snapshot pool with NS steering logits and OD inputs; widened old snapshots never pick ENCIRCLE
    (POOL_MACRO_BIAS) and ignore the far block (zero input columns)."""
    n_old = sum(steer_count(sd) < NS for sd in sds)
    if n_old:
        print(f"{what}: widening {n_old}/{len(sds)} pool snapshots to {NS} steering logits")
    n_narrow = sum(in_dim_of(sd) < OD for sd in sds)
    if n_narrow:
        print(f"{what}: widening {n_narrow}/{len(sds)} pool snapshots to {OD} inputs")
    return [sd if steer_count(sd) == NS and in_dim_of(sd) == OD else fit_actor(sd, what + " pool", POOL_MACRO_BIAS, True)
            for sd in sds]


if DRY_TRAIN and (args.obs_v2):  # the run to resume (--reset-rms: to --init-from): observation v1
    # (298 inputs), 16 steering logits, one Adam step taken
    _a1, _c1 = Actor(), Critic()
    _o1 = torch.optim.Adam(list(_a1.parameters()) + list(_c1.parameters()), lr=args.lr, eps=1e-5)
    _x = torch.rand(32, OBS_DIM)
    _ds, _db = dist(_a1, _x)
    _o1.zero_grad()
    (-(_ds.log_prob(torch.full((32,), 3)) + _db.log_prob(torch.ones(32, dtype=torch.long))).mean()
     + _c1(_x).pow(2).mean()).backward()
    _o1.step()
    _pool1 = [copy.deepcopy(Actor().state_dict()), copy.deepcopy(_a1.state_dict())]
    _rms1 = RunningStd().__dict__  # --reset-rms drops it
    torch.save({"actor": _a1.state_dict(), "critic": _c1.state_dict(), "opt": _o1.state_dict(), "pool": _pool1,
                "ret_rms": _rms1, "update": -1, "args": {}},
               ck)  # update -1: resumes at 0 (log header)


if args.resume and os.path.exists(ck):
    s = torch.load(ck, map_location=dev)
    n_ck = steer_count(s["actor"])
    d_ck, dc_ck = in_dim_of(s["actor"]), in_dim_of(s["critic"])
    actor.load_state_dict(fit_actor(s["actor"], ck, args.macro_bias)); critic.load_state_dict(fit_input(s["critic"], ck + " critic"))
    o_sd = s["opt"]
    if n_ck != NS:  # widened actor: insert matching rows into the Adam moments of the out layer
        _keys, _names = o_sd["param_groups"][0]["params"], [n for n, _ in actor.named_parameters()]
        o_sd = expand_adam_state(o_sd, _keys[_names.index("out.weight")], _keys[_names.index("out.bias")], n_ck, NS)
    if d_ck != OD or dc_ck != OD:  # widened inputs: matching columns in the Adam moments of both first layers
        o_sd = widen_adam_inputs(o_sd, actor, critic, d_ck, dc_ck)
    opt.load_state_dict(o_sd)
    pool = fit_pool(s["pool"], ck); ret_rms.__dict__.update(s["ret_rms"]); update0 = s["update"] + 1
    print(f"resumed at update {update0}")
if args.init_from and not (args.resume and os.path.exists(ck)):
    s = torch.load(args.init_from, map_location=dev)
    actor.load_state_dict(fit_actor(s["actor"], args.init_from, args.macro_bias))
    critic.load_state_dict(fit_input(s["critic"], args.init_from + " critic"))
    pool = fit_pool(s.get("pool", []), args.init_from)
    ret_rms.__dict__.update(s["ret_rms"])
    print("initialized from", args.init_from)
if not pool:
    pool.append(copy.deepcopy(actor.state_dict()))
frozen.load_state_dict(pool[-1])
ref_actor = None
if DRY_TRAIN and args.obs_v2:  # the resumed, widened networks play exactly like the v1 run on real v2 observations
    _x = sim.obs()
    assert _x.shape == (E, N, OD), _x.shape
    _x = _x.reshape(-1, OD)
    _fz = [Actor() for _ in _pool1]
    for _f, _sd in zip(_fz, _pool1):
        _f.load_state_dict(_sd)
    with torch.no_grad():
        (_s1, _b1), (_s2, _b2) = _a1(actor_input(_a1, _x)), actor(_x)
        _d = max((_s2[:, :N_STEER] - _s1).abs().max().item(), (_b2 - _b1).abs().max().item(),
                 (critic(_x) - _c1(actor_input(_c1, _x))).abs().max().item())
        for _f, _sd in zip(_fz, pool):  # the widened pool too (frozen opponents)
            _p = Actor(n_steer=NS, in_dim=OD); _p.load_state_dict(_sd)
            (_fs, _fb), (_ps, _pb) = _f(actor_input(_f, _x)), _p(_x)
            _d = max(_d, (_ps[:, :N_STEER] - _fs).abs().max().item(), (_pb - _fb).abs().max().item())
    assert _d < 1e-5, _d
    if NS > N_STEER:
        assert torch.allclose(_s2[:, MACRO_ENCIRCLE], torch.full_like(_s2[:, 0], args.macro_bias))
    if args.resume:  # (--reset-rms dry runs --init-from instead: no Adam state is loaded)
        for _w in (actor.l1.weight, critic.net[0].weight):
            _st = opt.state[_w]
            assert _st["exp_avg"].shape == _st["exp_avg_sq"].shape == (_w.shape[0], OD) and not _st["exp_avg"][:, OBS_DIM:].any()
    print(f"dry run: {'resumed' if args.resume else 'initialized from'} a v1 checkpoint widened to {OD} inputs / {NS} "
          f"steering logits: actor, critic and pool unchanged on sim observations (max |diff| {_d:.1e}; "
          f"{100 * (_x[:, OBS_DIM:] != 0).float().mean().item():.0f}% of far-block entries nonzero)"
          + (", Adam moments widened" if args.resume else ""))

A = E * NP
T = args.T
scn = None
SCENE_COLS = []
if SCENE:  # real-scene episodes (scene_train.py): own RNG streams, built after the learner (its init is unchanged)
    import scene_train
    args.scene_actor_bc = resolve_path(args.scene_actor_bc)
    args.scene_dir = [resolve_path(d) for d in scene_train.split_dirs(args.scene_dir)]
    scn = scene_train.SceneTrainer(args, dev, OD, A, sim.P, Humanlike, args.out, seed=args.seed, planner=PLANNER)
    SCENE_COLS = scn.cols  # SCENE_COLS (+ RP_COLS with --scene-others replay / mix)
buf_obs = torch.zeros(T, A, OD, device=dev)
buf_s = torch.zeros(T, A, dtype=torch.long, device=dev)
buf_b = torch.zeros(T, A, dtype=torch.long, device=dev)
buf_lp = torch.zeros(T, A, device=dev)
buf_v = torch.zeros(T, A, device=dev)
buf_r = torch.zeros(T, A, device=dev)
buf_d = torch.zeros(T, A, device=dev)
gen = torch.Generator(device=dev).manual_seed(args.seed + 1)

LOG_HEAD = ("update,steps,sps,pol_S,pol_deathS,pol_age,frz_deathS,bot_deathS,pol_maxS,all_maxS,pol_kills,ent,vloss,kl,boost_frac"
            + "".join("," + c for c in SCENE_COLS))
logf = open(os.path.join(args.out, "log.csv"), "a")
if update0 == 0:
    logf.write(LOG_HEAD + "\n")
obs = sim.obs()
t_start = time.time()
steps = update0 * T * E * N
grp = {"pol": slice(0, NP), "frz": slice(NP, NP + NF), "bot": slice(H0, N)}  # bot = scripted bots
if NU:
    grp["hum"] = slice(NP + NF, H0)

sim.utility = args.utility
sim.upset_coef = args.upset_coef
if DRY_TRAIN and args.critic_warmup:  # the networks as loaded, for the warm-up checks at the end
    _actor0, _critic0 = ({k: v.detach().clone() for k, v in m.state_dict().items()} for m in (actor, critic))
for update in range(update0, args.updates):
    t0 = time.time()
    if scn is not None:
        scn.maybe_reload()
    sim.boost_reward_scale = min(1.0, args.boost_scale0 + (1 - args.boost_scale0) * update / max(1, args.boost_anneal))
    boosts = torch.zeros((), device=dev)
    encs = torch.zeros((), device=dev)  # fraction of learning-policy steps that chose ENCIRCLE (--macro-encircle)
    kf = args.kill_coef if args.kill_coef_final is None else args.kill_coef_final
    sim.kill_coef = args.kill_coef + (kf - args.kill_coef) * min(1.0, update / max(1, args.boost_anneal))
    stats = {k: [] for k in grp}
    ages, kills = [], 0.0
    with torch.no_grad():
        for t in range(T):
            po = obs[:, :NP].reshape(A, OD)
            ds, db = dist(actor, po)
            a_s, a_b = ds.sample(), db.sample()
            lp_b = None
            buf_obs[t], buf_s[t], buf_b[t] = po, a_s, a_b
            if args.macro_encircle:
                encs += (a_s == MACRO_ENCIRCLE).float().mean()
            buf_lp[t] = ds.log_prob(a_s) + (db.log_prob(a_b) if lp_b is None else lp_b)
            buf_v[t] = critic(po)
            fs, fb = dist(frozen, obs[:, NP : NP + NF]) if NF else (None, None)  # --n-frozen 0: no frozen slots
            hs, hb = heuristic_action(obs[:, H0 : N - NC - NE], gen)
            if NC:
                cs, cb = cutter_action(sim, slice(N - NC - NE, N - NE), obs, gen)
                if args.bot_shield > 0:
                    cs, cb = shield_bots(sim, slice(N - NC - NE, N - NE), cs, cb, {"horizon": args.bot_shield})
                hs, hb = torch.cat([hs, cs], 1), torch.cat([hb, cb], 1)
            if NE:
                es, eb = encircler_action(sim, slice(N - NE, N), obs, gen)
                if args.bot_shield > 0:
                    es, eb = shield_bots(sim, slice(N - NE, N), es, eb, {"horizon": args.bot_shield})
                hs, hb = torch.cat([hs, es], 1), torch.cat([hb, eb], 1)
            if NU:  # own generator: the other snakes' random streams are the same as without human-like snakes
                us, ub = humanlike.act(sim, slice(NP + NF, H0), obs)
                hs, hb = torch.cat([us, hs], 1), torch.cat([ub, hb], 1)
            steer = torch.cat([a_s.view(E, NP), fs.sample() if NF else hs[:, :0], hs], 1)
            boost = torch.cat([a_b.view(E, NP).bool(), fb.sample().bool() if NF else hb[:, :0], hb], 1)
            rew, done, info = sim.step(steer, boost)
            buf_r[t] = rew[:, :NP].reshape(A)
            boosts += sim.boosting[:, :NP].float().mean()
            buf_d[t] = done[:, :NP].reshape(A).float()
            dead = info["dead"]
            if dead.any():
                # death_S/age are listed in nonzero order of dead; recover slots
                e_i, n_i = dead.nonzero(as_tuple=True)
                for k, sl in grp.items():
                    m = (n_i >= sl.start) & (n_i < sl.stop)
                    if m.any():
                        stats[k].append(info["death_S"][m])
                mp = n_i < NP
                if mp.any():
                    ages.append(info["death_age"][mp].float())
            kills += sim.kills[:, :NP].sum().item() if t % 8 == 0 else 0
            obs = sim.obs()
        last_v = critic(obs[:, :NP].reshape(A, OD))
    sb = scn.rollout(actor, critic, sim) if scn is not None else None  # scene episodes (reward coefficients synced)

    # GAE on normalized rewards
    ret_rms.update(buf_r)
    r = buf_r / ret_rms.std
    adv = torch.zeros_like(r)
    gae = torch.zeros(A, device=dev)
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else buf_v[t + 1]
        nonterm = 1 - buf_d[t]
        delta = r[t] + args.gamma * nv * nonterm - buf_v[t]
        gae = delta + args.gamma * args.lam * nonterm * gae
        adv[t] = gae
    ret = adv + buf_v

    b_obs, b_s, b_b = buf_obs.view(-1, OD), buf_s.view(-1), buf_b.view(-1)
    b_lp, b_adv, b_ret, b_v = buf_lp.view(-1), adv.view(-1), ret.view(-1), buf_v.view(-1)
    if sb is not None:  # scene streams: GAE per stream on the same normalised scale, only the steps our snake lived
        s_adv = scene_train.gae(sb["r"] / ret_rms.std, sb["v"], sb["d"], sb["last_v"], args.gamma, args.lam)
        sv = sb["valid"].view(-1)
        b_obs = torch.cat([b_obs, sb["obs"].view(-1, OD)[sv]])
        b_s, b_b = torch.cat([b_s, sb["s"].view(-1)[sv]]), torch.cat([b_b, sb["b"].view(-1)[sv]])
        b_lp, b_v = torch.cat([b_lp, sb["lp"].view(-1)[sv]]), torch.cat([b_v, sb["v"].view(-1)[sv]])
        b_adv, b_ret = torch.cat([b_adv, s_adv.view(-1)[sv]]), torch.cat([b_ret, (s_adv + sb["v"]).view(-1)[sv]])
    warm = update < args.critic_warmup  # --critic-warmup: this update trains only the critic
    B = b_obs.shape[0]
    mb = B // args.minibatches
    ents, vls, kls = [], [], []
    for ep in range(args.epochs):
        perm = torch.randperm(B, device=dev)
        for i in range(args.minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            ds, db = dist(actor, b_obs[idx])
            lp = ds.log_prob(b_s[idx]) + db.log_prob(b_b[idx])
            ratio = (lp - b_lp[idx]).exp()
            a = b_adv[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)
            pl = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
            v = critic(b_obs[idx])
            vc = b_v[idx] + (v - b_v[idx]).clamp(-args.clip * 5, args.clip * 5)
            vl = 0.5 * torch.max((v - b_ret[idx]) ** 2, (vc - b_ret[idx]) ** 2).mean()
            ent = ds.entropy().mean() + 0.5 * (db.entropy().mean())
            loss = 0.5 * vl if warm else pl + 0.5 * vl - args.ent * ent  # warm-up: the actor gets no gradient
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
            opt.step()
            with torch.no_grad():
                kls.append(((ratio - 1) - (lp - b_lp[idx])).mean().item())
            ents.append(ent.item()); vls.append(vl.item())

    steps += T * E * N
    sps = T * E * N / (time.time() - t0)
    cat = lambda l: torch.cat(l) if l else torch.zeros(1, device=dev)
    pol_S = sim.S[:, :NP].mean().item()
    row = [update, steps, int(sps), pol_S, cat(stats["pol"]).mean().item(), cat(ages).mean().item() * 0.05,
           cat(stats["frz"]).mean().item(), cat(stats["bot"]).mean().item(), sim.S[:, :NP].max().item(),
           sim.S.max().item(), kills * 8, np.mean(ents), np.mean(vls), np.mean(kls), boosts.item() / T]
    if SCENE:  # appended last (SCENE_COLS); nan while there is no training scene
        sst = sb["stats"] if sb is not None else {}
        row += [float(sst.get(c, float("nan"))) for c in SCENE_COLS]
    logf.write(",".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in row) + "\n"); logf.flush()
    if update % 5 == 0:
        print(f"u{update} {steps/1e6:.1f}M sps={int(sps)} polS={pol_S:.0f} deathS pol={row[4]:.0f} frz={row[6]:.0f} "
              f"bot={row[7]:.0f} life={row[5]:.1f}s maxS={row[8]:.0f}/{row[9]:.0f} kills={row[10]:.0f} boost={row[14]*100:.1f}% cov={getattr(sim, 'last_cov', torch.zeros(1)).mean().item():.3f} ent={row[11]:.2f} kl={row[13]:.4f}"
              + (f" hum_deathS={cat(stats['hum']).mean().item():.0f}" if NU else "")
              + (f" encircle={encs.item() / T * 100:.1f}%" if args.macro_encircle else "")
             
              + (" critic-warmup" if warm else "")
             
              + ((f" scenes={sst['scene_envs']} files={sst['scene_files']} died_death={sst['scene_death_p_death']:.2f} "
                  f"died_mid={sst['scene_death_p_mid']:.2f} ret={sst['scene_ret']:.3f} len={sst['scene_len_s']:.1f}s "
                  f"{sst['scene_sec']:.1f}s" + (f" early_drop={sst['scene_early_drop']}" if sst['scene_early_drop'] else "")
                  + (f" food_overflow={sst['food_overflow']}" if sst['food_overflow'] else "")
                  + ((f" rp={sst['scene_rp_envs']} rp_died_death={sst['scene_rp_death_p_death']:.2f} "
                      f"rp_died_mid={sst['scene_rp_death_p_mid']:.2f} rp_react={sst['scene_rp_react']:.2f} "
                      f"rp_wait={sst['scene_rp_wait']:.1f}s"
                      + (f" rp_dropped={sst['scene_rp_dropped']}" if sst['scene_rp_dropped'] else ""))
                     if "scene_rp_envs" in sst else ""))
                 if SCENE and sst else (" scenes=none" if SCENE else "")), flush=True)

    if update % args.snap_every == 0 and update > 0:
        pool.append(copy.deepcopy({k: v.cpu() for k, v in actor.state_dict().items()}))
        pool = pool[-20:]
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(), "pool": pool,
                    "ret_rms": ret_rms.__dict__, "update": update, "args": vars(args),
                    **({"ref_actor": ref_actor.state_dict()} if ref_actor is not None else {})}, ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        torch.save(actor.state_dict(), os.path.join(args.out, f"actor_{update:06d}.pt"))
        export_json(actor, os.path.join(args.out, "policy.json"), {"update": update, "steps": steps})
        shutil.copy(os.path.join(args.out, "policy.json"), os.path.join(args.out, f"policy_{update:06d}.json"))
    if update % 10 == 0:
        # new frozen opponent: mostly recent, sometimes old
        frozen.load_state_dict(pool[-1] if random.random() < 0.5 else random.choice(pool))
    if (time.time() - t_start) / 3600 > args.hours:
        break

if DRY_TRAIN:  # checks after the few CPU updates (--dry-run with --obs-v2)
    logf.close()
    lines = open(os.path.join(args.out, "log.csv")).read().splitlines()
    head = lines[0].split(",")
    assert len(lines) == 1 + args.updates and head[len(head) - len(SCENE_COLS):] == SCENE_COLS, (head, len(lines))
    for l in lines[1:]:
        v = dict(zip(head, l.split(",")))
        assert len(l.split(",")) == len(head), l
    js = json.load(open(os.path.join(args.out, "policy.json")))
    assert js["obs_dim"] == js["layers"][0]["in"] == OD and js["n_steer"] == NS, (js["obs_dim"], js["n_steer"])
    s_ = torch.load(ck, map_location="cpu")
    assert in_dim_of(s_["actor"]) == in_dim_of(s_["critic"]) == OD and all(in_dim_of(sd) == OD for sd in s_["pool"])
    assert obs.shape == (E, N, OD) and buf_obs.shape == (T, A, OD)
    if SCENE:  # every update ran scene episodes (synthetic / real scenes) and logged them
        for l in lines[1:]:
            v = dict(zip(head, l.split(",")))
            assert int(float(v["scene_envs"])) == scn.n and math.isfinite(float(v["scene_ret"])), l
        print(f"dry run: scene episodes in every update ({scn.n} envs; {scn.lib.summary()})")
    print(f"dry run: {args.updates} updates ok; log.csv {len(head)} columns"
          + f", last row {lines[-1]}; latest.pt / pool / policy.json have {OD} inputs")
    if args.critic_warmup:  # actor_<u>.pt = the actor after update u: as loaded while u < N, trained from update N on
        _eq = lambda a, b: all(torch.equal(a[k].cpu(), v) for k, v in b.items())
        for u in range(1, args.updates):
            a_u = torch.load(os.path.join(args.out, f"actor_{u:06d}.pt"), map_location="cpu")
            assert _eq(a_u, _actor0) == (u < args.critic_warmup), (u, args.critic_warmup)
        assert _eq(actor.state_dict(), _actor0) == (args.updates <= args.critic_warmup)
        assert not _eq(critic.state_dict(), _critic0)
        print(f"dry run: --critic-warmup {args.critic_warmup}: actor unchanged through update "
              f"{min(args.critic_warmup, args.updates) - 1}" + (", trained after" if args.critic_warmup < args.updates else "")
              + "; critic trained")
    shutil.rmtree(args.out, ignore_errors=True)
    print("dry run ok")
