"""Command-line options of the trainer. The defaults are the paper's settings."""
import argparse
import os


def parse_args():
    p = argparse.ArgumentParser(description="PPO self-play in the simulated slither.io arena",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    run = p.add_argument_group("run")
    run.add_argument("--out", default="../runs/base", help="folder for checkpoints, policy.json and log.csv")
    run.add_argument("--resume", action="store_true", help="continue from latest.pt in --out if it exists")
    run.add_argument("--init-from", default="", help="start from this checkpoint (ignored when resuming)")
    run.add_argument("--updates", type=int, default=100000)
    run.add_argument("--hours", type=float, default=1e9, help="stop after this long")
    run.add_argument("--snap-every", type=int, default=25, help="updates between checkpoints")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    run.add_argument("--dry-run", action="store_true", help="three tiny updates on the CPU, as a self-check")

    who = p.add_argument_group("snakes in each arena (the rest are simple heuristic bots)")
    who.add_argument("--envs", type=int, default=20, help="arenas simulated in parallel; lower this if memory runs out")
    who.add_argument("--snakes", type=int, default=480)
    who.add_argument("--n-policy", type=int, default=160, help="snakes played by the policy being trained")
    who.add_argument("--n-frozen", type=int, default=160, help="snakes played by its past versions")
    who.add_argument("--n-humanlike", type=int, default=80, help="snakes played by the clone of human players")
    who.add_argument("--n-cutters", type=int, default=25, help="scripted snakes that cut others off")
    who.add_argument("--n-encirclers", type=int, default=40, help="scripted big snakes that encircle others")
    who.add_argument("--encircler-size", type=float, nargs=2, default=[3000, 30000])
    who.add_argument("--clones", default="../runs/bc_opponent.pt",
                     help="clone of human players (bc_opponents.py); without it those snakes are heuristic bots")

    world = p.add_argument_group("arena")
    world.add_argument("--arena", type=float, default=14300, help="radius")
    world.add_argument("--K", type=int, default=48, help="nearest snakes each snake sees")
    world.add_argument("--food-density", type=float, default=79e-6)
    world.add_argument("--food-center-pow", type=float, default=0.62, help="above 0.5, food is denser in the middle")
    world.add_argument("--F-dead", type=int, default=32768, help="slots for food from dead snakes")
    world.add_argument("--F-boost", type=int, default=65536, help="slots for food dropped by boosting")
    world.add_argument("--spawn-big", type=float, default=0.02, help="chance that a snake starts big")
    world.add_argument("--spawn-big-max", type=float, default=40000)
    world.add_argument("--big-respawn-p", type=float, default=0.15, help="chance that a dead encircler returns big")
    world.add_argument("--death-drop", type=float, default=1.0, help="share of a dead snake's length left as food")
    world.add_argument("--churn", type=float, default=120, help="mean seconds before an opponent quits, like a player")
    world.add_argument("--churn-drop", type=float, default=0.5, help="share of its food a quitting snake leaves")

    rew = p.add_argument_group("reward")
    rew.add_argument("--utility", default="sqrt", choices=["log", "sqrt"], help="reward is the change in this of length")
    rew.add_argument("--death-coef", type=float, default=2.0)
    rew.add_argument("--kill-coef", type=float, default=0.5)
    rew.add_argument("--upset-coef", type=float, default=0.5, help="bonus for killing a bigger snake")
    rew.add_argument("--encircle-coef", type=float, default=0.2, help="shaping for circling smaller snakes")
    rew.add_argument("--crowd-coef", type=float, default=0.003, help="small bonus for being near other heads")
    rew.add_argument("--boost-crowd-coef", type=float, default=0.03, help="cost of boosting next to other bodies")

    ppo = p.add_argument_group("PPO")
    ppo.add_argument("--T", type=int, default=128, help="steps per update")
    ppo.add_argument("--epochs", type=int, default=3)
    ppo.add_argument("--minibatches", type=int, default=8)
    ppo.add_argument("--lr", type=float, default=1e-4)
    ppo.add_argument("--gamma", type=float, default=0.997)
    ppo.add_argument("--lam", type=float, default=0.95)
    ppo.add_argument("--clip", type=float, default=0.2)
    ppo.add_argument("--ent", type=float, default=0.005)
    ppo.add_argument("--critic-warmup", type=int, default=0, help="train only the critic for this many updates")

    sc = p.add_argument_group("episodes that start from recorded live games (off without --scene-dir)")
    sc.add_argument("--scene-dir", action="append", default=[], help="folder of recordings; repeatable")
    sc.add_argument("--scene-frac", type=float, default=0.25, help="share of the training streams")
    sc.add_argument("--scene-holdout", type=int, default=5, help="keep one life in this many out of training; 0 = none")
    sc.add_argument("--scene-death-lead", type=float, nargs=2, default=[2.0, 6.0], metavar=("LO", "HI"),
                    help="start this many seconds before a recorded death")
    sc.add_argument("--scene-reload-min", type=float, default=15.0, help="minutes between scans for new recordings")
    sc.add_argument("--scene-others", choices=("bc", "replay", "mix"), default="mix",
                    help="the other snakes: human clones, a replay of what they really did, or both")
    sc.add_argument("--scene-clones", default="", help="another clone to drive those snakes (default: --clones)")
    sc.add_argument("--scene-replay-p", type=float, default=0.5, help="share of replayed episodes with 'mix'")
    sc.add_argument("--scene-replay-workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 2)))

    args = p.parse_args()
    if args.dry_run:
        shrink(args)
    scripted = args.n_policy + args.n_frozen + args.n_humanlike + args.n_cutters + args.n_encirclers
    if scripted > args.snakes:
        p.error(f"{scripted} snakes were assigned but --snakes is {args.snakes}")
    if args.scene_dir and not 0 < args.scene_frac < 1:
        p.error("--scene-frac must be between 0 and 1")
    return args


def shrink(args):
    """Settings for --dry-run: everything the real run does, small enough for a laptop CPU."""
    args.device, args.envs, args.snakes, args.arena = "cpu", 2, 48, 2500.0
    args.n_policy = args.n_frozen = 16
    args.n_humanlike, args.n_cutters, args.n_encirclers = 6, 3, 4
    args.F_dead = args.F_boost = 512
    args.T, args.epochs, args.minibatches, args.updates, args.snap_every = 16, 2, 2, 3, 1
    args.scene_replay_workers = 0
