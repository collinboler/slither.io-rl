"""Policy against other snakes, half and half, in a smaller copy of the training arena (same crowding and food).
usage: python evaluate.py ../extension/policy.json [--opp bot|cutter|encircler|OTHER_POLICY] [--minutes 5]"""
import argparse, math, torch
from arena import ArenaSim
from ppo_model import load_actor, actor_input, sim_obs_kw
from sim import heuristic_action, cutter_action, encircler_action


def small_arena(E, N, dev, actors, seed=0):
    """The paper's training arena (480 snakes, radius 14,300) shrunk to N snakes."""
    sim = ArenaSim(E, N, R=14300 * math.sqrt(N / 480), food_density=79e-6, F_dead=3072, F_boost=3072, device=dev, seed=seed,
                   spawn_big=0.02, **sim_obs_kw(actors))
    sim.death_drop, sim.big_respawn_p, sim.food_center_pow = 1.0, 0.0, 0.62
    return sim


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("--opp", default="bot", help="'bot', 'cutter', 'encircler' or another policy")
    p.add_argument("--minutes", type=float, default=5, help="simulated minutes")
    p.add_argument("--envs", type=int, default=2)
    p.add_argument("--snakes", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    scripted = {"bot": lambda s, sl, o, g: heuristic_action(o[:, sl], g), "cutter": cutter_action, "encircler": encircler_action}
    pol = load_actor(a.policy).to(dev)
    opp = None if a.opp in scripted else load_actor(a.opp).to(dev)
    E, N, H = a.envs, a.snakes, a.snakes // 2
    sim, g = small_arena(E, N, dev, [pol, opp], a.seed), torch.Generator(device=dev).manual_seed(a.seed)
    sides = {"policy": slice(0, H), "opponent": slice(H, N)}
    deaths, kills, at_death = dict.fromkeys(sides, 0), dict.fromkeys(sides, 0), {k: [] for k in sides}

    @torch.no_grad()
    def act(net, o):
        ls, lb = net(actor_input(net, o))
        return ls.argmax(-1), lb.argmax(-1).bool()

    steps = int(a.minutes * 60 / 0.05)
    for t in range(1, steps + 1):
        o = sim.obs()
        s0, b0 = act(pol, o[:, :H])
        s1, b1 = act(opp, o[:, H:]) if opp is not None else scripted[a.opp](sim, slice(H, N), o, g)
        _, dead, info = sim.step(torch.cat([s0, s1], 1), torch.cat([b0, b1], 1))
        who = dead.nonzero(as_tuple=True)[1]
        for k, sl in sides.items():
            m = (who >= sl.start) & (who < sl.stop)
            deaths[k] += int(m.sum()); kills[k] += int(sim.kills[:, sl].sum()); at_death[k] += info["death_S"][m].tolist()
        if t % max(1, steps // 5) == 0:
            print(f"{t * 0.05 / 60:4.1f} min   mean length: " + "   ".join(f"{k} {sim.S[:, sl].mean().item():6.0f}" for k, sl in sides.items()), flush=True)
    mins = a.minutes * E * H
    for k in sides:
        d = at_death[k]
        print(f"{k:9s} deaths per snake-minute {deaths[k] / mins:.2f}   kills {kills[k] / mins:.2f}   mean length at death {sum(d) / max(len(d), 1):.0f}")
