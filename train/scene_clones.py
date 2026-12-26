"""The snakes that a network cloned from human players drives in the scene envs, with a collision shield (shield.py).

Shielding every clone at every step would dominate the cost of an episode. Most are far from everything, so this works out
which of them could hit something at all, and how many body points matter for those. The result is the same."""
import torch

from scene_sim import body_chunks
from shield import MAX_POINTS, shield_params, shield_select, shield_table
from sim import BOOST_SP, DT, K, N_STEER, OBS_V1, R_FAR, SPEED_MUL

SHIELD = {"horizon": 0.45, "margin": 6.0}  # seconds of lookahead, px of extra distance


class Clones:
    def __init__(self, humanlike):
        self.humanlike = humanlike
        self.horizon, self.margin = shield_params(SHIELD)

    def reset(self):
        self.humanlike.held_boost = None  # a new episode does not continue the last one's boost

    def act(self, sim, e, n, obs, park, bodies):
        """Steering and boost [E, N - 1] of slots 1.., for the clones (e, n) with observations obs. park: see SceneSim.park."""
        full = torch.zeros(sim.E, sim.N, OBS_V1, device=sim.dev)
        full[e, n] = obs
        steer, boost = self.humanlike.act(sim, slice(1, sim.N), full)
        at_risk = self.could_hit(sim, e, n, obs, park)
        if bool(at_risk.any()):
            e, n = e[at_risk], n[at_risk]
            logits, _ = self.humanlike.net(obs[at_risk])
            hit_step, horizon = shield_table(sim, (e, n), N_STEER, SHIELD, max_points=self.count_points(sim, e, n, bodies))
            safe = shield_select(hit_step, horizon, logits.float(), steer[e, n - 1], boost[e, n - 1])
            steer, boost = steer.clone(), boost.clone()
            steer[e, n - 1], boost[e, n - 1] = safe[0], safe[1]
        return steer, boost

    def reach(self, sim, e, n):
        """Farthest the heads can travel within the lookahead."""
        return self.horizon * torch.clamp(sim.sp[e, n], min=BOOST_SP) * SPEED_MUL * DT + 1.0

    def could_hit(self, sim, e, n, obs, park):
        """False where no move can hit anything. Distances come from the observation, which has 1 - distance / R_FAR of the
        nearest body and head per sector; 1 px is allowed for rounding."""
        reach = self.reach(sim, e, n)
        radius = 8 * sim.sc_of(sim.sct()[e, n]) + self.margin
        body = R_FAR * (1 - obs[:, K:2 * K].amax(-1)) - 1.0 < reach + radius
        # heads move too, and shield_table also counts the heads of parked snakes; 14.5 * 6 is the largest body radius
        head_reach = reach + self.horizon * float(sim.sp.max()) * SPEED_MUL * DT + 14.5 * 6.0 + radius + 1.0
        head = R_FAR * (1 - obs[:, 2 * K:3 * K].amax(-1)) - 1.0 < head_reach
        parked = (sim.head[e, n] - park[e]).norm(dim=-1) < head_reach
        wall = sim.head[e, n].norm(dim=-1) + reach + 1.0 >= sim.Rv[e]
        return body | head | parked | wall

    def count_points(self, sim, e, n, bodies):
        """The largest number of body points any of the snakes could hit (at most MAX_POINTS), for shield_table."""
        pts, valid, _, sc = bodies
        limit = 8 * sc[e, n] + self.margin + self.reach(sim, e, n) + 1.0
        count = torch.zeros(len(e), dtype=torch.long, device=sim.dev)
        for r, j, w in body_chunks(e, valid):
            er, nr = e[r], n[r]
            dx = pts[er, j, :w, 0] - sim.head[er, nr, 0, None]
            dy = pts[er, j, :w, 1] - sim.head[er, nr, 1, None]
            near = valid[er, j, :w] & (torch.sqrt(dx * dx + dy * dy) < (limit[r] + 14.5 * sc[er, j])[:, None])
            count.scatter_add_(0, r, near.sum(-1) * (j != nr))
        return min(MAX_POINTS, max(1, int(count.max())))
