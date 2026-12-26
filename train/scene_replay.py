"""Moves the replayed snakes of a batch of scene envs along their recorded paths (the plans of replay.py).

The recorded players reacted to where our snake was back then, not to where the policy in training goes. So a snake is only
replayed until that matters: once its head gets close to our body at a place where our recorded body was not, or some time
after its recording has ended, it is handed over to the human clone (mode CLONE) for the rest of the episode."""
import math

import torch

from scene_sim import CLONE, HOLD, OFF, PATH
from scenes import STEP_MS
from sim import BOOST_SP, DT, MIN_BOOST_S, SP_ACC, SPEED_MUL, wrap

REACT_PX = 80.0  # "close": this far from touching our body
SAME_PLACE_PX = 40.0  # our body and our recorded body count as in the same place up to this distance
HOLD_STEPS = int(round(1000.0 / STEP_MS))  # steps a snake keeps its heading after its recording has ended
RECORD_KEYS = ("step", "env", "slot", "appears", "state", "count", "points")


class ReplayedSnakes:
    def __init__(self, plans, our_trails, N, T, dev):
        """plans: one per env, None where clones drive the other snakes. our_trails [E, P, 2]: our bodies at the start."""
        E, W = len(plans), T + 2
        self.N, self.P, self.dev = N, our_trails.shape[1], dev
        pos, ang, sp, S = torch.zeros(E, N, W, 2), torch.zeros(E, N, W), torch.zeros(E, N, W), torch.zeros(E, N, W)
        mode = torch.zeros(E, N, W, dtype=torch.int8)
        hold_ang, hold_boost = torch.zeros(E, N), torch.zeros(E, N, dtype=torch.bool)
        records = []
        for e, p in enumerate(plans):
            if p is None:
                continue
            j = p["slot"]
            pos[e, j], ang[e, j], sp[e, j], S[e, j], mode[e, j] = p["pos"], p["ang"], p["sp"], p["S"], p["mode"]
            hold_ang[e, j], hold_boost[e, j] = p["hold_ang"], p["hold_boost"]
            records.append((p["rec_step"], torch.full_like(p["rec_step"], e), j[p["rec_row"]], p["rec_appears"],
                            p["rec_state"], p["rec_count"], p["rec_points"]))
        holding = (mode == HOLD).cumsum(-1) > HOLD_STEPS
        holding[:, 0] = False
        mode[holding] = CLONE
        self.pos, self.ang, self.sp, self.S, self.mode = (x.to(dev) for x in (pos, ang, sp, S, mode))
        self.hold_ang, self.hold_boost = hold_ang.to(dev), hold_boost.to(dev)
        self.envs = torch.tensor([p is not None for p in plans], device=dev)
        self.slots = self.envs[:, None] & (torch.arange(N, device=dev) > 0)[None]
        self.n_reacted = torch.zeros(E, dtype=torch.long, device=dev)  # snakes per env that reacted to our changed path
        self._sort_records(records, W)
        self._trace_our_recording(our_trails)

    def _sort_records(self, records, W):
        self.records = None
        if records:
            r = dict(zip(RECORD_KEYS, (torch.cat(x) for x in zip(*records))))
            step, order = torch.sort(r["step"], stable=True)
            self.first_record = torch.searchsorted(step, torch.arange(W + 1)).tolist()  # per step, in the sorted order
            self.record_points = r.pop("points").to(self.dev)
            r["first_point"] = torch.cumsum(r["count"], 0) - r["count"]
            self.records = {k: v[order].to(self.dev) for k, v in r.items()}

    def _trace_our_recording(self, our_trails):
        """Our recorded body at step t is the last `trace_len` px, up to index trace_head[t], of one line: the body at the start
        followed by the recorded head path. trace_ok marks the points that were really recorded."""
        E, W = len(our_trails), self.pos.shape[2]
        held = self.mode[:, 0] == HOLD
        just_held = held & torch.cat([torch.ones_like(held[:, :1]), ~held[:, :-1]], 1)
        ok = (self.mode[:, 0] == PATH) | just_held
        ok[:, 0] = True
        self.trace = torch.cat([our_trails.flip(1), self.pos[:, 0]], 1)
        steps = (self.trace[:, 1:] - self.trace[:, :-1]).norm(dim=-1)
        self.trace_dist = torch.cat([torch.zeros(E, 1, device=self.dev), torch.cumsum(steps, 1)], 1)
        self.trace_ok = torch.cat([torch.ones(E, self.P, dtype=torch.bool, device=self.dev), ok], 1)
        t = torch.arange(W, device=self.dev)
        self.trace_head = self.P + torch.cummax(torch.where(ok, t, 0), 1).values
        self.trace_len = self.trace_dist[:, self.P]

    def modes(self, sim, t):
        """(modes [E, N] of step t, snakes to remove). A snake that is outside the arena when it would become a clone is removed."""
        was_clone = sim.mode == CLONE
        mode = torch.where(was_clone, CLONE, self.mode[:, :, t])
        outside = sim.head.norm(dim=-1) >= sim.Rv[:, None]
        return mode, (mode == CLONE) & ~was_clone & self.slots & outside

    def apply_records(self, sim, t, mode_before):
        """Correct bodies to the records of step t, and bring in the snakes that appear with them."""
        if self.records is None:
            return
        now = slice(self.first_record[t], self.first_record[t + 1])
        r = {k: v[now] for k, v in self.records.items()}
        before, mode = mode_before[r["env"], r["slot"]], sim.mode[r["env"], r["slot"]]
        enters = r["appears"] & (before == OFF)
        ok = (mode != OFF) & (enters | (before == PATH))
        if not bool(ok.any()):
            return
        r = {k: v[ok] for k, v in r.items()}
        enters = enters[ok]
        rows = r["first_point"][:, None] + torch.minimum(torch.arange(self.P, device=self.dev), r["count"][:, None] - 1)
        trail = self.record_points[rows]
        sim.set_trail(r["env"], r["slot"], trail)
        sim.place(r["env"][enters], r["slot"][enters], r["state"][enters], trail[enters])

    def react(self, sim, t, bodies):
        """Hand replayed snakes over to the clone when they get close to our body where our recorded body was not. Where the two
        bodies agree, the real player coped with it, so the recording stays valid."""
        pts, valid, _, sc = bodies
        e, j = (sim.active & sim.immortal & valid[:, 0].any(-1, keepdim=True)).nonzero(as_tuple=True)
        d = (sim.head[e, j, None] - pts[e, 0]).norm(dim=-1)
        d_now = torch.where(valid[e, 0], d, math.inf).amin(-1)
        close = d_now - (14.5 * sc[e, 0] + 8 * sc[e, j]) < REACT_PX
        e, j, d_now = e[close], j[close], d_now[close]
        head = self.trace_head[e, t]
        dist = self.trace_dist[e]
        behind_head = dist.gather(1, head[:, None]) - dist
        on_body = (self.trace_ok[e] & (torch.arange(dist.shape[1], device=self.dev) <= head[:, None])
                   & (behind_head <= (self.trace_len[e] + SAME_PLACE_PX)[:, None]))
        d = (sim.head[e, j, None] - self.trace[e]).norm(dim=-1)
        d_recorded = torch.where(on_body, d, math.inf).amin(-1)
        new = d_recorded - d_now > SAME_PLACE_PX
        sim.mode[e[new], j[new]] = CLONE
        self.n_reacted.index_add_(0, e[new], torch.ones_like(e[new]))

    def controls(self, sim, t, sc, steer, boost):
        """(steer, boost, forced_offsets) for step t: the given actions, except for the replayed snakes. PATH snakes are moved so
        that the physics step itself takes them to the next point of their path."""
        steer, boost = torch.where(sim.immortal, 0, steer), boost & ~sim.immortal
        forced = torch.full_like(sim.ang, math.nan)
        hold, path = sim.mode == HOLD, sim.mode == PATH
        forced = torch.where(hold, wrap(self.hold_ang - sim.ang), forced)
        boost = torch.where(hold, self.hold_boost, boost)

        target = self.pos[:, :, t + 1]
        move = target - sim.head
        ang = torch.where(move.norm(dim=-1) > 1e-4, torch.atan2(move[..., 1], move[..., 0]), sim.ang)
        ang = torch.remainder(ang, 2 * math.pi)
        boosting = sim.q_boost[..., -1]
        top_speed = torch.where(boosting & (sim.S > MIN_BOOST_S), torch.full_like(sc, BOOST_SP), 5.39 + 0.4 * sc)
        speed = sim.sp + (top_speed - sim.sp).clamp(-SP_ACC * DT, SP_ACC * DT)  # as SlitherSim.step will compute it
        before = target - torch.stack([torch.cos(ang), torch.sin(ang)], -1) * (speed * SPEED_MUL * DT)[..., None]
        sim.head = torch.where(path[..., None], before, sim.head)
        sim.ang = torch.where(path, ang, sim.ang)
        sim.q_tgt = torch.where(path[..., None], ang[..., None], sim.q_tgt)
        sim.q_boost = torch.where(path[..., None], boosting[..., None], sim.q_boost)
        return steer, torch.where(path, boosting, boost), torch.where(path, 0.0, forced)

    def follow_paths(self, sim, t):
        """After the physics step: give PATH snakes their recorded state at step t."""
        path = sim.mode == PATH
        sim.head = torch.where(path[..., None], self.pos[:, :, t], sim.head)
        sim.ang = torch.where(path, torch.remainder(self.ang[:, :, t], 2 * math.pi), sim.ang)
        sim.sp = torch.where(path, self.sp[:, :, t], sim.sp)
        sim.S = torch.where(path, self.S[:, :, t], sim.S)
