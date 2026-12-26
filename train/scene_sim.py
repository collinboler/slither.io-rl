"""The simulator as used for scene episodes: SlitherSim, started from recorded states, with some snakes under outside control.

Slot 0 is our snake. The others come and go as recorded, so every slot has a mode (OFF, PATH, HOLD, CLONE, POLICY)."""
import math

import torch

from scenes import MAX_NATURAL_FOOD, MAX_ORBS
from sim import (BOOST_SP, CROWD_N, FAR_BIG, FAR_K, GAP_R, K, MIN_BOOST_S, MSCPS, OWN_SKIP, R_FAR, R_FOOD_NEAR, R_NEAR, R_OWN,
                 R_VIS, RING_R, VALUE_C, VIS_SECTORS, SlitherSim, max_free_run, sector_from_rel, sector_of, vis_cell, wrap)

OFF = 0  # no snake in this slot; its row is parked far from us and touches nothing
PATH = 1  # follows its recorded path
HOLD = 2  # its recording has ended: keeps its last heading and boost
CLONE = 3  # driven by the network cloned from human players
POLICY = 4  # our snake, driven by the policy in training

NEW_ORBS, BOOST_PELLETS = 2048, 1024  # food slots for what snakes drop during the episode, besides the recorded food
PARKED_SCORE = 1e6  # so large that the encircle action never picks a parked snake as its target
PAIR_CHUNK = 1 << 22  # most (snake pair, body point) elements handled at once, which bounds the memory


def pad_trails(points, count, P):
    """Trails stored one after the other in points, count[r] rows each -> [R, P, 2], repeating each trail's last point."""
    first = torch.cumsum(count, 0) - count
    return points[first[:, None] + torch.minimum(torch.arange(P, device=points.device), count[:, None] - 1)]


def body_chunks(e, valid):
    """Compare snakes with bodies: for observers in envs e [R], yields (r, j, w) so that body j of env e[r] has at most w
    points. Pairs without points are skipped, and pairs are sorted by length to waste little on padding."""
    n_points = valid.sum(-1)
    r, j = (n_points[e] > 0).nonzero(as_tuple=True)
    length, order = n_points[e[r], j].sort(descending=True)
    r, j = r[order], j[order]
    i = 0
    while i < len(r):
        w = int(length[i])
        end = i + max(1, PAIR_CHUNK // w)
        yield r[i:end], j[i:end], w
        i = end


class SceneSim(SlitherSim):
    """Replayed snakes (PATH, HOLD) cannot die: a kill would reward us for hitting a player who would have dodged. `replayed`
    marks the slots of snakes that start as replays; one that switches to CLONE can die like any other."""

    def __init__(self, E, N, P, device, seed):
        self.mode = torch.zeros(E, N, dtype=torch.int8, device=device)
        self.replayed = torch.zeros(E, N, dtype=torch.bool, device=device)
        self.forced_offsets = None
        super().__init__(E, N, P=P, F_nat=MAX_NATURAL_FOOD, F_dead=MAX_ORBS + NEW_ORBS, F_boost=BOOST_PELLETS, R=1e5,
                         device=device, seed=seed, obs_v2=True)
        self.enc_slots = 1  # only our snake gets the encircle reward
        self.clear()

    @property
    def active(self):
        return self.mode != OFF

    @property
    def immortal(self):
        return self.replayed & (self.mode != CLONE)

    def clear(self):
        for x in (self.mode, self.replayed, self.head, self.ang, self.sp, self.S, self.trail, self.q_tgt, self.q_boost, self.prev_off,
                  self.boosting, self.prev_boosting, self.boost_tmr, self.food_pos, self.food_val, self.dead_ptr, self.boost_ptr):
            x.zero_()

    def place(self, e, j, state, trail):
        """Put snakes with the given state [R, 7] (scenes.STATE) and trail [R, P, 2] (head end first) into slots (e, j)."""
        x, y, ang, wang, sp, S, boost = state.unbind(1)
        boost = boost > 0.5
        self.head[e, j] = torch.stack([x, y], 1)
        self.ang[e, j] = torch.remainder(ang, 2 * math.pi)
        self.sp[e, j], self.S[e, j] = sp, S
        self.q_tgt[e, j], self.q_boost[e, j] = wang[:, None], boost[:, None]
        self.prev_off[e, j] = wrap(wang - ang)
        self.boosting[e, j] = self.prev_boosting[e, j] = boost & (S > MIN_BOOST_S)
        self.boost_tmr[e, j] = 0.0
        self.set_trail(e, j, trail)

    def set_trail(self, e, j, trail):
        self.trail[e, j] = trail.flip(1)  # the simulator's ring buffer has the newest point at tptr
        self.tptr[e, j] = self.P - 1

    def park(self, spot):
        """Move the unused rows to spot [E, 2]."""
        off = ~self.active
        self.head[off] = spot[:, None].expand(-1, self.N, -1)[off]
        self.S[off] = PARKED_SCORE
        self.q_boost[off] = False
        self.boosting[off] = False

    def bodies(self):
        """(body points, valid mask, segment counts, size factors) of all snakes."""
        length = self.sct()
        return *self.points(), length, self.sc_of(length)

    # ---------- changes to the physics step ----------
    def step(self, steer, boost, forced_offsets=None):
        """forced_offsets [E, N]: steering offsets in radians that replace the steer actions where they are not NaN."""
        self.forced_offsets = forced_offsets
        reward, dead, info = super().step(steer, boost)
        return reward, dead & ~self.immortal, info

    def steer_offsets(self, steer):
        off = super().steer_offsets(steer)
        return off if self.forced_offsets is None else torch.where(torch.isnan(self.forced_offsets), off, self.forced_offsets)

    def points(self):
        pts, valid = super().points()
        return pts, valid & self.active[..., None]

    def nat_val(self, n):  # natural food does not grow back: new food comes from the recording
        return torch.zeros(n, device=self.dev)

    def respawn(self, mask, safe=True):
        super().respawn(mask & ~self.immortal, safe)

    def drop_pellets(self, dead, pts, valid):
        # the pellets a replayed snake dropped are already in the recorded food
        self.drop_q = torch.where(self.active & ~self.immortal, self.drop_q, torch.zeros_like(self.drop_q))
        super().drop_pellets(dead, pts, valid)

    def drop_orbs(self, dead, pts, valid, quit_=None):
        dead = dead & self.active & ~self.immortal
        if not bool(dead.any()):
            return
        natural, orbs = self.F_nat, self.F_dead
        self.F_nat, self.F_dead = natural + MAX_ORBS, orbs - MAX_ORBS  # keep the slots of the recorded orbs untouched
        super().drop_orbs(dead, pts, valid, quit_)
        self.F_nat, self.F_dead = natural, orbs

    def collide(self, pts, valid, sc):
        """hit[e, n, j]: snake n ran into body j. Only our snake and the clones can."""
        hit = torch.zeros(self.E, self.N, self.N, dtype=torch.bool, device=self.dev)
        e, n = ((self.mode == CLONE) | (self.mode == POLICY)).nonzero(as_tuple=True)
        for r, j, w in body_chunks(e, valid):
            er, nr = e[r], n[r]
            d = (self.head[er, nr][:, None] - pts[er, j, :w]).norm(dim=-1)
            radius = 14.5 * sc[er, j] + 8 * sc[er, nr]
            hit[er, nr, j] = ((d < radius[:, None]) & valid[er, j, :w]).any(-1) & (j != nr)
        return hit

    def eat(self, eat_r):
        """SlitherSim.eat, but each head only looks at the food in reach along x (found by sorting), which is much faster."""
        E, F = self.E, self.F
        eat_r = torch.where(self.active, eat_r, torch.full_like(eat_r, -1.0))
        x = torch.where(self.food_val > 0, self.food_pos[..., 0], torch.full_like(self.food_val, math.inf))
        xs, order = x.sort(dim=1)
        reach = float(eat_r.max().clamp(min=0)) + 1.0
        hx = self.head[..., 0].contiguous()
        lo, hi = torch.searchsorted(xs, hx - reach), torch.searchsorted(xs, hx + reach)
        count = torch.where(eat_r > 0, hi - lo, torch.zeros_like(lo))
        ar = torch.arange(max(1, int(count.max())), device=self.dev)
        near = ar < count[..., None]  # [E, N, C]: candidate items per head
        idx = order.gather(1, torch.where(near, lo[..., None] + ar, 0).clamp(max=F - 1).view(E, -1)).view(near.shape)
        e = torch.arange(E, device=self.dev)[:, None, None]
        val = self.food_val[e, idx]
        d = (self.head[:, :, None] - self.food_pos[e, idx]).norm(dim=-1)
        can = near & (d < eat_r[..., None]) & (val > 0)
        d = torch.where(can, d, torch.full_like(d, 1e9))
        closest = torch.full((E, F), 1e9, device=self.dev).scatter_reduce_(1, idx.view(E, -1), d.view(E, -1), "amin")
        wins = can & (d <= closest.gather(1, idx.view(E, -1)).view(near.shape))  # an item goes to the nearest head
        gain = val * (VALUE_C * torch.where(idx >= self.F_nat, 1.0, self.food_scale)) * wins
        is_orb = (idx >= self.F_nat) & (idx < self.F_nat + self.F_dead)
        return gain.sum(-1), (gain * is_orb).sum(-1), closest < 1e9

    def encircle_potential(self, pts, valid):
        """ArenaSim.encircle_potential for our snake: how far we surround a smaller snake's head, times that snake's worth. 0 in
        envs with replayed snakes, which cannot be killed."""
        E, N = self.E, self.N
        d = (self.head[:, 0, None, None] - pts[:, 1:, ::8]).norm(dim=-1)
        near = torch.where(valid[:, 1:, ::8], d, torch.full_like(d, 1e9)).amin(-1) < 1500
        rel = pts[:, :1] - self.head[:, 1:, None]  # [E, N - 1, P + 1, 2]: our body as seen from the other heads
        ring = 250 + 60 * self.sc_of(self.sct())[:, 1:, None]
        inside = valid[:, :1] & (rel.norm(dim=-1) < ring)
        direction = torch.floor((torch.atan2(rel[..., 1], rel[..., 0]) + math.pi) / (2 * math.pi) * 16).long().clamp_(0, 15)
        covered = torch.zeros(E, N - 1, 16, device=self.dev).scatter_reduce_(2, direction, inside.float(), "amax").mean(-1)
        S = self.S[:, 1:]
        worth = (self.U(S) - self.U(torch.full_like(S, 10.5))).clamp(min=0)
        smaller = S < 0.8 * self.S[:, :1]
        return (covered * worth * smaller * near).amax(-1, keepdim=True) * ~self.replayed.any(1, keepdim=True)


# ---------------------------------------------------------------------------------------------------- observations
# The same features as SlitherSim.obs, which computes them for every slot; most slots of a scene are empty.
def _max_by_sector(R, sector, value):
    return torch.zeros(R, K, device=value.device).scatter_reduce_(1, sector.view(R, -1), value.view(R, -1), "amax")


def _wall_features(sim, e, n, n_rays, reach):
    """Closeness of the arena wall along n_rays evenly spaced directions."""
    hx, hy = sim.head[e, n, 0, None], sim.head[e, n, 1, None]
    a = sim.ang[e, n][:, None] + torch.arange(n_rays, device=sim.dev) * (2 * math.pi / n_rays)
    along = hx * a.cos() + hy * a.sin()
    t = -along + torch.sqrt((along * along - (hx * hx + hy * hy - sim.Rv[e][:, None] ** 2)).clamp(min=0))
    return (1 - t / reach).clamp(0, 1)


def _body_features(sim, e, n, pts, valid, sc):
    """Closeness of other bodies (short and long range) and of our own body, per sector."""
    R = len(e)
    near, far, own = (torch.zeros(R * K, device=sim.dev) for _ in range(3))
    for r, j, w in body_chunks(e, valid):
        er, nr = e[r], n[r]
        dx = pts[er, j, :w, 0] - sim.head[er, nr, 0, None]
        dy = pts[er, j, :w, 1] - sim.head[er, nr, 1, None]
        d = (torch.sqrt(dx * dx + dy * dy) - 14.5 * sc[er, j][:, None]).clamp(min=0)
        idx = (r[:, None] * K + sector_of(dx, dy, sim.ang[er, nr][:, None])).view(-1)
        mine = (j == nr)[:, None]
        others = valid[er, j, :w] & ~mine
        ours = valid[er, j, :w] & mine & (sim.karange[:w] >= OWN_SKIP)[None]
        for out, mask, reach in ((near, others, R_NEAR), (far, others, R_FAR), (own, ours, R_OWN)):
            out.scatter_reduce_(0, idx, torch.where(mask, (1 - d / reach).clamp(0, 1), 0.0).view(-1), "amax")
    return near.view(R, K), far.view(R, K), own.view(R, K)


def _head_features(sim, e, n):
    """Other heads per sector: closeness, closeness of those coming at us, closeness weighted by their size."""
    present = sim.active[e] & (torch.arange(sim.N, device=sim.dev)[None] != n[:, None])
    dx, dy = sim.head[e, :, 0] - sim.head[e, n, 0, None], sim.head[e, :, 1] - sim.head[e, n, 1, None]
    sector = sector_of(dx, dy, sim.ang[e, n][:, None])
    close = torch.where(present, (1 - torch.sqrt(dx * dx + dy * dy) / R_FAR).clamp(0, 1), 0.0)
    coming = torch.cos(sim.ang[e] - torch.atan2(-dy, -dx)).clamp(min=0) * (sim.sp[e] / BOOST_SP)
    bigger = torch.sigmoid(torch.log(sim.S[e] / sim.S[e, n][:, None]))
    return [_max_by_sector(len(e), sector, v) for v in (close, close * coming, close * bigger)]


def _food_features(sim, e, n):
    """Amount of food per sector, short and long range."""
    live = sim.food_val > 0
    count = live.sum(1)
    order = torch.sort((~live).to(torch.uint8), dim=1, stable=True).indices[:, : max(1, int(count.max()))]  # live items first
    pos = sim.food_pos.gather(1, order[..., None].expand(-1, -1, 2))[e]
    val = sim.food_val.gather(1, order)[e]
    dx, dy = pos[..., 0] - sim.head[e, n, 0, None], pos[..., 1] - sim.head[e, n, 1, None]
    d = torch.sqrt(dx * dx + dy * dy)
    sector = sector_of(dx, dy, sim.ang[e, n][:, None])
    near = torch.where(d < R_FOOD_NEAR, val, 0.0)
    far = torch.where((d >= R_FOOD_NEAR) & (d < R_FAR), val * (1 - d / R_FAR), 0.0)
    return [torch.log1p(torch.zeros(len(e), K, device=sim.dev).scatter_add_(1, sector, v) / scale)
            for v, scale in ((near, 5), (far, 20))]


def observe(sim, e, n, bodies):
    """The basic observation [R, OBS_V1] of snakes (e, n); bodies = sim.bodies()."""
    pts, valid, length, sc = bodies
    near, far, own = _body_features(sim, e, n, pts, valid, sc)
    size, S = sc[e, n], sim.S[e, n]
    scalars = torch.stack([
        torch.log(S) / 10, size / 6, length[e, n].float() / MSCPS, sim.sp[e, n] / BOOST_SP, sim.q_boost[e, n, -1].float(),
        (S > MIN_BOOST_S).float(), 0.13 + 0.87 * ((7 - size) / 6) ** 2,
        (1 - (sim.Rv[e] - sim.head[e, n].norm(dim=-1)) / R_FAR).clamp(0, 1),
        torch.sin(sim.prev_off[e, n]), torch.cos(sim.prev_off[e, n])], -1)
    return torch.cat([near, far, *_head_features(sim, e, n), *_food_features(sim, e, n), _wall_features(sim, e, n, K, R_FAR),
                      own, scalars], -1)


def observe_far(sim, bodies):
    """The long-range observation block of our snake [E, OBS_V2 - OBS_V1]: everything in the map sectors the client knows."""
    pts, valid, _, sc = bodies
    E, dev = sim.E, sim.dev
    ours = torch.zeros(E, dtype=torch.long, device=dev)
    hx, hy, ang = sim.head[:, 0, 0], sim.head[:, 0, 1], sim.ang[:, 0]

    def in_window(x, y):
        shape = (E,) + (1,) * (x.dim() - 1)
        return (((vis_cell(x) - vis_cell(hx).view(shape)).abs() <= VIS_SECTORS)
                & ((vis_cell(y) - vis_cell(hy).view(shape)).abs() <= VIS_SECTORS))

    dx, dy = pts[..., 0] - hx[:, None, None], pts[..., 1] - hy[:, None, None]
    d = torch.sqrt(dx * dx + dy * dy)
    rel = torch.atan2(dy, dx) - ang[:, None, None]
    known = (in_window(pts[..., 0], pts[..., 1]) & valid).any(-1)
    known[:, 0] = False
    gap = torch.where(known[..., None] & valid, (d - 14.5 * sc[:, :, None]).clamp(min=0), FAR_BIG).view(E, -1)
    sector = sector_from_rel(rel, FAR_K)
    flat = sector.view(E, -1)
    closest = torch.full((E, FAR_K), FAR_BIG, device=dev).scatter_reduce_(1, flat, gap, "amin")
    mass = torch.zeros(E, FAR_K, device=dev).scatter_add_(1, flat, (gap < R_VIS).float())
    ring = torch.full((E, K), FAR_BIG, device=dev).scatter_reduce_(1, sector_from_rel(rel, K).view(E, -1), gap, "amin")
    head = torch.where(known, (1 - d[..., 0] / R_VIS).clamp(0, 1), 0.0)
    bigger = head * torch.sigmoid(torch.log(sim.S / sim.S[:, :1]))
    heads, big_heads = (torch.zeros(E, FAR_K, device=dev).scatter_reduce_(1, sector[..., 0], v, "amax") for v in (head, bigger))

    fx, fy = sim.food_pos[..., 0] - hx[:, None], sim.food_pos[..., 1] - hy[:, None]
    fd = torch.sqrt(fx * fx + fy * fy)
    seen = in_window(sim.food_pos[..., 0], sim.food_pos[..., 1]) & (sim.food_val > 0) & (fd >= R_FAR) & (fd < R_VIS)
    food = torch.zeros(E, FAR_K, device=dev).scatter_add_(1, sector_of(fx, fy, ang[:, None], FAR_K),
                                                          torch.where(seen, sim.food_val * (1 - fd / R_VIS), 0.0))
    crowd = known.float()
    summary = [(ring < r).float().mean(-1) for r in RING_R] + [max_free_run(ring < r) / K for r in GAP_R]
    summary += [(crowd.sum(-1) / CROWD_N).clamp(max=1), (torch.log1p((crowd * sim.S).sum(-1) / sim.S[:, 0]) / 5).clamp(max=1)]
    return torch.cat([(1 - closest / R_VIS).clamp(0, 1), heads, big_heads, (torch.log1p(mass) / 6).clamp(max=1),
                      torch.log1p(food / 20), _wall_features(sim, torch.arange(E, device=dev), ours, FAR_K, R_VIS),
                      torch.stack(summary, -1)], -1)
