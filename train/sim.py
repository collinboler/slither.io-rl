"""Vectorized slither.io approximation in torch (all envs stepped in parallel on GPU).

Constants are calibrated against the live client (game1107249518.js):
  speed px/s = sp * 31.25, sp = 5.39 + 0.4*sc (normal), 14 (boost)
  turn rad/s = 0.033 * 125 * scang,  scang = .13 + .87*((7-sc)/6)^2
  sc = min(6, 1 + (sct-2)/106),  body radius ~ 14.5*sc,  body point spacing ~24px
  score = 15*(fpsls[sct] + fam/fmlts[sct] - 1) - 5,  mscps = 430
The observation function here is mirrored 1:1 in extension/bot.js -- keep them in sync.
Observation v1 = OBS_DIM (298) floats; with obs_v2=True obs() appends the FAR block (FAR_DIM = 103 -> OBS_V2 = 401),
built only from what the real client knows (a 7x7 window of 480 px map sectors), see FAR_* below.
Boost latch (off by default): SlitherSim.boost_latch / latch_slots / boost_held(), set by ppo.py --boost-latch-steps.
"""
import bisect
import math
import torch

MSCPS = 430
MSL = 42.0  # real default_msl: a new body point every 42 px
CST = 0.43  # real cst: contraction of older points on each new point (game.js)
CT_TAPS = 10  # truncation of the contraction recurrence (<0.02 px error)
SEG = MSL * (1 - CST)  # 23.94 px steady-state spacing; gaps near the head are 42, 42, 37.5, 33, 28.5
# boost pellets (verified against real recordings): boosting removes score in quanta q(S) and drops ~92% of it as a pellet at the tail
PELLET_Q0, PELLET_QS, PELLET_QMAX, PELLET_RET, PELLET_QJ, PELLET_JIT = 1.225, 1 / 8500, 4.4, 0.92, 0.065, 10.0
DT = 0.05
SPEED_MUL = 31.25
TURN_MUL = 0.033 * 125
BOOST_SP = 14.0
SP_ACC = 17.0  # sp units per second
START_S = 10.5
MIN_BOOST_S = 11.0
BOOST_SEG_PER_S = 0.5  # (old model, unused) 
# Real-game measurements (fidelity audit, verified against game.js + real recordings):
VALUE_C = 0.4775  # a food item of size sz grows a snake by VALUE_C * sz^2/10 score; food_val stores sz^2/10 (what bot.js sees)
BOOST_COST_A, BOOST_COST_B = 7.0, 1 / 650  # boosting costs (A + B*S) score per second (fit to real_traj: ~7.2/s small, ~10/s @2k, ~15/s @5.5k)
DELAY_P = (0.05, 0.65, 0.30)  # P(action applied after 0 / 50 / 100 ms)
DEATH_DROP = 0.6

K = 32  # angular sectors, sector 0 = straight ahead
R_NEAR = 400.0
R_FAR = 1500.0
R_OWN = 600.0
R_FOOD_NEAR = 300.0
OWN_SKIP = 6
N_SCALARS = 10
OBS_DIM = K * 9 + N_SCALARS

# ---- observation v2 = the v1 observation above (OBS_DIM = OBS_V1, unchanged) followed by the FAR block ----
# The server sends VIS_SECTOR px map sectors; the client knows a (2*VIS_SECTORS+1)^2 window of them around our head's
# sector. Window rule ("known"), coordinates relative to the arena centre: sector column floor(x / VIS_SECTOR) and row
# floor(y / VIS_SECTOR) both within VIS_SECTORS of our head's. An enemy snake is KNOWN iff its head or any valid body
# point lies in the window (then all of its points count); food is known iff it lies in the window. Far block layout
# (16-sector blocks: sector_of(..., FAR_K), sector 0 straight ahead; ds = max(0, d - 14.5 sc_j) as in v1; points = the
# v1 point set, k = 0 head + valid body points):
#   vbody[16] max over known enemy points of clamp(1 - ds / R_VIS, 0, 1)
#   vhead[16] max over known enemy heads of clamp(1 - d / R_VIS, 0, 1)
#   vbig[16]  max over known enemy heads of clamp(1 - d / R_VIS, 0, 1) * sigmoid(log(S_j / S_me))
#   vmass[16] min(1, log1p(number of known enemy points with ds < R_VIS) / 6)
#   vfood[16] log1p(sum over known food with R_FAR <= d < R_VIS of food_val * (1 - d / R_VIS) / 20)
#   vwall[16] clamp(1 - t / R_VIS, 0, 1), t = distance along the 16 sector-centre rays to the arena circle
#   coverage(r) for r in RING_R: share of the 32 v1 sectors holding a known enemy point with ds < r          [3]
#   longest circular run of such empty 32-sectors / 32 for r in GAP_R (1 when all are empty)               [2]
#   min(1, known snakes / CROWD_N), min(1, log1p(sum of known enemy S / S_me) / 5)                         [2]
# Mirrored in extension/bot.js buildObs (checked by tests/parity.mjs on tests/dump_state.py dumps).
OBS_V1 = OBS_DIM  # 298
FAR_K = 16
R_VIS = 3000.0
VIS_SECTOR = 480.0
VIS_SECTORS = 3
RING_R = (600.0, 1200.0, 2400.0)
GAP_R = (1200.0, 2400.0)
CROWD_N = 50.0
FAR_DIM = 6 * FAR_K + len(RING_R) + len(GAP_R) + 2  # 103
OBS_V2 = OBS_V1 + FAR_DIM  # 401
FAR_BIG = 1e9  # "no point" distance inside the far block

# relative steering targets (radians); dense near 0 so big slow-turning snakes get fine control
ACT_OFFSETS = [0.0, 0.05, -0.05, 0.15, -0.15, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0, 1.6, -1.6, 2.3, -2.3, math.pi]
N_STEER = len(ACT_OFFSETS)
# Macro steering actions after the 16 fixed offsets: SlitherSim.step(steer_idx) also accepts these indices and computes
# the offset with a scripted controller (mirrored in extension/bot.js). Scripted bots only ever use 0..N_STEER-1.
MACRO_ENCIRCLE = N_STEER  # 16: spiral around the best target snake, see encircle_offsets()
MACROS = {MACRO_ENCIRCLE: "encircle"}
# ENCIRCLE controller (same targeting rules as encircler_action; keep in sync with bot.js)
ENC_RATIO = 2.0  # targets: snakes with S_target < ENC_RATIO * S_me ...
ENC_REACH = 1500.0  # ... whose head is closer than this (px, head to head); the nearest one is the target
ENC_LEAD_T = 0.8  # aim around the target head predicted this many seconds ahead (straight line, current speed)
ENC_ANG_OFF = 1.4  # orbit point: this far (rad) around the ring from the target->me direction, in the orbit direction
ENC_SHRINK, ENC_RMIN = 0.6, 130.0  # ring radius = max(ENC_SHRINK * head distance, ENC_RMIN) ...
ENC_RMAX, ENC_BODY_FRAC, ENC_RMAX_MIN = 400.0, 0.85, 78.0  # ... <= clamp(min(ENC_RMAX, ENC_BODY_FRAC * sct*SEG / 2pi), min=ENC_RMAX_MIN)


def score_tables():
    fm = [(1 - i / MSCPS) ** 2.25 for i in range(MSCPS)]
    fm.append(fm[-1])
    fp = [0.0]
    for i in range(1, MSCPS + 1):
        fp.append(fp[-1] + 1 / fm[i - 1])
    fm = torch.tensor(fm, dtype=torch.float64)
    fp = torch.tensor(fp, dtype=torch.float64)
    thr = 15 * (fp - 1) - 5  # score at (sct=i, fam=0)
    seg_val = 15 / fm  # score per segment at sct=i
    return thr.float(), seg_val.float()


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def contraction_weights(P, cst=CST, T=CT_TAPS):
    """game.js contraction as a fixed linear filter in k-order (0 = head, 1 = newest trail point).
    Exact loop: p'_k = p_k + c_k*(p'_{k-1} - p_k), c_k = 0 (k<=3), cst*(k-3)/4 (k=4..6), cst (k>=7).
    Unrolled p'_k = sum_i W[k,i]*p_{k-i}; the last tap absorbs the remainder so rows sum to 1."""
    k = torch.arange(P + 1, dtype=torch.float64)
    c = torch.where(k >= 4, cst * torch.clamp(k - 3, max=4) / 4, torch.zeros_like(k))
    W = torch.zeros(P + 1, T + 1, dtype=torch.float64)
    prod = torch.ones(P + 1, dtype=torch.float64)
    for i in range(T + 1):
        ki = torch.arange(P + 1) - i
        ok = ki >= 1
        ci = torch.where(ok, c[ki.clamp(min=0)], torch.zeros_like(k))
        W[:, i] = torch.where(ok, prod * (1 - ci) if i < T else prod, torch.zeros_like(k))
        prod = prod * ci
    W[0] = 0
    W[0, 0] = 1
    return W.float()


def steady_offsets(P, cst=CST, msl=MSL):
    """distance of trail point k=1..P behind the newest trail point on a straight body (42, 42, 37.5, 33, 28.5, 23.94...)"""
    g = [msl, msl] + [msl * (1 - cst * n / 4) for n in (1, 2, 3)] + [msl * (1 - cst)] * max(0, P - 6)
    return torch.cat([torch.zeros(1, dtype=torch.float64), torch.tensor(g[: P - 1], dtype=torch.float64).cumsum(0)]).float()


def sector_of(dx, dy, ang, k=K):
    return sector_from_rel(torch.atan2(dy, dx) - ang, k)


def sector_from_rel(rel, k=K):
    """Sector (0..k-1, sector 0 centred straight ahead) of the relative angle rel = atan2(dy, dx) - ang. For k = K this
    is exactly the v1 rule (same float operations), so one atan2 can serve the 32- and the 16-sector features."""
    s = torch.floor(torch.remainder(rel + math.pi / k, 2 * math.pi) / (2 * math.pi / k)).long()
    return s.clamp_(0, k - 1)


def vis_cell(x):
    """floor(x / VIS_SECTOR) as long, exactly: the float32 quotient can round onto the next integer near a sector
    boundary, so the result is corrected against exact products (c * VIS_SECTOR is exact in float32 for |c| < 34952).
    bot.js Math.floor((xx - grd) / 480) is exact in float64, so both agree on every float32 position."""
    c = torch.floor(x / VIS_SECTOR)
    c = c - (c * VIS_SECTOR > x).to(c.dtype) + ((c + 1) * VIS_SECTOR <= x).to(c.dtype)
    return c.long()


def max_free_run(occ):
    """occ [..., n] bool -> longest circular run of False entries (n when all are False), as float."""
    free = (~occ).float()
    f2 = torch.cat([free, free], -1)
    c = f2.cumsum(-1)
    last = torch.where(f2 == 0, c, torch.zeros_like(c)).cummax(-1).values  # free count at the last occupied entry
    return (c - last).amax(-1).clamp(max=occ.shape[-1])


class SlitherSim:
    def __init__(self, E, N, P=320, F_nat=2048, F_dead=1024, R=4500.0, device="cuda", seed=0, spawn_big=0.0, F_boost=2048,
                 obs_v2=False):
        """R: arena radius, float or (lo, hi) to randomize per env. spawn_big: prob. a respawn starts log-uniform big.
        obs_v2: obs() returns [E, N, OBS_V2] (v1 + far block) instead of [E, N, OBS_DIM]; nothing else changes."""
        self.E, self.N, self.P = E, N, P
        self.obs_v2 = bool(obs_v2)
        self.far_chunk = 1 << 22  # max (pair, point) elements the far block processes at once (~50 B each, transient)
        self.far_debug = False  # True: far_obs() keeps its known snakes / food in self.far_info (parity dumps)
        self.spawn_big = spawn_big
        self.spawn_big_max = 6000.0
        self.F_nat, self.F_dead, self.F_boost = F_nat, F_dead, F_boost
        self.F = F_nat + F_dead + F_boost  # slots: natural | death orbs | boost pellets
        self.dev = device
        self.g = torch.Generator(device=device).manual_seed(seed)
        if isinstance(R, (tuple, list)):
            self.Rv = R[0] + (R[1] - R[0]) * torch.rand(E, device=device, generator=self.g)
        else:
            self.Rv = torch.full((E,), float(R), device=device)
        self.R = self.Rv  # backwards compat
        self.thr, self.seg_val = [t.to(device) for t in score_tables()]
        self.act_off = torch.tensor(ACT_OFFSETS, device=device)
        self.kang = torch.arange(K, device=device) * (2 * math.pi / K)
        self.karange = torch.arange(P + 1, device=device)  # 0 = head, 1.. = trail points
        self.ctW = contraction_weights(P).to(device)
        self.offs = steady_offsets(P).to(device)
        self.karP = torch.arange(P, device=device)
        self.Q = 3
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=device, dtype=dt)
        self.head = z(E, N, 2)
        self.ang = z(E, N)
        self.sp = z(E, N)
        self.S = z(E, N)
        self.trail = z(E, N, P, 2)
        self.tptr = z(E, N, dt=torch.long)
        self.age = z(E, N, dt=torch.long)
        self.boosting = z(E, N, dt=torch.bool)
        self.prev_boosting = z(E, N, dt=torch.bool)
        self.boost_tmr = z(E, N)
        self.boost_ptr = z(E, dt=torch.long)
        self.boost_pellets = True  # False = old model (continuous cost, nothing dropped)
        self.q_tgt = z(E, N, self.Q)
        self.q_boost = z(E, N, self.Q, dt=torch.bool)
        # boost latch (ppo.py --boost-latch-steps; mirrors bot.js DECODE): once the boost REQUEST of a latch_slots snake
        # turns on, it stays on for at least boost_latch steps (the request, before the action delay, like the command
        # bot.js sends). 0 = off (as before). latch_left = steps still forced on; boost_held() = forced in the next step
        self.boost_latch = 0
        self.latch_slots = torch.zeros(N, dtype=torch.bool, device=device)
        self.latch_left = z(E, N, dt=torch.long)
        self.prev_off = z(E, N)
        self.delay = torch.full((E, N), 2, dtype=torch.long, device=device)  # per snake, resampled at respawn
        self.food_pos = z(E, self.F, 2)
        self.food_val = z(E, self.F)
        self.food_t = z(E, self.F)
        self.dead_ptr = z(E, dt=torch.long)
        self.t = 0
        self.kills = z(E, N)  # credited kills this step
        self.kill_coef = 0.0  # reward per kill = kill_coef * (U(victim) - U(START_S) + 0.5)
        self.upset_coef = 0.0  # extra reward per kill = upset_coef * max(0, U(victim) - U(killer))
        self.boost_reward_scale = 1.0  # <1 refunds part of the boost cost in the reward (curriculum)
        self.crowd_coef = 0.0  # per-step reward * sum of nearby enemy-head proximity (encourages seeking action)
        self.food_center_pow = 0.5  # natural food radius = R * u**pow; 0.5 = uniform, higher = denser center
        self.big_slots = torch.zeros(N, dtype=torch.bool, device=device)  # slots that always respawn big (encirclers)
        self.big_range = (1500.0, 8000.0)
        self.enc_target = "nearest"  # encircler_action prey: 'nearest' wrappable snake, or 'biggest' one within reach
        self.enc_boost_p = None  # encircler_action boost_p override (None = the caller's, i.e. 1.0 from ppo.py)
        self.spawn_frac = 0.85  # respawn candidates are uniform in the disk of radius spawn_frac * R
        self.big_drop = 1.0  # big_slots (encircler bots) drop big_drop * death_drop of their score (1.0 = as everyone)
        # food the observation knows: None = as before (v1 food features: all food; far block: the VIS_SECTORS window);
        # an int V = only food in the (2V+1)^2 map-sector window around our head's sector, for v1 AND the far block
        self.food_vis = None
        self.churn_slots = torch.zeros(N, dtype=torch.bool, device=device)  # snakes that randomly quit (player churn)
        self.churn_tau = 0.0  # mean seconds before a churn-slot snake quits; 0 = off
        self.death_drop = DEATH_DROP  # fraction of a dead snake's score dropped as orbs
        self.food_scale = 1.0  # extra multiplier on natural food growth (1.0 = real)
        self.churn_drop = 0.0  # fraction of death_drop left behind by a snake that quits (churn)
        self.eat_mult = 1.0  # multiplier on eat radius (14.5*sc + 25)
        self.death_coef = 1.0  # multiplier on the death penalty (risk aversion)
        self.big_respawn_p = 1.0  # chance a big_slots snake respawns big again (else small)
        self.enc_coef = 0.0  # potential-based shaping for encircling smaller snakes (ArenaSim only)
        self.enc_slots = 0  # first enc_slots snakes (the learning policy) get the shaping
        self.phi = torch.zeros(E, N, device=device)
        self.boost_crowd_coef = 0.0  # extra cost per step boosting near enemy bodies (x max body-near proximity)
        self.last_near = torch.zeros(E, N, device=device)
        self.utility = "log"  # reward = delta U(length); 'sqrt' is less risk-averse than 'log'
        self.reset()

    @property
    def obs_dim(self):
        """Width of obs(): OBS_V2 with obs_v2, else OBS_DIM (= OBS_V1)."""
        return OBS_V2 if self.obs_v2 else OBS_DIM

    # ---------- helpers ----------
    def rand(self, *s):
        return torch.rand(*s, device=self.dev, generator=self.g)

    def rand_disk(self, Rs, frac, pow=0.5):
        n = Rs.numel()
        r = Rs * frac * self.rand(n) ** pow
        th = self.rand(n) * 2 * math.pi
        return torch.stack([r * th.cos(), r * th.sin()], -1)

    def sct(self, S=None):
        S = self.S if S is None else S
        return (torch.searchsorted(self.thr, S.contiguous(), right=True) - 1).clamp_(1, MSCPS)

    def sc_of(self, sct):
        return torch.clamp(1 + (sct.float() - 2) / 106, max=6.0)

    def points(self):
        """Body points in k-order: [E,N,P+1,2], k=0 head, k>=1 trail newest->oldest; valid mask."""
        idx = torch.remainder(self.tptr[..., None] - self.karange[None, None, :-1], self.P)
        body = torch.gather(self.trail, 2, idx[..., None].expand(-1, -1, -1, 2))
        pts = torch.cat([self.head[:, :, None], body], 2)
        nval = torch.clamp(self.sct(), max=self.P)
        valid = self.karange[None, None] <= nval[..., None]
        return pts, valid

    def U(self, S):
        return 2 * torch.sqrt(S) if self.utility == "sqrt" else torch.log(S)

    # ---------- spawning ----------
    def reset(self):
        self.food_pos[:, : self.F_nat] = self.rand_disk(self.Rv.repeat_interleave(self.F_nat), 0.98, self.food_center_pow).view(self.E, self.F_nat, 2)
        self.food_val[:, : self.F_nat] = self.nat_val(self.E * self.F_nat).view(self.E, self.F_nat)
        self.food_val[:, self.F_nat :] = 0
        allm = torch.ones(self.E, self.N, dtype=torch.bool, device=self.dev)
        self.respawn(allm, safe=False)

    def nat_val(self, n):
        sz = (5.5 + 1.5 * torch.randn(n, device=self.dev, generator=self.g)).clamp_(3, 9.5)
        return sz * sz / 10

    def respawn(self, mask, safe=True):
        e, n = mask.nonzero(as_tuple=True)
        M = e.numel()
        if M == 0:
            return
        C = 8
        cand = self.rand_disk(self.Rv[e].repeat_interleave(C), self.spawn_frac).view(M, C, 2)
        if safe:
            pts, valid = self.points()
            P1 = self.P + 1
            ep = pts[e].view(M, 1, self.N * P1, 2)
            ev = valid[e].view(M, 1, self.N * P1)
            d = (cand[:, :, None] - ep).norm(dim=-1)
            d = torch.where(ev, d, torch.full_like(d, 1e9)).amin(-1)
            best = d.argmax(1)
            pos = cand[torch.arange(M, device=self.dev), best]
        else:
            pos = cand[:, 0]
        ang = self.rand(M) * 2 * math.pi
        self.head[e, n] = pos
        self.ang[e, n] = ang
        S0 = torch.full((M,), START_S, device=self.dev)
        if self.spawn_big > 0:
            big = self.rand(M) < self.spawn_big
            S0 = torch.where(big, torch.exp(math.log(START_S) + self.rand(M) * (math.log(self.spawn_big_max) - math.log(START_S))), S0)
        r_ = self.rand(M)
        self.delay[e, n] = torch.where(r_ < DELAY_P[0], 1, torch.where(r_ < DELAY_P[0] + DELAY_P[1], 2, 3))
        if self.big_slots.any():
            bs = self.big_slots[n] & (self.rand(M) < self.big_respawn_p)
            S0 = torch.where(bs, torch.exp(math.log(self.big_range[0]) + self.rand(M) * (math.log(self.big_range[1]) - math.log(self.big_range[0]))), S0)
        self.S[e, n] = S0
        self.sp[e, n] = 5.79
        self.age[e, n] = 0
        self.boosting[e, n] = False
        self.prev_boosting[e, n] = False
        self.boost_tmr[e, n] = 0
        self.prev_off[e, n] = 0
        self.q_tgt[e, n] = ang[:, None]
        self.q_boost[e, n] = False
        self.latch_left[e, n] = 0
        dirv = torch.stack([ang.cos(), ang.sin()], -1)
        line = pos[:, None] - (MSL / 2 + self.offs[None, :, None]) * dirv[:, None]  # real steady-state body shape
        self.trail[e, n] = line.flip(1)
        self.tptr[e, n] = self.P - 1

    # ---------- step ----------
    def steer_offsets(self, steer_idx):
        """Heading offsets (rad) for steer_idx [E,N] long: 0..N_STEER-1 index ACT_OFFSETS, MACRO_ENCIRCLE uses
        encircle_offsets() on the current state. Without any macro index this is exactly act_off[steer_idx]."""
        macro = steer_idx == MACRO_ENCIRCLE
        if not bool(macro.any()):
            return self.act_off[steer_idx]
        return torch.where(macro, encircle_offsets(self), self.act_off[steer_idx.masked_fill(macro, 0)])

    def boost_held(self):
        """[E, N] bool: snakes whose boost request the latch (boost_latch) forces on in the coming step(), whatever
        boost they pass. Always False with boost_latch = 0. Call it before step(); respawn clears it."""
        return self.latch_left > 0

    def step(self, steer_idx, boost):
        """steer_idx [E,N] long: 0..N_STEER-1 into ACT_OFFSETS or MACRO_ENCIRCLE (16, scripted encircle_offsets);
        boost [E,N] bool (with boost_latch > 0 OR-ed with boost_held()). prev_off (obs scalars 8-9) is the realized
        offset. Returns reward, done, info."""
        E, N = self.E, self.N
        if self.boost_latch > 0:  # latch: an off -> on request (q_boost[..., -1] = last request) is held for boost_latch steps
            held = self.latch_left > 0
            boost = boost.bool() | held
            onset = boost & ~self.q_boost[..., -1] & self.latch_slots[None]
            self.latch_left = torch.where(onset, torch.full_like(self.latch_left, int(self.boost_latch) - 1),
                                          (self.latch_left - 1).clamp(min=0))
        off = self.steer_offsets(steer_idx)
        self.prev_off = off
        tgt = self.ang + off
        self.q_tgt = torch.roll(self.q_tgt, -1, 2)
        self.q_boost = torch.roll(self.q_boost, -1, 2)
        self.q_tgt[..., -1] = tgt
        self.q_boost[..., -1] = boost
        qi = (self.Q - self.delay)[..., None]
        a_tgt = torch.gather(self.q_tgt, 2, qi)[..., 0]
        a_boost = torch.gather(self.q_boost, 2, qi)[..., 0]

        S0 = self.S.clone()
        sct = self.sct()
        sc = self.sc_of(sct)
        scang = 0.13 + 0.87 * ((7 - sc) / 6) ** 2
        self.boosting = a_boost & (self.S > MIN_BOOST_S)
        tsp = torch.where(self.boosting, torch.full_like(sc, BOOST_SP), 5.39 + 0.4 * sc)
        self.sp = self.sp + (tsp - self.sp).clamp(-SP_ACC * DT, SP_ACC * DT)
        mt = TURN_MUL * scang * torch.clamp(self.sp / 4.8, max=1.0) * DT
        self.ang = torch.remainder(self.ang + wrap(a_tgt - self.ang).clamp(-mt, mt), 2 * math.pi)
        v = self.sp * SPEED_MUL * DT
        self.head = self.head + torch.stack([self.ang.cos(), self.ang.sin()], -1) * v[..., None]
        # boost cost
        S_pre = self.S
        if self.boost_pellets:
            # real server: score leaves in quanta q (one pellet each) at rate (A + B*S)/q per second; every press costs one q at once
            rate = BOOST_COST_A + BOOST_COST_B * self.S
            qm = (PELLET_Q0 + PELLET_QS * self.S).clamp(max=PELLET_QMAX)
            q = qm * (1 + PELLET_QJ * (2 * self.rand(E, N) - 1))
            Dt = qm / rate
            onset = self.boosting & ~self.prev_boosting
            self.boost_tmr = torch.where(onset, 0.0, torch.where(self.boosting, self.boost_tmr - DT, self.boost_tmr))
            nq = torch.where(self.boosting & (self.boost_tmr <= 1e-6), 1 + torch.floor(-self.boost_tmr / Dt), 0.0).clamp(max=2)
            nq = torch.where(self.S - nq * q >= 10.0, nq, 0.0)
            self.boost_tmr = self.boost_tmr + nq * Dt
            self.S = self.S - nq * q
            self.drop_q = nq * q
            self.prev_boosting = self.boosting.clone()
        else:
            self.S = torch.where(self.boosting, (self.S - (BOOST_COST_A + BOOST_COST_B * self.S) * DT).clamp(min=10.0), self.S)
            self.drop_q = torch.zeros_like(self.S)
        boost_logcost = self.U(S_pre) - self.U(self.S)

        # trail
        last = torch.gather(self.trail, 2, self.tptr[..., None, None].expand(E, N, 1, 2))[:, :, 0]
        dv = self.head - last
        dn = dv.norm(dim=-1)
        adv = dn >= MSL  # real client: new point every 42 px (boost moves 21.9 px/step, so at most one per step)
        self.tptr = torch.where(adv, (self.tptr + 1) % self.P, self.tptr)
        newpt = last + dv / dn[..., None].clamp(min=1e-6) * MSL
        upd = adv[..., None, None] & (torch.arange(self.P, device=self.dev)[None, None, :, None] == self.tptr[..., None, None])
        self.trail = torch.where(upd, newpt[:, :, None], self.trail)
        self.contract(adv)

        # food
        sc = self.sc_of(self.sct())
        eat_r = (14.5 * sc + 25) * self.eat_mult
        gain, self.gain_orb, eaten = self.eat(eat_r)
        self.gain_all = gain
        self.S = self.S + gain
        nat_eaten = eaten.clone()
        nat_eaten[:, self.F_nat :] = False
        ne = nat_eaten.nonzero(as_tuple=True)
        if ne[0].numel():
            self.food_pos[ne] = self.rand_disk(self.Rv[ne[0]], 0.98, self.food_center_pow)
            self.food_val[ne] = self.nat_val(ne[0].numel())
        self.food_val[:, self.F_nat :] = torch.where(eaten[:, self.F_nat :], 0.0, self.food_val[:, self.F_nat :])
        # orb decay (40s)
        old = (self.t - self.food_t) > 40.0 / DT
        old[:, : self.F_nat] = False
        self.food_val = torch.where(old, 0.0, self.food_val)

        # collisions
        pts, valid = self.points()
        P1 = self.P + 1
        sct = self.sct()
        sc = self.sc_of(sct)
        hit_by = self.collide(pts, valid, sc)  # E,N(victim),N(owner of body)
        hit = hit_by.any(-1)
        wall = self.head.norm(dim=-1) > self.Rv[:, None]
        dead = hit | wall
        quit_ = torch.zeros_like(dead)
        if self.churn_tau > 0:
            quit_ = self.churn_slots[None] & (self.rand(E, N) < DT / self.churn_tau) & ~dead
            dead = dead | quit_
        # kill credit: owner of body hit (first)
        killer = hit_by.float().argmax(-1)
        self.last_killer = torch.where(hit, killer, -1)  # diagnostics only: body owner, -1 = no hit
        self.last_quit = quit_
        self.kills = torch.zeros(E, N, device=self.dev).scatter_add_(1, killer, hit.float())
        kval = torch.where(hit, (self.U(self.S) - self.U(torch.full_like(self.S, START_S))).clamp(min=0) + 0.5, 0.0)
        kill_rew = torch.zeros(E, N, device=self.dev).scatter_add_(1, killer, kval)
        upset = torch.where(hit, (self.U(self.S) - self.U(torch.gather(self.S, 1, killer))).clamp(min=0), 0.0)
        upset_rew = torch.zeros(E, N, device=self.dev).scatter_add_(1, killer, upset)

        # reward: delta log score; death penalty
        rew = self.U(self.S) - self.U(S0) + (1 - self.boost_reward_scale) * boost_logcost + self.kill_coef * kill_rew + self.upset_coef * upset_rew
        if self.boost_crowd_coef:
            rew = rew - self.boost_crowd_coef * self.boosting.float() * self.last_near
        if self.crowd_coef:
            hd = (self.head[:, :, None] - self.head[:, None]).norm(dim=-1)
            prox = (1 - hd / R_FAR).clamp(0, 1) * (1 - torch.eye(N, device=self.dev))[None]
            rew = rew + self.crowd_coef * prox.sum(-1)
        death_pen = -((self.U(self.S) - self.U(torch.full_like(self.S, START_S))).clamp(min=0) + 0.2)
        rew = torch.where(dead, self.death_coef * death_pen, rew)
        if self.enc_coef and self.enc_slots:
            phi_new = torch.zeros_like(self.phi)
            phi_new[:, : self.enc_slots] = self.enc_coef * self.encircle_potential(pts, valid)
            rew = rew + torch.where(dead, -self.phi, 0.997 * phi_new - self.phi)
            self.phi = torch.where(dead, 0.0, phi_new)
        info = {"death_S": self.S[dead], "death_age": self.age[dead], "dead": dead, "S": self.S}

        if self.boost_pellets:
            self.drop_pellets(dead, pts, valid)
        if dead.any():
            self.drop_orbs(dead, pts, valid, quit_)
            self.respawn(dead)
        self.age += 1
        self.t += 1
        return rew, dead, info

    def eat(self, eat_r):
        """Each food goes to the nearest snake whose head is within its eat radius. Returns gain, orb gain, eaten[E,F]."""
        E, N = self.E, self.N
        fd = (self.head[:, :, None] - self.food_pos[:, None]).norm(dim=-1)  # E,N,F
        cand = (fd < eat_r[..., None]) & (self.food_val > 0)[:, None]
        fdm = torch.where(cand, fd, torch.full_like(fd, 1e9))
        eater = fdm.argmin(1)  # E,F
        eaten = cand.any(1)
        dead_slot = torch.zeros_like(eaten); dead_slot[:, self.F_nat : self.F_nat + self.F_dead] = True
        nat = torch.zeros_like(eaten); nat[:, : self.F_nat] = True
        val = self.food_val * VALUE_C * torch.where(nat, self.food_scale, 1.0)
        gain = torch.zeros(E, N, device=self.dev).scatter_add_(1, eater, val * eaten)
        orb = torch.zeros(E, N, device=self.dev).scatter_add_(1, eater, val * (eaten & dead_slot))
        return gain, orb, eaten

    def encircle_potential(self, pts, valid):
        raise NotImplementedError("encircle shaping needs ArenaSim")

    def contract(self, adv):
        """game.js body contraction for snakes that just added a point (adv [E,N] bool), as a fixed linear filter."""
        P, T1 = self.P, self.ctW.shape[1]
        idx = torch.remainder(self.tptr[..., None] - self.karP, P)  # slots of k=1..P (newest first)
        gi = idx[..., None].expand(-1, -1, -1, 2)
        body = torch.gather(self.trail, 2, gi)
        out = body * self.ctW[1:, 0, None]
        for i in range(1, T1):
            out[:, :, i:] += body[:, :, :-i] * self.ctW[1 + i:, i, None]
        out = torch.where(adv[..., None, None], out, body)
        self.trail = self.trail.scatter(2, gi, out)

    def drop_pellets(self, dead, pts, valid):
        """Boost pellets: worth PELLET_RET of the score removed, dropped at the tail (one per step at most)."""
        E, N = self.E, self.N
        m = (self.drop_q > 0) & ~dead
        if self.F_boost == 0:
            return
        c = torch.cumsum(m.long(), 1) - 1
        slot = self.F_nat + self.F_dead + torch.remainder(self.boost_ptr[:, None] + c, self.F_boost)
        ei, ni = m.nonzero(as_tuple=True)
        if ei.numel() == 0:
            return
        s = slot[ei, ni]
        tail = torch.clamp(self.sct(), max=self.P)[ei, ni]
        pos = pts[ei, ni, tail] + (self.rand(ei.numel(), 2) - 0.5) * 2 * PELLET_JIT
        sz = torch.round(5 * torch.sqrt(10 * PELLET_RET * self.drop_q[ei, ni] / VALUE_C)) / 5
        self.food_pos[ei, s] = pos
        self.food_val[ei, s] = sz * sz / 10
        self.food_t[ei, s] = float(self.t)
        self.boost_ptr = self.boost_ptr + m.sum(1)

    def collide(self, pts, valid, sc):
        E, N, P1 = self.E, self.N, self.P + 1
        fp = pts.view(E, 1, N * P1, 2)
        d = (self.head[:, :, None] - fp).norm(dim=-1).view(E, N, N, P1)
        thr = 14.5 * sc[:, None, :, None] + 8 * sc[:, :, None, None]
        own = torch.eye(N, dtype=torch.bool, device=self.dev)[None, :, :, None]
        return ((d < thr) & valid[:, None] & ~own).any(-1)

    def drop_orbs(self, dead, pts, valid, quit_=None):
        """Real-game death drops: ~death_drop of the score as many same-size orbs (one size per death, mostly
        sz 13.6 = 8.84 score) spread along the body, at most 2 per body point (giants get bigger orbs)."""
        E, N, P1 = self.E, self.N, self.P + 1
        nv = valid.sum(-1).clamp(min=1)  # body points incl. head
        u = self.rand(E, N)
        sz = torch.where(u < 0.60, torch.full_like(u, 13.6), torch.where(u < 0.76, torch.full_like(u, 13.8),
             torch.where(u < 0.93, 14.0 + 0.2 * torch.floor(self.rand(E, N) * 3), 14.6 + 0.2 * torch.floor(self.rand(E, N) * 17))))
        ov = sz * sz / 10  # obs units (what bot.js sees)
        mass = self.death_drop * self.S
        if self.big_drop != 1.0:
            mass = torch.where(self.big_slots[None, :], mass * self.big_drop, mass)
        if quit_ is not None:
            mass = torch.where(quit_, mass * self.churn_drop, mass)
        n = torch.round(mass / (VALUE_C * ov)).long()
        cap = 2 * nv
        ov = torch.where(n > cap, mass / (VALUE_C * cap), ov)
        n = torch.minimum(n, cap)
        J = 2 * P1
        j = torch.arange(J, device=self.dev)
        m = dead[..., None] & (j[None, None] < n[..., None])  # E,N,J
        pidx = (j[None, None] * nv[..., None]) // n.clamp(min=1)[..., None]
        m = m.view(E, N * J)
        c = torch.cumsum(m.long(), 1) - 1
        slot = self.F_nat + torch.remainder(self.dead_ptr[:, None] + c, self.F_dead)
        ei, ji = m.nonzero(as_tuple=True)
        if ei.numel() == 0:
            return
        s = slot[ei, ji]
        ni = ji // J
        pi = pidx.view(E, N * J)[ei, ji].clamp(max=P1 - 1)
        jit = (self.rand(ei.numel(), 2) - 0.5) * 24
        self.food_pos[ei, s] = pts[ei, ni, pi] + jit
        self.food_val[ei, s] = ov[ei, ni]
        self.food_t[ei, s] = float(self.t)
        self.dead_ptr = self.dead_ptr + m.sum(1)

    # ---------- observation ----------
    def obs(self):
        E, N, P1 = self.E, self.N, self.P + 1
        pts, valid = self.points()
        sct = self.sct()
        sc = self.sc_of(sct)
        hx, hy = self.head[..., 0], self.head[..., 1]
        ang = self.ang

        # bodies: [E, N(me), N(other), P1]
        dx = pts[:, None, :, :, 0] - hx[:, :, None, None]
        dy = pts[:, None, :, :, 1] - hy[:, :, None, None]
        d = torch.sqrt(dx * dx + dy * dy)
        sec = sector_of(dx, dy, ang[:, :, None, None])
        ds = (d - 14.5 * sc[:, None, :, None]).clamp(min=0)
        own = torch.eye(N, dtype=torch.bool, device=self.dev)[None, :, :, None]
        enemy = valid[:, None] & ~own
        mine = valid[:, None] & own & (self.karange >= OWN_SKIP)[None, None, None]
        near = torch.where(enemy, (1 - ds / R_NEAR).clamp(0, 1), 0.0)
        far = torch.where(enemy, (1 - ds / R_FAR).clamp(0, 1), 0.0)
        ownp = torch.where(mine, (1 - ds / R_OWN).clamp(0, 1), 0.0)
        sec = sec.view(E, N, N * P1)

        def amax(src):
            out = torch.zeros(E, N, K, device=self.dev)
            return out.scatter_reduce_(2, sec, src.reshape(E, N, N * P1), "amax")

        f_near, f_far, f_own = amax(near), amax(far), amax(ownp)
        self.last_near = f_near.amax(-1)

        # heads [E, N(me), N(other)]
        hdx = hx[:, None, :] - hx[:, :, None]
        hdy = hy[:, None, :] - hy[:, :, None]
        hd = torch.sqrt(hdx * hdx + hdy * hdy)
        hsec = sector_of(hdx, hdy, ang[:, :, None])
        noself = ~torch.eye(N, dtype=torch.bool, device=self.dev)[None]
        hprox = torch.where(noself, (1 - hd / R_FAR).clamp(0, 1), 0.0)
        # their heading vs direction from them to me
        to_me = torch.atan2(-hdy, -hdx)
        approach = torch.cos(ang[:, None, :] - to_me).clamp(min=0) * (self.sp[:, None, :] / BOOST_SP)
        threat = hprox * approach
        bigger = hprox * torch.sigmoid(torch.log(self.S[:, None, :] / self.S[:, :, None]))

        def hmax(src):
            out = torch.zeros(E, N, K, device=self.dev)
            return out.scatter_reduce_(2, hsec, src, "amax")

        f_head, f_threat, f_big = hmax(hprox), hmax(threat), hmax(bigger)

        # food [E, N, F]
        fdx = self.food_pos[:, None, :, 0] - hx[..., None]
        fdy = self.food_pos[:, None, :, 1] - hy[..., None]
        fd = torch.sqrt(fdx * fdx + fdy * fdy)
        fsec = sector_of(fdx, fdy, ang[..., None])
        fv = self.food_val[:, None, :].expand_as(fd)
        if self.food_vis is not None:
            fv = torch.where(self.food_known(self.food_pos[:, None, :, 0], self.food_pos[:, None, :, 1]), fv, 0.0)
        fnear = torch.where(fd < R_FOOD_NEAR, fv, 0.0)
        ffar = torch.where((fd >= R_FOOD_NEAR) & (fd < R_FAR), fv * (1 - fd / R_FAR), 0.0)
        food_n = torch.zeros(E, N, K, device=self.dev).scatter_add_(2, fsec, fnear)
        food_f = torch.zeros(E, N, K, device=self.dev).scatter_add_(2, fsec, ffar)
        food_n = torch.log1p(food_n / 5)
        food_f = torch.log1p(food_f / 20)

        # wall: distance along each sector ray to arena circle
        ra = ang[..., None] + self.kang  # E,N,K
        ux, uy = ra.cos(), ra.sin()
        pu = hx[..., None] * ux + hy[..., None] * uy
        pp = (hx * hx + hy * hy)[..., None]
        t = -pu + torch.sqrt((pu * pu - (pp - self.Rv[:, None, None] ** 2)).clamp(min=0))
        f_wall = (1 - t / R_FAR).clamp(0, 1)

        r = self.head.norm(dim=-1)
        scal = torch.stack(
            [
                torch.log(self.S) / 10,
                sc / 6,
                sct.float() / MSCPS,
                self.sp / BOOST_SP,
                self.q_boost[..., -1].float(),
                (self.S > MIN_BOOST_S).float(),
                0.13 + 0.87 * ((7 - sc) / 6) ** 2,
                (1 - (self.Rv[:, None] - r) / R_FAR).clamp(0, 1),
                torch.sin(self.prev_off),
                torch.cos(self.prev_off),
            ],
            -1,
        )
        # layout (keep in sync with bot.js): 9 sector blocks of K, then scalars
        out = torch.cat([f_near, f_far, f_head, f_threat, f_big, food_n, food_f, f_wall, f_own, scal], -1)
        return torch.cat([out, self.far_obs(pts, valid, sc)], -1) if self.obs_v2 else out

    def food_known(self, fx, fy):
        """food_vis window: food at (fx, fy) [E, N, ...] lies within food_vis map sectors of each snake's head sector."""
        sh = (self.E, self.N) + (1,) * (fx.dim() - 2)
        hcx, hcy = vis_cell(self.head[..., 0]).view(sh), vis_cell(self.head[..., 1]).view(sh)
        V = int(self.food_vis)
        return ((vis_cell(fx) - hcx).abs() <= V) & ((vis_cell(fy) - hcy).abs() <= V)

    # ---------- observation v2: far block ----------
    def far_obs(self, pts, valid, sc):
        """Far block [E, N, FAR_DIM] (layout and window rule: see FAR_* at the top; mirrored in bot.js buildObs).
        pts, valid = self.points(); sc = self.sc_of(self.sct()). Exact over ALL snakes of the env (ArenaSim too: its
        neighbour lists are not used here). Known (me, other) pairs come from per-snake sector-occupancy integral images
        (one 7x7 box query per pair), then only known pairs' points are processed, far_chunk elements at a time; known
        food comes from a food grid of the map sectors themselves (7 contiguous row segments per snake). Memory:
        O(E N G^2 + E N^2 + far_chunk), G = 2 * (max |head sector| + VIS_SECTORS + 1) + 1."""
        E, N, P1, dev = self.E, self.N, pts.shape[2], self.dev
        hx, hy, ang, S = self.head[..., 0], self.head[..., 1], self.ang, self.S
        V = VIS_SECTORS
        hcx, hcy = vis_cell(hx), vis_cell(hy)  # our head's sector
        # sector grid [-lim, lim]^2: every window lies inside [-lim + 1, lim - 1], so clamping points / food onto the
        # border cells (+-lim) never puts them into a window
        lim = int(torch.maximum(hcx.abs().max(), hcy.abs().max())) + V + 1
        G = 2 * lim + 1

        # --- known snakes: count of each snake's points inside each window via integral images ---
        pcx = vis_cell(pts[..., 0]).clamp_(-lim, lim) + lim
        pcy = vis_cell(pts[..., 1]).clamp_(-lim, lim) + lim
        occ = torch.zeros(E * N, G * G, dtype=torch.int32, device=dev)
        occ.scatter_add_(1, (pcy * G + pcx).view(E * N, P1), valid.reshape(E * N, P1).int())
        G1 = G + 1
        I = torch.zeros(E * N, G1, G1, dtype=torch.int32, device=dev)
        I[:, 1:, 1:] = occ.view(E * N, G, G).cumsum(1, dtype=torch.int32).cumsum(2, dtype=torch.int32)
        del occ
        I = I.view(E, N, G1 * G1)
        x0, x1 = hcx - V + lim, hcx + V + lim + 1  # integral-image coordinates of our window (end exclusive)
        y0, y1 = hcy - V + lim, hcy + V + lim + 1

        def corner(yy, xx):  # -> [E, N(me), N(other)] = I[other, yy(me), xx(me)]
            return torch.gather(I, 2, (yy * G1 + xx)[:, None, :].expand(E, N, N)).transpose(1, 2)

        cnt = corner(y1, x1) - corner(y0, x1) - corner(y1, x0) + corner(y0, x0)
        del I
        known = (cnt > 0) & ~torch.eye(N, dtype=torch.bool, device=dev)[None]
        del cnt

        # --- known snakes' points: 16-sector body / mass / head / bigger blocks and 32-sector ring distances ---
        b16 = torch.full((E * N * FAR_K,), FAR_BIG, device=dev)  # min ds per 16-sector
        m16 = torch.zeros(E * N * FAR_K, device=dev)  # points with ds < R_VIS per 16-sector
        h16 = torch.zeros(E * N * FAR_K, device=dev)
        g16 = torch.zeros(E * N * FAR_K, device=dev)
        r32 = torch.full((E * N * K,), FAR_BIG, device=dev)  # min ds per 32-sector
        pe, pm, po = known.nonzero(as_tuple=True)
        # valid points are a prefix (k <= nval): sort the pairs by the other snake's point count and give every chunk
        # only the width of its longest snake (same result, far less work when most snakes are short)
        npt, srt = valid.sum(-1)[pe, po].sort(descending=True)
        pe, pm, po, npt = pe[srt], pm[srt], po[srt], npt.tolist()
        i = 0
        while i < len(npt):
            L = npt[i]
            j = min(len(npt), i + max(1, self.far_chunk // L))
            e_, m_, o_ = pe[i:j], pm[i:j], po[i:j]
            i = j
            me = e_ * N + m_
            p = pts[e_, o_, :L]  # c, L, 2
            dx = p[..., 0] - hx[e_, m_, None]
            dy = p[..., 1] - hy[e_, m_, None]
            d = torch.sqrt(dx * dx + dy * dy)
            ds = torch.where(valid[e_, o_, :L], (d - 14.5 * sc[e_, o_, None]).clamp(min=0), FAR_BIG)
            rel = torch.atan2(dy, dx) - ang[e_, m_, None]
            i16 = me[:, None] * FAR_K + sector_from_rel(rel, FAR_K)
            b16.scatter_reduce_(0, i16.view(-1), ds.view(-1), "amin")
            m16.scatter_add_(0, i16.view(-1), (ds < R_VIS).float().view(-1))
            r32.scatter_reduce_(0, (me[:, None] * K + sector_from_rel(rel, K)).view(-1), ds.view(-1), "amin")
            hp = (1 - d[:, 0] / R_VIS).clamp(0, 1)  # k = 0: their head
            h16.scatter_reduce_(0, i16[:, 0], hp, "amax")
            g16.scatter_reduce_(0, i16[:, 0], hp * torch.sigmoid(torch.log(S[e_, o_] / S[e_, m_])), "amax")
        vbody = (1 - b16.view(E, N, FAR_K) / R_VIS).clamp(0, 1)  # = max over points of clamp(1 - ds / R_VIS)
        vmass = (torch.log1p(m16.view(E, N, FAR_K)) / 6).clamp(max=1)
        vfood = self.far_food(hcx, hcy, lim, G)

        # --- wall along the 16 sector-centre rays ---
        ra = ang[..., None] + torch.arange(FAR_K, device=dev) * (2 * math.pi / FAR_K)
        ux, uy = ra.cos(), ra.sin()
        pu = hx[..., None] * ux + hy[..., None] * uy
        pp = (hx * hx + hy * hy)[..., None]
        t = -pu + torch.sqrt((pu * pu - (pp - self.Rv[:, None, None] ** 2)).clamp(min=0))
        vwall = (1 - t / R_VIS).clamp(0, 1)

        # --- ring and crowd scalars ---
        r32 = r32.view(E, N, K)
        cov = [(r32 < r).float().mean(-1) for r in RING_R]
        gap = [max_free_run(r32 < r) / K for r in GAP_R]
        kf = known.float()
        crowd = [(kf.sum(-1) / CROWD_N).clamp(max=1), (torch.log1p((kf * S[:, None, :]).sum(-1) / S) / 5).clamp(max=1)]
        if self.far_debug:
            self.far_info["known"] = known
        return torch.cat([vbody, h16.view(E, N, FAR_K), g16.view(E, N, FAR_K), vmass, vfood, vwall,
                          torch.stack(cov + gap + crowd, -1)], -1)

    def far_food(self, hcx, hcy, lim, G):
        """vfood [E, N, FAR_K]: food sorted into the G x G map-sector grid; a snake's window is 7 row segments of 7
        contiguous cells each, so its known food are 7 contiguous runs of the sorted order. (snake, food) pairs are
        expanded only for those runs (exact, no per-cell cap), in chunks of <= far_chunk pairs."""
        E, N, F, dev = self.E, self.N, self.F, self.dev
        V = VIS_SECTORS if self.food_vis is None else min(int(self.food_vis), VIS_SECTORS)  # lim / G fit VIS_SECTORS
        W = 2 * V + 1
        fcx = vis_cell(self.food_pos[..., 0]).clamp_(-lim, lim) + lim
        fcy = vis_cell(self.food_pos[..., 1]).clamp_(-lim, lim) + lim
        cid = torch.where(self.food_val > 0, fcy * G + fcx, torch.full_like(fcx, G * G))  # empty slots: past the grid
        order = cid.argsort(dim=1).view(-1)  # per env, local food indices sorted by cell
        counts = torch.zeros(E, G * G + 1, dtype=torch.long, device=dev).scatter_add_(1, cid, torch.ones_like(cid))
        start = counts.cumsum(1) - counts
        rows = hcy[..., None] + torch.arange(-V, V + 1, device=dev) + lim  # E, N, W
        c0 = (rows * G + (hcx - V + lim)[..., None]).view(E, N * W)  # first cell of each window row
        s0 = start.gather(1, c0)
        seg_n = (start.gather(1, c0 + 2 * V) + counts.gather(1, c0 + 2 * V) - s0).view(-1)  # E*N*W
        seg_s = (s0 + torch.arange(E, device=dev)[:, None] * F).view(-1)  # position in the flat sorted order
        per = seg_n.view(E * N, W).sum(1).cumsum(0).tolist()
        acc = torch.zeros(E * N * FAR_K, device=dev)
        hxf, hyf, angf = self.head[..., 0].reshape(-1), self.head[..., 1].reshape(-1), self.ang.reshape(-1)
        fpos, fval = self.food_pos.view(-1, 2), self.food_val.view(-1)
        dbg = []
        a = 0
        while a < E * N:
            base = per[a - 1] if a else 0
            b = max(a + 1, bisect.bisect_right(per, base + self.far_chunk, lo=a))  # snakes [a, b): <= far_chunk pairs
            T = per[b - 1] - base
            if T:
                ln = seg_n[a * W : b * W]
                sid = torch.repeat_interleave(torch.arange(a * W, b * W, device=dev), ln, output_size=T)
                first = ln.cumsum(0) - ln
                pos = torch.arange(T, device=dev) - first[sid - a * W] + seg_s[sid]
                snake = sid // W
                fi = order[pos] + (snake // N) * F  # global food index e * F + f
                fp = fpos[fi]
                dx, dy = fp[:, 0] - hxf[snake], fp[:, 1] - hyf[snake]
                fd = torch.sqrt(dx * dx + dy * dy)
                val = torch.where((fd >= R_FAR) & (fd < R_VIS), fval[fi] * (1 - fd / R_VIS), 0.0)
                acc.scatter_add_(0, snake * FAR_K + sector_of(dx, dy, angf[snake], FAR_K), val)
                if self.far_debug:
                    dbg.append((snake, fi))
            a = b
        if self.far_debug:
            self.far_info = {"food_snake": torch.cat([s for s, _ in dbg]) if dbg else torch.zeros(0, dtype=torch.long),
                             "food_idx": torch.cat([f for _, f in dbg]) if dbg else torch.zeros(0, dtype=torch.long)}
        return torch.log1p(acc.view(E, N, FAR_K) / 20)


def heuristic_action(obs, gen=None):
    """Simple food-seeking / danger-avoiding bot from the same features. obs [...,OBS_DIM]."""
    f = obs[..., : 9 * K].view(*obs.shape[:-1], 9, K)
    near, far, head, threat, big, fn, ff, wall, own = f.unbind(-2)
    danger = 5 * near + 1.5 * far + 3 * threat + 5 * wall
    danger = torch.maximum(danger, torch.maximum(danger.roll(1, -1), danger.roll(-1, -1)))
    kang = torch.arange(K, device=obs.device) * (2 * math.pi / K)
    kang = torch.remainder(kang + math.pi, 2 * math.pi) - math.pi
    score = 2 * fn + ff - danger + 0.4 * torch.cos(kang)
    best = score.argmax(-1)
    tgt = kang[best]
    acts = torch.tensor(ACT_OFFSETS, device=obs.device)
    steer = (wrap(tgt[..., None] - acts)).abs().argmin(-1)
    rnd = torch.rand(steer.shape, device=obs.device, generator=gen) < 0.08
    steer = torch.where(rnd, torch.randint(0, N_STEER, steer.shape, device=obs.device, generator=gen), steer)
    boost = torch.rand(steer.shape, device=obs.device, generator=gen) < 0.03
    return steer, boost


def cutter_action(sim, sl, obs, gen=None):
    """Aggressive scripted bot: race to a point ahead of the nearest enemy head and boost across it.
    Falls back to the heuristic bot when nobody is close. sl: slice of snake slots to control."""
    hs, hb = heuristic_action(obs[:, sl], gen)
    head, ang = sim.head, sim.ang
    me = head[:, sl]  # E,C,2
    d = (me[:, :, None] - head[:, None]).norm(dim=-1)  # E,C,N
    idx = torch.arange(sim.N, device=head.device)[sl]
    d[:, torch.arange(idx.numel()), idx] = 1e9
    d = torch.where(sim.S[:, None, :] > sim.S[:, sl, None], d, torch.full_like(d, 1e9))  # only bigger targets
    tgt_i = d.argmin(-1)  # E,C
    dist_t = d.gather(2, tgt_i[..., None])[..., 0]
    th = torch.gather(head, 1, tgt_i[..., None].expand(-1, -1, 2))
    ta = torch.gather(ang, 1, tgt_i)
    lead = (dist_t * 0.6).clamp(150, 500)
    aim = th + torch.stack([ta.cos(), ta.sin()], -1) * lead[..., None]
    v = aim - me
    want = torch.atan2(v[..., 1], v[..., 0]) - ang[:, sl]
    acts = torch.tensor(ACT_OFFSETS, device=head.device)
    steer = wrap(want[..., None] - acts).abs().argmin(-1)
    engage = (dist_t < 900) & (sim.S[:, sl] > 25)
    danger = obs[:, sl, 0:K].amax(-1) > 0.75  # body very close: let the heuristic dodge
    use = engage & ~danger
    steer = torch.where(use, steer, hs)
    boost = torch.where(use, dist_t < 600, hb)
    return steer, boost


def encircler_action(sim, sl, obs, gen=None, boost_p=1.0, boost_d=900, lead_t=0.8, ang_off=1.4, shrink=0.6, rmin=130, rmax=400):
    """Scripted trapper: spiral around the nearest snake it can wrap (up to 2x its own size, like real players who
    circle bigger snakes), tightening the ring; the ring radius is capped so its own body can close it.
    Slots alternate clockwise / counter-clockwise. Falls back to the heuristic bot when there is no target."""
    hs, hb = heuristic_action(obs[:, sl], gen)
    if getattr(sim, "enc_boost_p", None) is not None:
        boost_p = sim.enc_boost_p
    head, ang, S = sim.head, sim.ang, sim.S
    me = head[:, sl]
    C = me.shape[1]
    d = (me[:, :, None] - head[:, None]).norm(dim=-1)  # E,C,N
    idx = torch.arange(sim.N, device=head.device)[sl]
    wrappable = S[:, None, :] < 2.0 * S[:, sl, None]
    d = torch.where(wrappable, d, torch.full_like(d, 1e9))
    body_len = sim.sct()[:, sl].float() * SEG  # own body length (px)
    rmax_eff = torch.minimum(torch.full_like(body_len, float(rmax)), 0.85 * body_len / (2 * math.pi)).clamp(min=float(rmin) * 0.6)
    d[:, torch.arange(C), idx] = 1e9
    if getattr(sim, "enc_target", "nearest") == "biggest":  # hunters go for the most mass they can wrap within reach,
        prey = (d < 1500) & ~sim.big_slots[None, None, :]  # never another hunter (big slot)
        ti = torch.where(prey, S[:, None, :].expand_as(d), torch.full_like(d, -1.0)).argmax(-1)
        d = torch.where(prey, d, torch.full_like(d, 1e9))
    else:
        ti = d.argmin(-1)
    dist = d.gather(2, ti[..., None])[..., 0]
    th = torch.gather(head, 1, ti[..., None].expand(-1, -1, 2))
    if lead_t:
        ta = torch.gather(ang, 1, ti); tsp = torch.gather(sim.sp, 1, ti) * SPEED_MUL * lead_t
        th = th + torch.stack([ta.cos(), ta.sin()], -1) * tsp[..., None]
    rel = me - th
    theta = torch.atan2(rel[..., 1], rel[..., 0])
    sign = torch.where(torch.arange(C, device=head.device) % 2 == 0, 1.0, -1.0)[None]
    rr = torch.minimum((dist * shrink).clamp(min=rmin), rmax_eff)
    aim = th + torch.stack([torch.cos(theta + sign * ang_off), torch.sin(theta + sign * ang_off)], -1) * rr[..., None]
    v = aim - me
    want = torch.atan2(v[..., 1], v[..., 0]) - ang[:, sl]
    acts = torch.tensor(ACT_OFFSETS, device=head.device)
    steer = wrap(want[..., None] - acts).abs().argmin(-1)
    front = torch.cat([obs[:, sl, 0:3], obs[:, sl, K - 2:K]], -1).amax(-1)  # body-near, sectors -2..+2
    use = (dist < 1500) & (front < 0.85)
    steer = torch.where(use, steer, hs)
    boost = torch.where(use, (dist < boost_d) & (torch.rand(dist.shape, device=head.device, generator=gen) < boost_p), hb)
    return steer, boost


def encircle_offsets(sim, return_target=False):
    """ENCIRCLE macro (steer index MACRO_ENCIRCLE): heading offset for every snake that spirals it around its best
    target, from the current sim state. Returns off [E,N] (rad, wrapped to [-pi, pi), relative to sim.ang; 0 where
    there is no target); with return_target also the target index ti [E,N] and has_target [E,N] bool.

    Per snake (me), exactly as encircle_offset_ref below and bot.js:
      target  = nearest other snake (head to head) with S_t < ENC_RATIO * S_me, only if that distance < ENC_REACH
      th      = target head + (cos, sin)(target ang) * target sp * SPEED_MUL * ENC_LEAD_T   (predicted head)
      sign    = +1 if cross(our heading, th - me) >= 0 else -1  (orbit the way the target already lies: target on
                the +angle side -> orbit towards +angle around it, so we never turn away from it to start circling)
      theta   = atan2(me - th);  rmax_eff = max(min(ENC_RMAX, ENC_BODY_FRAC * sct * SEG / 2pi), ENC_RMAX_MIN)
      rr      = min(max(ENC_SHRINK * dist, ENC_RMIN), rmax_eff)   (dist = current head distance)
      aim     = th + (cos, sin)(theta + sign * ENC_ANG_OFF) * rr
      off     = wrap(atan2(aim - me) - ang)
    Boosting is not part of the macro (the policy's boost head decides)."""
    head, ang, S = sim.head, sim.ang, sim.S
    N = S.shape[1]
    hx, hy = head[..., 0], head[..., 1]
    dx = hx[:, None, :] - hx[:, :, None]  # E, N(me), N(other): other - me
    dy = hy[:, None, :] - hy[:, :, None]
    d = torch.sqrt(dx * dx + dy * dy)
    cand = (S[:, None, :] < ENC_RATIO * S[:, :, None]) & ~torch.eye(N, dtype=torch.bool, device=head.device)[None]
    d = torch.where(cand, d, torch.full_like(d, 1e9))
    dist, ti = d.min(-1)  # E,N
    has = dist < ENC_REACH
    tx, ty = torch.gather(hx, 1, ti), torch.gather(hy, 1, ti)
    ta = torch.gather(ang, 1, ti)
    lead = torch.gather(sim.sp, 1, ti) * (SPEED_MUL * ENC_LEAD_T)
    tx, ty = tx + torch.cos(ta) * lead, ty + torch.sin(ta) * lead
    rx, ry = hx - tx, hy - ty  # predicted target -> me
    cross = torch.cos(ang) * (-ry) - torch.sin(ang) * (-rx)  # heading x (th - me)
    sign = torch.where(cross >= 0, torch.ones_like(cross), -torch.ones_like(cross))
    theta = torch.atan2(ry, rx)
    body_len = sim.sct().float() * SEG
    rmax_eff = torch.clamp(torch.clamp(ENC_BODY_FRAC * body_len / (2 * math.pi), max=ENC_RMAX), min=ENC_RMAX_MIN)
    rr = torch.minimum(torch.clamp(dist * ENC_SHRINK, min=ENC_RMIN), rmax_eff)
    a = theta + sign * ENC_ANG_OFF
    ax, ay = tx + torch.cos(a) * rr, ty + torch.sin(a) * rr
    off = wrap(torch.atan2(ay - hy, ax - hx) - ang)
    off = torch.where(has, off, torch.zeros_like(off))
    return (off, ti, has) if return_target else off


def encircle_offset_ref(i, head, ang, S, sp, sct):
    """Pure-python reference of encircle_offsets for snake i (the spec bot.js ports). head: list of (x, y); ang, S,
    sp: lists of floats (sp in sim units, px/s = sp * SPEED_MUL); sct: list of ints. Returns (offset, target or -1)."""
    best, dist = -1, 1e9
    for j in range(len(head)):
        if j == i or not S[j] < ENC_RATIO * S[i]:
            continue
        d = math.sqrt((head[j][0] - head[i][0]) ** 2 + (head[j][1] - head[i][1]) ** 2)
        if d < dist:
            best, dist = j, d
    if best < 0 or not dist < ENC_REACH:
        return 0.0, -1
    lead = sp[best] * SPEED_MUL * ENC_LEAD_T
    tx, ty = head[best][0] + math.cos(ang[best]) * lead, head[best][1] + math.sin(ang[best]) * lead
    mx, my = head[i]
    cross = math.cos(ang[i]) * (ty - my) - math.sin(ang[i]) * (tx - mx)
    sign = 1.0 if cross >= 0 else -1.0
    theta = math.atan2(my - ty, mx - tx)
    rmax_eff = max(min(ENC_RMAX, ENC_BODY_FRAC * sct[i] * SEG / (2 * math.pi)), ENC_RMAX_MIN)
    rr = min(max(dist * ENC_SHRINK, ENC_RMIN), rmax_eff)
    a = theta + sign * ENC_ANG_OFF
    ax, ay = tx + math.cos(a) * rr, ty + math.sin(a) * rr
    off = (math.atan2(ay - my, ax - mx) - ang[i] + math.pi) % (2 * math.pi) - math.pi
    return off, best
