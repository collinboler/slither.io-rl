"""Deploy-time safety shield, sim side (vectorized torch, SlitherSim and ArenaSim).

extension/bot.js implements the same contract for the real game (keep them in sync; tests/parity.mjs compares the two on
states written by tests/dump_state.py). After the policy picks (a*, b*), a short kinematic lookahead vetoes a choice that
would collide and picks the most-preferred safe alternative:

  cfg        {"horizon": seconds (default 0.6), "margin": px (default 6)}; missing / invalid fields take the defaults.
             H = round(horizon / DT) steps (Python round), at most SHIELD_MAX_H.
  candidates every steering index a (ACT_OFFSETS[a], or for MACRO_ENCIRCLE the encircle offset at the current state)
             x boost b in {0, 1}; b = 1 only if our S > MIN_BOOST_S, else (a, 1) rolls out exactly like (a, 0).
  rollout    our head, target heading tgt = ang + off(a) held fixed, k = 1..H of exactly the sim.step kinematics (no
             action delay; sc / scang of our current sct held fixed):
               tsp = BOOST_SP if b else 5.39 + 0.4 sc;  sp += clamp(tsp - sp, +-SP_ACC DT)
               mt = TURN_MUL scang min(sp / 4.8, 1) DT;  ang += clamp(wrap(tgt - ang), +-mt)
               head += (cos ang, sin ang) sp SPEED_MUL DT
  obstacles  every other snake j the observation sees (SlitherSim: all; ArenaSim: its K nearest neighbours closer than
             NBR_MAX_DIST): its head + body points exactly as obs() uses them (static over the horizon), plus its head
             moving straight on, head_j + (cos ang_j, sin ang_j) sp_j SPEED_MUL DT k at step k. Hit radius
             thr_j = 14.5 sc_j + 8 sc_me (sim.collide) + margin. Wall: |head| > R (the sim's wall death, no margin).
  t(a, b)    first step k with a hit, H + 1 if none (safe).
  choice     (1) (a*, b*) if safe; (2) else (a*, 0) if b* = 1 and that is safe; (3) else the safe (a, 0) with the highest
             policy probability; (4) else the safe (a, 1) likewise; (5) else the candidate maximizing (t, probability),
             b = 0 on ties. Equal probabilities -> lowest index. Deterministic. Probabilities are compared as logits
             (softmax is monotone, so the order is the same and float32 softmax cannot create false ties).

Known seam: for an offset of +-pi (ACT_OFFSETS[15], rarely ENCIRCLE) wrap(tgt - ang) starts on the +-pi seam, so which
way the rollout turns depends on how ang + pi - ang rounds (float32 here and in sim.step, float64 in bot.js); those
candidates' t can differ between the two implementations (parity.mjs counts them apart).

Cost bound: per shielded snake only the `max_points` (512) static points with the smallest (distance - hit radius) to
our head are rolled against. That is exact whenever fewer than that many points are within reach (our head moves at
most H max(sp, BOOST_SP) SPEED_MUL DT px over the horizon); rows where it may not be are counted in stats['trunc'].
"""
import math
import torch

from sim import (DT, SPEED_MUL, TURN_MUL, BOOST_SP, SP_ACC, MIN_BOOST_S, N_STEER, MACRO_ENCIRCLE, wrap,
                 encircle_offsets)
from arena import NBR_MAX_DIST

SHIELD_DEFAULTS = {"horizon": 0.6, "margin": 6.0}
SHIELD_MAX_H = 100  # = bot.js SHIELD_MAX_H: 5 s of lookahead at most
MAX_POINTS = 512  # static obstacle points kept per shielded snake
CHUNK_ELEMS = 1 << 23  # rows per chunk are sized so one [rows, n_steer, 2, H, points] float tensor stays below this


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def shield_params(cfg):
    """cfg (dict, or None / True for the defaults) -> (H steps, margin px). Same rules as bot.js shieldParams():
    horizon must be finite and >= 0, margin finite, else the default; H = round(horizon / DT), at most SHIELD_MAX_H."""
    c = cfg if isinstance(cfg, dict) else {}
    horizon = c.get("horizon")
    horizon = float(horizon) if _finite(horizon) and horizon >= 0 else SHIELD_DEFAULTS["horizon"]
    margin = c.get("margin")
    margin = float(margin) if _finite(margin) else SHIELD_DEFAULTS["margin"]
    return min(int(round(horizon / DT)), SHIELD_MAX_H), margin


def _row_index(sim, rows):
    """rows: bool mask [E, N], a slice of snake slots (all envs), or (env_idx, snake_idx). -> (e, n) long [R], in
    row-major (env, snake) order: the order of logits[mask] / logits[:, slice].reshape(-1, n_steer)."""
    dev = sim.head.device
    if isinstance(rows, slice):
        n = torch.arange(sim.N, device=dev)[rows]
        e = torch.arange(sim.E, device=dev).repeat_interleave(n.numel())
        return e, n.repeat(sim.E)
    if isinstance(rows, torch.Tensor) and rows.dtype == torch.bool:
        e, n = rows.nonzero(as_tuple=True)
        return e, n
    e, n = rows
    return torch.as_tensor(e, dtype=torch.long, device=dev), torch.as_tensor(n, dtype=torch.long, device=dev)


def _first_max(vals, ok):
    """Over the last dim: index of the first maximum of vals among entries where ok, and whether any is ok."""
    n = vals.shape[-1]
    v = torch.where(ok, vals, torch.full_like(vals, -math.inf))
    m = v.amax(-1, keepdim=True)
    idx = torch.arange(n, device=vals.device).expand_as(ok)
    first = torch.where(ok & (v == m), idx, torch.full_like(idx, n)).amin(-1)
    return first.clamp(max=n - 1), ok.any(-1)


def _offsets(sim, e, n, n_steer):
    """Heading offsets [R, n_steer] of every steering index, as sim.step would realize them now."""
    if n_steer > MACRO_ENCIRCLE + 1:
        raise ValueError(f"shield: {n_steer} steering logits, only {N_STEER} offsets + the ENCIRCLE macro exist")
    off = sim.act_off[: min(n_steer, N_STEER)][None].expand(e.numel(), -1)
    if n_steer > N_STEER:
        off = torch.cat([off, encircle_offsets(sim)[e, n][:, None]], 1)
    return off


def _rollout(head0, ang0, sp0, sc, can_boost, off, H):
    """Our head for every candidate: X, Y [R, n_steer, 2 (boost), H] (step k = 1..H at index k - 1)."""
    R, nS = off.shape
    nsp = 5.39 + 0.4 * sc
    tsp = torch.stack([nsp, torch.where(can_boost, torch.full_like(nsp, BOOST_SP), nsp)], -1)  # R,2
    scang = (0.13 + 0.87 * ((7 - sc) / 6) ** 2)[:, None]
    tgt = (ang0[:, None] + off)[:, :, None]  # R,nS,1 (absolute target heading, held fixed)
    ang = ang0[:, None, None].expand(R, nS, 2)
    sp = sp0[:, None].expand(R, 2)
    x = head0[:, 0, None, None].expand(R, nS, 2)
    y = head0[:, 1, None, None].expand(R, nS, 2)
    X = head0.new_empty(R, nS, 2, H)
    Y = head0.new_empty(R, nS, 2, H)
    acc = SP_ACC * DT
    for k in range(H):  # = SlitherSim.step kinematics
        sp = sp + (tsp - sp).clamp(-acc, acc)
        mt = (TURN_MUL * scang * torch.clamp(sp / 4.8, max=1.0) * DT)[:, None, :]  # R,1,2
        ang = ang + torch.maximum(torch.minimum(wrap(tgt - ang), mt), -mt)
        v = (sp * SPEED_MUL * DT)[:, None, :]
        x = x + torch.cos(ang) * v
        y = y + torch.sin(ang) * v
        X[..., k] = x
        Y[..., k] = y
    return X, Y


@torch.no_grad()
def shield_table(sim, rows, n_steer, cfg=None, max_points=MAX_POINTS, stats=None):
    """t(a, b) for the snakes in rows (see the module doc): long [R, n_steer, 2], H + 1 = safe. Also returns H.
    Reads the sim state only (call it after sim.obs() of this step, before sim.step); never touches its RNG.
    max_points=None rolls against every static point (exact; only for small sims)."""
    H, margin = shield_params(cfg)
    e, n = _row_index(sim, rows)
    R, dev = e.numel(), sim.head.device
    if H == 0 or R == 0:
        return torch.full((R, n_steer, 2), H + 1, dtype=torch.long, device=dev), H

    sc_all = sim.sc_of(sim.sct())
    sc = sc_all[e, n]
    head0 = sim.head[e, n]
    sp0 = sim.sp[e, n]
    off = _offsets(sim, e, n, n_steer)
    X, Y = _rollout(head0, sim.ang[e, n], sp0, sc, sim.S[e, n] > MIN_BOOST_S, off, H)

    # obstacle snakes: the ones the observation sees
    pts, valid = sim.points()
    if getattr(sim, "Kn", None) is not None:  # ArenaSim: neighbour lists, as obs() / collide() use them
        if sim.nbr is None:
            sim.update_nbrs(pts, valid)
        J = sim.nbr[e, n]  # R,Kn
        okj = sim.nbr_d[e, n] < NBR_MAX_DIST
    else:  # SlitherSim: every other snake
        J = torch.arange(sim.N, device=dev).expand(R, sim.N)
        okj = J != n[:, None]
    eJ = e[:, None]
    lim = 14.5 * sc_all[eJ, J] + 8 * sc[:, None] + margin  # R,Kj: hit distance (sim.collide radius + margin)
    # our head moves at most `reach` px; a point with slack = distance - lim >= reach can never be hit (+1 px of slop)
    reach = H * torch.clamp(sp0, min=BOOST_SP) * SPEED_MUL * DT + 1.0

    # moving heads: head_j + (cos, sin)(ang_j) sp_j SPEED_MUL DT k
    hj = sim.head[eJ, J]
    vj = sim.sp[eJ, J] * SPEED_MUL * DT
    aj = sim.ang[eJ, J]
    kk = torch.arange(1, H + 1, device=dev, dtype=X.dtype)
    phx = (hj[..., 0, None] + (torch.cos(aj) * vj)[..., None] * kk).transpose(1, 2)  # R,H,Kj
    phy = (hj[..., 1, None] + (torch.sin(aj) * vj)[..., None] * kk).transpose(1, 2)

    hit = torch.sqrt(X * X + Y * Y) > sim.Rv[e][:, None, None, None]  # wall, R,nS,2,H
    Kj, P1 = J.shape[1], pts.shape[2]
    Q = Kj * P1
    M = Q if max_points is None else min(Q, max_points)
    Rc = max(1, CHUNK_ELEMS // max(n_steer * 2 * H * max(M, Kj), 4 * Q))
    parts = []
    for r0 in range(0, R, Rc):  # row chunks bound the memory of the point gather and the distance tensors
        s = slice(r0, r0 + Rc)
        r = min(R, r0 + Rc) - r0
        # static points: head + body of each obstacle snake, the obs point set (static over the horizon)
        spt = pts[eJ[s], J[s]].reshape(r, Q, 2)
        sval = (valid[eJ[s], J[s]] & okj[s, :, None]).reshape(r, Q)
        slim = lim[s, :, None].expand(-1, -1, P1).reshape(r, Q)
        px, py = spt[..., 0], spt[..., 1]
        ddx, ddy = px - head0[s, 0, None], py - head0[s, 1, None]
        slack = torch.where(sval, torch.sqrt(ddx * ddx + ddy * ddy) - slim, torch.full_like(slim, math.inf))
        if M < Q:  # keep the M points with the smallest slack
            slack, idx = slack.topk(M, dim=1, largest=False)  # ascending
            px, py, slim = px.gather(1, idx), py.gather(1, idx), slim.gather(1, idx)
            if stats is not None:
                _acc(stats, "trunc", (slack[:, -1] < reach[s]).sum())
        pval = slack < reach[s, None]
        Xs, Ys = X[s][..., None], Y[s][..., None]  # r,nS,2,H,1
        dx = Xs - px[:, None, None, None, :]
        dy = Ys - py[:, None, None, None, :]
        hs = ((torch.sqrt(dx * dx + dy * dy) < slim[:, None, None, None, :]) & pval[:, None, None, None, :]).any(-1)
        del dx, dy
        dx = Xs - phx[s][:, None, None]  # r,nS,2,H,Kj
        dy = Ys - phy[s][:, None, None]
        hh = ((torch.sqrt(dx * dx + dy * dy) < lim[s][:, None, None, None, :]) & okj[s][:, None, None, None, :]).any(-1)
        parts.append(hs | hh)
    hit = hit | torch.cat(parts, 0)
    t = torch.where(hit, kk.long(), torch.full_like(kk.long(), H + 1)).amin(-1)  # R,nS,2
    return t, H


def shield_select(t, H, steer_logits, a_star, b_star):
    """Selection rules (1)-(5) of the module doc. t [R, nS, 2] long, steer_logits [R, nS], a_star [R] long, b_star [R]
    bool -> steer [R] long, boost [R] bool, rule [R] long (1..5: which rule decided)."""
    R, nS, _ = t.shape
    ar = torch.arange(R, device=t.device)
    safe = t > H
    keep = safe[ar, a_star, b_star.long()]
    unboost = b_star & safe[ar, a_star, 0]
    a0, any0 = _first_max(steer_logits, safe[:, :, 0])
    a1, any1 = _first_max(steer_logits, safe[:, :, 1])
    # (5) nothing safe: latest hit, then highest probability, then b = 0, then lowest index
    ls2 = steer_logits[:, :, None].expand(R, nS, 2)
    late = t == t.flatten(1).amax(-1)[:, None, None]
    lmax = torch.where(late, ls2, torch.full_like(ls2, -math.inf)).flatten(1).amax(-1)
    best = late & (ls2 == lmax[:, None, None])
    a5_0, has0 = _first_max(torch.zeros_like(steer_logits), best[:, :, 0])
    a5_1, _ = _first_max(torch.zeros_like(steer_logits), best[:, :, 1])
    steer, boost, rule = torch.where(has0, a5_0, a5_1), ~has0, torch.full_like(a_star, 5)
    for cond, a, b, r in ((any1, a1, True, 4), (any0, a0, False, 3), (unboost, a_star, False, 2), (keep, a_star, None, 1)):
        steer = torch.where(cond, a, steer)
        boost = torch.where(cond, b_star if b is None else torch.full_like(boost, b), boost)
        rule = torch.where(cond, torch.full_like(rule, r), rule)
    return steer, boost, rule


def _acc(stats, key, v):
    stats[key] = stats[key] + v if key in stats else v


def policy_choice(steer_logits, boost_logits, greedy=True, boost_threshold=0.5, gen=None):
    """(a*, b*) the way the screen / bot.js act: greedy = argmax steer and P(boost) > boost_threshold (as a logit
    comparison: for 0.5 exactly boost_logits.argmax(-1).bool()); else both sampled (gen: torch.Generator)."""
    if greedy:
        a = steer_logits.argmax(-1)
        if boost_threshold <= 0:
            thr = -math.inf
        elif boost_threshold >= 1:
            thr = math.inf
        else:
            thr = math.log(boost_threshold / (1 - boost_threshold))
        b = (boost_logits[..., 1] - boost_logits[..., 0]) > thr
        return a, b
    a = torch.multinomial(torch.softmax(steer_logits.float(), -1).reshape(-1, steer_logits.shape[-1]), 1, generator=gen)
    b = torch.multinomial(torch.softmax(boost_logits.float(), -1).reshape(-1, 2), 1, generator=gen)
    return a.view(steer_logits.shape[:-1]), b.view(boost_logits.shape[:-1]) == 1


@torch.no_grad()
def shield_choose(sim, rows, steer_logits, boost_logits, cfg=None, greedy=True, boost_threshold=0.5, gen=None,
                  max_points=MAX_POINTS, stats=None):
    """Shielded actions for the snakes in rows (bool mask [E, N], a slice of snake slots in every env, or (env_idx,
    snake_idx) tensors). steer_logits [..., n_steer] / boost_logits [..., 2] must flatten (row-major) to the rows in
    the same order, e.g. the actor's output on obs[:, slice] or obs[mask]. The policy's own choice (a*, b*) is made
    inside (policy_choice: greedy like bot.js, or sampled with gen).
    Returns steer_idx [R] long, boost [R] bool, overridden [R] bool, t [R, n_steer, 2] long (H + 1 = safe).
    stats (optional dict) accumulates on-device counts: rows, override, rule1..rule5, trunc."""
    nS = steer_logits.shape[-1]
    ls = steer_logits.reshape(-1, nS)
    lb = boost_logits.reshape(-1, 2)
    a_star, b_star = policy_choice(ls, lb, greedy, boost_threshold, gen)
    t, H = shield_table(sim, rows, nS, cfg, max_points, stats)
    if t.shape[0] != ls.shape[0]:
        raise ValueError(f"shield: {t.shape[0]} rows but {ls.shape[0]} rows of logits")
    steer, boost, rule = shield_select(t, H, ls.float(), a_star, b_star)
    over = (steer != a_star) | (boost != b_star)
    if stats is not None:
        _acc(stats, "rows", rule.numel())
        _acc(stats, "override", over.sum())
        for r in range(1, 6):
            _acc(stats, f"rule{r}", (rule == r).sum())
    return steer, boost, over, t
