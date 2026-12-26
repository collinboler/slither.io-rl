"""Loads recorded real game states (runs/death_scenes/*.json.gz, written by real_eval.py) and rebuilds them in the simulator.

A scene holds the last 20 s of a life, one frame every 500 ms: every snake near our head with its body points, the food, and our action."""
import gzip, json, math, os, sys, time
from collections import defaultdict, deque

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from sim import (SlitherSim, sector_of, sector_from_rel, vis_cell, max_free_run, encircle_offsets, heuristic_action,
    cutter_action, encircler_action, wrap, steady_offsets, DT, SPEED_MUL, BOOST_SP, SP_ACC, MIN_BOOST_S, MSCPS, MSL,
    START_S, DELAY_P, VALUE_C, K, R_NEAR, R_FAR, R_OWN, R_FOOD_NEAR, OWN_SKIP, OBS_V1, FAR_K, R_VIS, VIS_SECTOR,
    VIS_SECTORS, RING_R, GAP_R, CROWD_N, FAR_BIG, N_STEER, MACRO_ENCIRCLE)
from ppo_model import load_actor, actor_input, in_dim_of  # noqa: E402

STEP_MS = DT * 1000.0  # 50 ms
SNAKE_R, FOOD_R = 3500.0, 3000.0  # recorder radii (bot.js SCENE_R / SCENE_FOOD_R)
FOOD_KNOWN = VIS_SECTORS - 1  # food missing from a frame is gone only within this many map sectors of our head's
# sector: the client knows food in the VIS_SECTORS window only (one sector of margin for sector add / remove lag)
ORB_SZ = 10.0  # sz >= 10: death orb (natural food <= 9.5, boost pellets <= 9.2)
EXTRAP = 5  # steps a replayed snake goes on straight after its last record before it is removed (250 ms)
PARK_S = 1e6  # score of parked (inactive) slots: never an ENCIRCLE target (S_t < 2 S_me fails)
MODE_OFF, MODE_KIN, MODE_HOLD, MODE_BC, MODE_CTL = 0, 1, 2, 3, 4
FID_MODES = ("path", "act", "kin")
DEFAULT_BC = os.path.join(HERE, "..", "runs", "bc_opponent_v3.pt")


def fnum(v, d=0.0):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return d
    return x if math.isfinite(x) else d


def finite_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ====================================================================================================== keyed random numbers
# Common random numbers: every random draw of a roll-out is a hash of (scene, rep, step, call, slot), so it is the same
# for every controller and does not depend on the other envs of the batch (which scenes / controllers share it, their
# order, how many die). A paired difference is then caused by the controllers alone. Integer ops stay below 2^62.
M31 = 0x7FFFFFFF


def _mix31(x):
    """31-bit integer mixer (xorshift-multiply); x: int in [0, 2^31) or a LongTensor of them."""
    x = x ^ (x >> 16)
    x = (x * 0x2C1B3C6D) & M31
    x = x ^ (x >> 15)
    x = (x * 0x297A2D39) & M31
    return x ^ (x >> 16)


def salt_of(*parts):
    """Non-negative ints -> one 31-bit salt."""
    h = 0x2545F491
    for q in parts:
        h = _mix31(h ^ (int(q) & M31))
    return h


def keyed_u(key, salt, n):
    """[B, n] uniforms in [0, 1) (multiples of 2^-24): a hash of (key [B] long in [0, 2^31), salt, column 0..n-1)."""
    base = _mix31(key ^ salt)
    col = _mix31((torch.arange(n, device=key.device) * 0x61C88647 + 0x3C6EF372) & M31)
    return (_mix31(base[:, None] ^ col[None]) >> 7).float() / float(1 << 24)


# ====================================================================================================== scene files
def load_scene(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def scene_files(specs):
    """Scene files of directories / files / globs, each file once (the same file reached twice, e.g. through a directory
    and an overlapping glob, would otherwise count as two scenes)."""
    out, seen = [], set()
    for s in specs:
        if os.path.isdir(s):
            got = sorted(os.path.join(s, f) for f in os.listdir(s) if f.endswith((".json.gz", ".json")))
        elif os.path.isfile(s):
            got = [s]
        else:
            import glob
            got = sorted(glob.glob(s))
        for f in got:
            rp = os.path.realpath(f)
            if rp not in seen:
                seen.add(rp)
                out.append(f)
    return out


def is_censored(sc):
    if sc.get("censored") is not None:
        return bool(sc["censored"])
    if sc.get("death") is False:
        return True
    return str(sc.get("label", "")).lower() in ("censor", "censored")


# ====================================================================================================== preprocessing
def rec_ok(s):
    """A usable snake record: a dict with a finite head (bot.js r1() writes null for a non-finite coordinate)."""
    return isinstance(s, dict) and finite_num(s.get("x")) and finite_num(s.get("y"))


def clean_pts(raw):
    """Flat body point list -> the points before the first non-finite / missing coordinate (bot.js r1() writes null for
    a non-finite one): every later step may assume finite numbers."""
    pts = []
    if not isinstance(raw, (list, tuple)):
        return pts
    for q in range(0, len(raw) - 1, 2):
        x, y = raw[q], raw[q + 1]
        if not (finite_num(x) and finite_num(y)):
            break
        pts += (x, y)
    return pts


def snake_state(s, grd):
    """One recorded snake (rec_ok) -> dict in sim coordinates (+ its sanitized flat pts list, client coordinates)."""
    pts = clean_pts(s.get("pts"))
    x, y = fnum(s.get("x")), fnum(s.get("y"))
    ang = fnum(s.get("ang"), float("nan"))
    if not math.isfinite(ang):  # no heading recorded: the direction from the newest body point to the head
        ang = math.atan2(y - pts[1], x - pts[0]) % (2 * math.pi) if pts else 0.0
    sct = fnum(s.get("sct"), 0)
    sc = fnum(s.get("sc"), 0) or min(6.0, 1 + (max(sct, 2) - 2) / 106)
    sp = fnum(s.get("sp"), 5.39 + 0.4 * sc)
    b = s.get("boost")
    return {"x": x - grd, "y": y - grd, "ang": ang, "wang": fnum(s.get("wang"), ang),
            "sp": sp, "sc": sc, "S": max(fnum(s.get("S"), START_S), 10.0),
            "boost": bool(b) if b is not None else sp > 5.39 + 0.4 * sc + 1.5, "pts": pts, "grd": grd}


def body_trail(st, P):
    """Trail points k = 1..P (newest first) [P, 2] float64 for a recorded snake: its points; slots beyond the recorded
    tail are stacked on the last recorded point (bot.js sees only the recorded points, min(sct, pts.length): no phantom
    tail; they spread along the body as the sim contracts it). No points at all: the sim's spawn shape behind the head."""
    grd = st["grd"]
    raw = st["pts"]
    n = min(len(raw) // 2, P)
    hx, hy, a = st["x"], st["y"], st["ang"]
    out = torch.empty(P, 2, dtype=torch.float64)
    if n:
        out[:n] = torch.tensor(raw[: 2 * n], dtype=torch.float64).view(n, 2) - grd
    if n < P:
        if n == 0:
            offs = steady_offsets(P).double()
            ux, uy = -math.cos(a), -math.sin(a)
            out[:, 0] = hx + (MSL / 2 + offs) * ux
            out[:, 1] = hy + (MSL / 2 + offs) * uy
            return out
        out[n:] = out[n - 1]
    return out


def _arc_param(n, va, vb):
    """Arc-length fraction at steps 0..n of a segment whose speed ramps linearly from va to vb."""
    va, vb = max(va, 0.1), max(vb, 0.1)
    u = torch.arange(n + 1, dtype=torch.float64) / n
    return (va * u + (vb - va) * u * u / 2) / ((va + vb) / 2)


def _along(poly, frac):
    """Points at arc-length fractions frac along the polyline poly [M, 2] -> pos [n, 2], direction angle [n]."""
    seg = poly[1:] - poly[:-1]
    sl = seg.norm(dim=-1)
    cum = torch.cat([torch.zeros(1, dtype=poly.dtype), sl.cumsum(0)])
    L = float(cum[-1])
    s = (frac * L).clamp(0, L)
    j = (torch.searchsorted(cum, s, right=True) - 1).clamp(0, len(sl) - 1)
    t = ((s - cum[j]) / sl[j].clamp(min=1e-9)).clamp(0, 1)[:, None]
    pos = poly[j] + t * seg[j]
    return pos, torch.atan2(seg[j, 1], seg[j, 0])


def seg_path(sa, sb, n, grd):
    """Head path for the n steps from record sa to record sb: positions [n + 1, 2], angles [n + 1] (float64).
    Body-guided polyline (head_a, the points of sb's body newer than head_a, head_b) when it explains the move, else a
    cubic Hermite curve from the recorded angles. Returns (pos, ang, used_body)."""
    xa, ya, xb, yb = sa["x"], sa["y"], sb["x"], sb["y"]
    chord = math.hypot(xb - xa, yb - ya)
    exp_len = 0.5 * (sa["sp"] + sb["sp"]) * SPEED_MUL * n * DT
    frac = _arc_param(n, sa["sp"], sb["sp"])
    raw = sb["pts"]
    m = min(len(raw) // 2, 40)
    if m and chord > 1e-3:
        bp = torch.tensor(raw[: 2 * m], dtype=torch.float64).view(m, 2) - grd
        d2 = ((bp[:, 0] - xa) ** 2 + (bp[:, 1] - ya) ** 2)
        k = int(d2.argmin())
        if float(d2[k]) <= 70.0 ** 2:
            ahead = (float(bp[k, 0]) - xa) * math.cos(sa["ang"]) + (float(bp[k, 1]) - ya) * math.sin(sa["ang"]) > 0
            last = k if ahead else k - 1
            mids = bp[: last + 1].flip(0) if last >= 0 else bp[:0]
            poly = torch.cat([torch.tensor([[xa, ya]], dtype=torch.float64), mids,
                              torch.tensor([[xb, yb]], dtype=torch.float64)])
            keep = torch.ones(len(poly), dtype=torch.bool)
            keep[1:] = (poly[1:] - poly[:-1]).norm(dim=-1) > 1e-6
            poly = poly[keep]
            if len(poly) >= 2:
                L = float((poly[1:] - poly[:-1]).norm(dim=-1).sum())
                if L <= max(1.6 * exp_len, chord * 1.05) + 60.0:
                    pos, ang = _along(poly, frac)
                    ang[0] = sa["ang"]
                    ang[-1] = sb["ang"]
                    return pos, ang, True
    # Hermite fallback: tangent length = arc length estimate (speed based, between the chord and 1.6 chords)
    L = min(max(exp_len, chord), 1.6 * chord) if chord > 1e-6 else 0.0
    a0, a1 = sa["ang"], sb["ang"]
    s = torch.arange(n + 1, dtype=torch.float64) / n
    h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    d00, d10, d01, d11 = 6 * s ** 2 - 6 * s, 3 * s ** 2 - 4 * s + 1, -6 * s ** 2 + 6 * s, 3 * s ** 2 - 2 * s
    m0 = (L * math.cos(a0), L * math.sin(a0))
    m1 = (L * math.cos(a1), L * math.sin(a1))
    px = h00 * xa + h10 * m0[0] + h01 * xb + h11 * m1[0]
    py = h00 * ya + h10 * m0[1] + h01 * yb + h11 * m1[1]
    dx = d00 * xa + d10 * m0[0] + d01 * xb + d11 * m1[0]
    dy = d00 * ya + d10 * m0[1] + d01 * yb + d11 * m1[1]
    ang = torch.atan2(dy, dx)
    bad = (dx * dx + dy * dy) < 1e-12
    if bool(bad.any()):
        lin = a0 + s * math.remainder(a1 - a0, 2 * math.pi)
        ang = torch.where(bad, lin, ang)
    ang[0], ang[-1] = a0, a1
    return torch.stack([px, py], -1), ang, False


def food_items(frames, grd):
    """Recorded food of the frames -> (items [(x, y, sz)] in sim coordinates, keyed by the rounded (x, y, sz); pres: per
    frame the set of item indices it holds, or None when the frame has no food list: unknown)."""
    keys, items, pres = {}, [], []
    for f in frames:
        fl = f.get("foods")
        if not isinstance(fl, list):
            pres.append(None)
            continue
        cur = set()
        for q in range(0, len(fl) - 2, 3):
            x, y, sz = fnum(fl[q], None), fnum(fl[q + 1], None), fnum(fl[q + 2], None)
            if x is None or y is None or not sz or sz <= 0:
                continue
            key = (round(x * 10), round(y * 10), round(sz * 100))
            idx = keys.get(key)
            if idx is None:
                idx = keys[key] = len(items)
                items.append((x - grd, y - grd, sz))
            cur.add(idx)
        pres.append(cur)
    return items, pres


def food_events(items, pres, steps, me_xy):
    """Food schedule [(step, item, +1 add / -1 remove)] of frames 0.. (steps[fi] = sim step of frame fi; me_xy[fi] =
    our recorded head (x, y, sc) there). An item is added at the first frame holding it (again after a removal). It is
    removed at the first frame that misses it while it lies within FOOD_KNOWN map sectors of our head's sector (the
    client only knows food in its VIS_SECTORS window; one sector of margin): eaten by someone, possibly while it was out
    of our window. Exception: when our recorded head passed next to it since the previous frame, the sim decides who
    eats it, and it is never removed by the record afterwards (the candidate may eat it, or come back for it)."""
    on = set()  # items in the sim's world, as far as the record goes
    ours = set()  # left to the sim for good
    fev = []
    cell = [(math.floor(x / VIS_SECTOR), math.floor(y / VIS_SECTOR)) for x, y, _ in items]
    for fi in range(len(pres)):
        if pres[fi] is None:
            continue
        for idx in sorted(pres[fi] - on):
            fev.append((steps[fi], idx, 1))
            on.add(idx)
        if not fi or fi not in me_xy:
            continue
        x1, y1, scm = me_xy[fi]
        x0, y0, _ = me_xy.get(fi - 1, me_xy[fi])
        vx, vy = x1 - x0, y1 - y0
        vv = vx * vx + vy * vy
        r_eat = 14.5 * scm + 25 + 60
        hcx, hcy = math.floor(x1 / VIS_SECTOR), math.floor(y1 / VIS_SECTOR)
        for idx in sorted(on - pres[fi] - ours):
            fx, fy, _ = items[idx]
            t_ = 0.0 if vv < 1e-9 else max(0.0, min(1.0, ((fx - x0) * vx + (fy - y0) * vy) / vv))
            if math.hypot(fx - x0 - t_ * vx, fy - y0 - t_ * vy) < r_eat:
                ours.add(idx)  # our recorded head was next to it: the sim decides who eats it
                continue
            cx, cy = cell[idx]
            if abs(cx - hcx) > FOOD_KNOWN or abs(cy - hcy) > FOOD_KNOWN:
                continue  # not in the part of the client's window we trust: unknown, still in the world
            fev.append((steps[fi], idx, -1))
            on.discard(idx)
    return fev


class Prep:
    """One scene, preprocessed for the sim (CPU tensors; see prep_scene)."""


def prep_scene(sc, name, lead_s, post_s, P, gap_ms):
    """Scene dict -> Prep or (None, reason). Frame times are quantized to the 50 ms step grid from k0."""
    grd = fnum(sc.get("grd"))
    R = fnum(sc.get("flux_grd")) or grd * 0.98
    t_end = fnum(sc.get("t_end_ms"), float("nan"))
    if not R > 0 or not math.isfinite(t_end):
        return None, "no flux_grd / grd or t_end_ms"
    fr = []
    for f in sc.get("frames") or []:  # usable frames, with only the usable snake records (finite heads)
        if not isinstance(f, dict) or not finite_num(f.get("t")):
            continue
        sn = [s for s in (f.get("snakes") or []) if rec_ok(s)]
        if sn:
            fr.append(dict(f, snakes=sn))
    fr.sort(key=lambda f: f["t"])
    fr = [f for f in fr if f["t"] <= t_end + 1.0]
    n_lag = sum(1 for f in fr if f.get("lag"))
    if n_lag:  # the client reported lagging: stale positions; keep only the first / last such frame of the scene
        fr = [f for q, f in enumerate(fr) if not f.get("lag") or q == 0 or q == len(fr) - 1]
    t_start = t_end - lead_s * 1000.0
    k0 = next((i for i, f in enumerate(fr) if f["t"] >= t_start - 1.0), None)
    if k0 is None:
        return None, "no frames"
    fr = fr[k0:]
    me_id = sc.get("me_id", fr[0].get("me_id"))
    if not any(s.get("id") == me_id for s in fr[0]["snakes"]):
        me_id = fr[0].get("me_id")
        if not any(s.get("id") == me_id for s in fr[0]["snakes"]):
            return None, "our snake missing from the first frame"
    t0 = fr[0]["t"]
    steps, frames = [], []
    for f in fr:
        i = int(round((f["t"] - t0) / STEP_MS))
        if steps and i <= steps[-1]:
            continue
        steps.append(i)
        frames.append(f)
    if len(frames) < 2:
        return None, "fewer than 2 frames"
    i_end = max(int(round((t_end - t0) / STEP_MS)), steps[-1])
    T = i_end + int(round(post_s * 1000.0 / STEP_MS))
    Tp = T + 2
    nF = len(frames)

    # slots: ours first, then first-appearance order
    ids, slot = [me_id], {me_id: 0}
    app = defaultdict(list)  # slot -> [(frame index, step, state)]
    for fi, (i, f) in enumerate(zip(steps, frames)):
        seen = set()
        for s in f["snakes"]:
            sid = s.get("id")
            if sid is None or sid in seen:
                continue
            seen.add(sid)
            if sid not in slot:
                slot[sid] = len(ids)
                ids.append(sid)
            app[slot[sid]].append((fi, i, snake_state(s, grd)))
    N = len(ids)
    p = Prep()
    p.name, p.N, p.T, p.i_end, p.R, p.grd, p.ids, p.steps, p.nF = name, N, T, i_end, R, grd, ids, steps, nF
    p.censored = is_censored(sc)
    p.n_lag = n_lag
    p.label, p.policy, p.ext = sc.get("label"), sc.get("policy"), sc.get("ext")
    p.lead_s = i_end * DT
    p.kin_pos = torch.zeros(N, Tp, 2, dtype=torch.float64)
    p.kin_ang = torch.zeros(N, Tp, dtype=torch.float64)
    p.kin_sp = torch.zeros(N, Tp)
    p.kin_S = torch.zeros(N, Tp)
    p.mode = torch.zeros(N, Tp, dtype=torch.int8)
    p.first = torch.full((N,), 1 << 30, dtype=torch.long)
    p.hold_ang = torch.zeros(N, dtype=torch.float64)
    p.hold_boost = torch.zeros(N, dtype=torch.bool)
    p.events = defaultdict(list)  # step -> [(slot, kind 'act' | 'snap', state)]
    gap_steps = int(round(gap_ms / STEP_MS))
    n_body = n_herm = 0
    for j in range(N):
        A = app[j]
        p.first[j] = A[0][1]
        def linked(qa, qb):  # consecutive records of one snake: close in time and reachable (ids can be reused)
            (_, ia, sa), (_, ib, sb) = A[qa], A[qb]
            reach = BOOST_SP * SPEED_MUL * (ib - ia) * DT * 1.3 + 100.0
            return ib - ia <= gap_steps and math.hypot(sb["x"] - sa["x"], sb["y"] - sa["y"]) <= reach

        for q, (fi, i, st) in enumerate(A):
            fresh = q == 0 or not linked(q - 1, q)
            p.events[i].append((j, "act" if fresh else "snap", st))
            p.kin_pos[j, i] = torch.tensor([st["x"], st["y"]], dtype=torch.float64)
            p.kin_ang[j, i], p.kin_sp[j, i], p.kin_S[j, i] = st["ang"], st["sp"], st["S"]
            nxt = A[q + 1] if q + 1 < len(A) else None
            if nxt is not None and linked(q, q + 1):
                fi2, i2, st2 = nxt
                n = i2 - i
                pos, ang, used = seg_path(st, st2, n, grd)
                n_body += used
                n_herm += not used
                p.kin_pos[j, i:i2 + 1] = pos
                p.kin_ang[j, i:i2 + 1] = ang
                u = torch.arange(n + 1, dtype=torch.float32) / n
                p.kin_sp[j, i:i2 + 1] = st["sp"] + (st2["sp"] - st["sp"]) * u
                p.kin_S[j, i:i2 + 1] = st["S"] + (st2["S"] - st["S"]) * u
                p.mode[j, i:i2] = MODE_KIN
            elif fi == nF - 1:  # last frame: the tail holds the last target heading / boost
                p.mode[j, i:] = MODE_HOLD
                p.hold_ang[j], p.hold_boost[j] = st["wang"], st["boost"]
            else:  # vanished (or a long gap): straight on for EXTRAP steps, then removed
                lim = (nxt[1] if nxt is not None else Tp) - i - 1
                n = max(0, min(EXTRAP, lim, Tp - 1 - i))
                if n:
                    k = torch.arange(n + 1, dtype=torch.float64)
                    v = st["sp"] * SPEED_MUL * DT
                    p.kin_pos[j, i:i + n + 1, 0] = st["x"] + math.cos(st["ang"]) * v * k
                    p.kin_pos[j, i:i + n + 1, 1] = st["y"] + math.sin(st["ang"]) * v * k
                    p.kin_ang[j, i:i + n + 1] = st["ang"]
                    p.kin_sp[j, i:i + n + 1] = st["sp"]
                    p.kin_S[j, i:i + n + 1] = st["S"]
                    p.mode[j, i:i + n] = MODE_KIN
    p.n_body, p.n_herm = n_body, n_herm
    me = app[0]
    p.i_last_me = me[-1][1]
    if p.mode[0, p.i_last_me] != MODE_HOLD:  # our snake vanished before the last frame (should not happen): hold anyway
        p.mode[0, p.i_last_me:] = MODE_HOLD
        p.hold_ang[0], p.hold_boost[0] = me[-1][2]["wang"], me[-1][2]["boost"]
    # our recorded actions held per step (fidelity 'act')
    p.act_off = torch.zeros(Tp)
    p.act_boost = torch.zeros(Tp, dtype=torch.bool)
    for fi, (i, f) in enumerate(zip(steps, frames)):
        a = f.get("act") if isinstance(f.get("act"), dict) else {}
        p.act_off[i:] = math.remainder(fnum(a.get("steer_off")), 2 * math.pi)
        p.act_boost[i:] = bool(a.get("boost"))
    la = frames[me[-1][0]].get("act")
    if isinstance(la, dict) and la.get("steer_off") is not None:  # our tail holds the last APPLIED action's heading
        p.hold_ang[0] = me[-1][2]["ang"] + fnum(la.get("steer_off"))
        p.hold_boost[0] = bool(la.get("boost"))
    # nearest body owner at the last frame (diagnostic: the likely killer)
    p.near_last, p.near_last_d = None, None
    mh = me[-1][2]
    best = 1e18
    for s in frames[-1]["snakes"]:
        if s.get("id") == me_id:
            continue
        st = snake_state(s, grd)
        pts = st["pts"]
        xs = [st["x"]] + [pts[q] - grd for q in range(0, len(pts) - 1, 2)]
        ys = [st["y"]] + [pts[q + 1] - grd for q in range(0, len(pts) - 1, 2)]
        d = min(math.hypot(x - mh["x"], y - mh["y"]) for x, y in zip(xs, ys)) - 14.5 * st["sc"]
        if d < best:
            best, p.near_last, p.near_last_d = d, s.get("id"), round(d, 1)

    me_xy = {fi: (st["x"], st["y"], st["sc"]) for fi, _, st in me}
    items, pres = food_items(frames, grd)
    fev = food_events(items, pres, steps, me_xy)
    orb = [it[2] >= ORB_SZ for it in items]
    nat_i, orb_i, sl = 0, 0, []
    for o in orb:
        sl.append(("o", orb_i) if o else ("n", nat_i))
        orb_i += o
        nat_i += not o
    p.n_nat, p.n_orb = nat_i, orb_i
    p.food_items = items
    p.food_slot = sl
    p.food_ev = fev
    return p, None


# ====================================================================================================== the sim
class SceneSim(SlitherSim):
    """SlitherSim for scene replay. Per snake: act (active mask: inactive = parked, invisible, inert), mode (MODE_*),
    pellet_ok (boosting drops pellets; replayed snakes' real pellets come from the record). off_override [E, N] (NaN =
    none) replaces the steering offset of step(). Food: F_nat = recorded natural food (never respawned), F_dead = Mo
    recorded orbs then a ring for the sim's own death drops, F_boost = sim boost pellets. Collisions are computed only
    for the pairs a scene needs: our snake (slot 0) vs every body, every head vs our body, and reactive snakes (MODE_BC)
    vs every body; replayed / holding snakes die only on our body.
    env_key [E] (run_batch: scene_key of each env's (scene, rep)) makes every random draw common across controllers
    (rand)."""

    def __init__(self, E, N, P, F_nat, F_orb, F_ring, F_boost, device, seed, obs_v2):
        self.Mo = int(F_orb)
        self.act = torch.zeros(E, N, dtype=torch.bool, device=device)
        self.mode = torch.zeros(E, N, dtype=torch.int8, device=device)
        self.pellet_ok = torch.zeros(E, N, dtype=torch.bool, device=device)
        self.off_override = None
        self.env_key = None  # [E] long, set by run_batch (reset() below already draws: the shared generator then)
        self._rt, self._rc = -1, 0
        super().__init__(E, N, P=P, F_nat=F_nat, F_dead=self.Mo + F_ring, R=1e5, device=device, seed=seed,
                         F_boost=F_boost, obs_v2=obs_v2)
        self.food_pos.zero_()
        self.food_val.zero_()

    def rand(self, *s):
        """With env_key: an [E, N] draw (boost pellet quanta, death orb sizes, churn) = keyed_u of (scene, rep, step,
        call within the step, slot); every other draw (pellet / orb drop jitter, respawn and natural food placement:
        index lists whose length depends on the whole batch) = 0.5, i.e. no jitter. No env then depends on the others
        of its batch, and two controllers on one scene see the same random numbers. run_batch keeps N >= 3, so an
        [E, N] draw is never confused with a (count, 2) jitter draw. Without env_key (self-test, synthetic): sim.py's."""
        if self.env_key is None:
            return super().rand(*s)
        shp = tuple(s[0]) if len(s) == 1 and isinstance(s[0], (tuple, list, torch.Size)) else tuple(int(v) for v in s)
        if shp != (self.E, self.N):
            return torch.full(shp, 0.5, device=self.dev)
        if self._rt != self.t:
            self._rt, self._rc = self.t, 0
        self._rc += 1
        return keyed_u(self.env_key, salt_of(self.t, self._rc, 0), self.N)

    def nat_val(self, n):  # natural food is the record's: an eaten item is not respawned
        return torch.zeros(n, device=self.dev)

    def points(self):
        pts, valid = super().points()
        return pts, valid & self.act[..., None]

    def eat(self, eat_r):
        """= SlitherSim.eat (each item goes to the nearest head within its eat radius; inactive snakes never eat), over
        candidates only: items sorted by x, each head looks at the x-window of the largest eat radius (O(E N C) instead of
        O(E N F)). Exact ties between two heads give the item to both (measure zero)."""
        E, N, F = self.E, self.N, self.F
        eat_r = torch.where(self.act, eat_r, torch.full_like(eat_r, -1.0))
        live = self.food_val > 0
        fx = torch.where(live, self.food_pos[..., 0], torch.full_like(self.food_val, float("inf")))
        xs, order = fx.sort(dim=1)
        rmax = float(eat_r.max().clamp(min=0)) + 1.0
        hx = self.head[..., 0].contiguous()
        lo = torch.searchsorted(xs, hx - rmax)
        hi = torch.searchsorted(xs, hx + rmax)
        cnt = torch.where(eat_r > 0, hi - lo, torch.zeros_like(lo))
        C = max(1, int(cnt.max()))
        ar = torch.arange(C, device=self.dev)
        m = ar < cnt[..., None]  # E, N, C
        pos = torch.where(m, lo[..., None] + ar, torch.zeros_like(lo[..., None])).clamp(max=F - 1)
        idx = order.gather(1, pos.view(E, N * C)).view(E, N, C)
        e = torch.arange(E, device=self.dev)[:, None, None]
        fp = self.food_pos[e, idx]
        fv = self.food_val[e, idx]
        mult = VALUE_C * torch.where(idx >= self.F_nat, 1.0, self.food_scale)
        d = (self.head[:, :, None] - fp).norm(dim=-1)
        can = m & (d < eat_r[..., None]) & (fv > 0)
        key = torch.where(can, d, torch.full_like(d, 1e9))
        fmin = torch.full((E, F), 1e9, device=self.dev).scatter_reduce_(1, idx.view(E, -1), key.view(E, -1), "amin")
        win = can & (key <= fmin.gather(1, idx.view(E, -1)).view(E, N, C))
        gain = (fv * mult * win).sum(-1)
        orb = (fv * mult * win * ((idx >= self.F_nat) & (idx < self.F_nat + self.F_dead))).sum(-1)
        return gain, orb, fmin < 1e9

    def drop_pellets(self, dead, pts, valid):
        self.drop_q = torch.where(self.pellet_ok, self.drop_q, torch.zeros_like(self.drop_q))
        super().drop_pellets(dead, pts, valid)

    def drop_orbs(self, dead, pts, valid, quit_=None):
        dead = dead & self.act
        if not bool(dead.any()):
            return
        Fn, Fd = self.F_nat, self.F_dead
        self.F_nat, self.F_dead = Fn + self.Mo, Fd - self.Mo  # the sim's own orbs go to the ring after the recorded ones
        try:
            super().drop_orbs(dead, pts, valid, quit_)
        finally:
            self.F_nat, self.F_dead = Fn, Fd

    def steer_offsets(self, steer_idx):
        off = super().steer_offsets(steer_idx)
        if self.off_override is not None:
            off = torch.where(torch.isnan(self.off_override), off, self.off_override)
        return off

    def collide(self, pts, valid, sc, chunk=1 << 24):
        E, N, P1 = self.E, self.N, pts.shape[2]
        act = self.act
        hit = torch.zeros(E, N, N, dtype=torch.bool, device=self.dev)
        d0 = (self.head[:, 0, None, None] - pts).norm(dim=-1)  # our head vs every body [E, N, P1]
        h0 = ((d0 < 14.5 * sc[:, :, None] + 8 * sc[:, 0, None, None]) & valid).any(-1)
        h0[:, 0] = False
        hit[:, 0] = h0 & act[:, 0, None]
        d1 = (self.head[:, :, None] - pts[:, 0, None]).norm(dim=-1)  # every head vs our body [E, N, P1]
        h1 = ((d1 < 14.5 * sc[:, 0, None, None] + 8 * sc[:, :, None]) & valid[:, 0, None]).any(-1) & act
        h1[:, 0] = False
        hit[:, :, 0] |= h1
        bc = (self.mode == MODE_BC) & act
        if bool(bc.any()):
            own = torch.eye(N, dtype=torch.bool, device=self.dev)[None, :, :, None]
            Ec = max(1, chunk // max(1, N * N * P1))
            for e0 in range(0, E, Ec):
                s = slice(e0, e0 + Ec)
                d = (self.head[s, :, None, None] - pts[s, None]).norm(dim=-1)  # [e, N(victim), N(owner), P1]
                thr = 14.5 * sc[s, None, :, None] + 8 * sc[s, :, None, None]
                hh = ((d < thr) & valid[s, None] & ~own).any(-1)
                hit[s] |= hh & bc[s, :, None]
        return hit


@torch.no_grad()
def obs_me(sim, pts, valid, sct, sc, v2):
    """Our snake's (slot 0) observation [E, OBS_V1 or OBS_V2] = SlitherSim.obs()[:, 0] (v1 exactly, the far block up to
    float summation order): obs_v1_rows + far_rows fused for one row, sharing the distances and angles of every point
    and food item (the per-step cost of a policy roll-out)."""
    E, N, P1 = pts.shape[:3]
    dev = pts.device
    head, angA, S, sp = sim.head, sim.ang, sim.S, sim.sp
    hx, hy, ang = head[:, 0, 0], head[:, 0, 1], angA[:, 0]
    dx = pts[..., 0] - hx[:, None, None]
    dy = pts[..., 1] - hy[:, None, None]
    d = torch.sqrt(dx * dx + dy * dy)
    rel = torch.atan2(dy, dx) - ang[:, None, None]
    sec = sector_from_rel(rel, K)
    ds = (d - 14.5 * sc[:, :, None]).clamp(min=0)
    ar = torch.arange(N, device=dev)
    own = (ar == 0)[None, :, None]
    enemy = valid & ~own
    mine = valid & own & (sim.karange >= OWN_SKIP)[None, None]
    secf = sec.view(E, N * P1)

    def amax(src):
        return torch.zeros(E, K, device=dev).scatter_reduce_(1, secf, src.reshape(E, N * P1), "amax")

    f_near = amax(torch.where(enemy, (1 - ds / R_NEAR).clamp(0, 1), 0.0))
    f_far = amax(torch.where(enemy, (1 - ds / R_FAR).clamp(0, 1), 0.0))
    f_own = amax(torch.where(mine, (1 - ds / R_OWN).clamp(0, 1), 0.0))
    hd, hsec = d[..., 0], sec[..., 0]  # k = 0: the heads
    hprox = torch.where((ar != 0)[None] & sim.act, (1 - hd / R_FAR).clamp(0, 1), 0.0)
    to_me = torch.atan2(-dy[..., 0], -dx[..., 0])
    approach = torch.cos(angA - to_me).clamp(min=0) * (sp / BOOST_SP)
    sig = torch.sigmoid(torch.log(S / S[:, :1]))

    def hmax(src):
        return torch.zeros(E, K, device=dev).scatter_reduce_(1, hsec, src, "amax")

    f_head, f_threat, f_big = hmax(hprox), hmax(hprox * approach), hmax(hprox * sig)
    fpos, fval = sim.food_pos, sim.food_val
    fdx = fpos[..., 0] - hx[:, None]
    fdy = fpos[..., 1] - hy[:, None]
    fd = torch.sqrt(fdx * fdx + fdy * fdy)
    frel = torch.atan2(fdy, fdx) - ang[:, None]
    fsec = sector_from_rel(frel, K)
    fv = fval
    if sim.food_vis is not None:
        Vv = int(sim.food_vis)
        fv = torch.where(((vis_cell(fpos[..., 0]) - vis_cell(hx)[:, None]).abs() <= Vv) &
                         ((vis_cell(fpos[..., 1]) - vis_cell(hy)[:, None]).abs() <= Vv), fv, 0.0)
    fnear = torch.where(fd < R_FOOD_NEAR, fv, 0.0)
    ffar = torch.where((fd >= R_FOOD_NEAR) & (fd < R_FAR), fv * (1 - fd / R_FAR), 0.0)
    food_n = torch.log1p(torch.zeros(E, K, device=dev).scatter_add_(1, fsec, fnear) / 5)
    food_f = torch.log1p(torch.zeros(E, K, device=dev).scatter_add_(1, fsec, ffar) / 20)
    ra = ang[:, None] + sim.kang
    ux, uy = ra.cos(), ra.sin()
    pu = hx[:, None] * ux + hy[:, None] * uy
    pp = (hx * hx + hy * hy)[:, None]
    t = -pu + torch.sqrt((pu * pu - (pp - sim.Rv[:, None] ** 2)).clamp(min=0))
    f_wall = (1 - t / R_FAR).clamp(0, 1)
    r = head[:, 0].norm(dim=-1)
    sc0, S0 = sc[:, 0], S[:, 0]
    scal = torch.stack([torch.log(S0) / 10, sc0 / 6, sct[:, 0].float() / MSCPS, sp[:, 0] / BOOST_SP,
                        sim.q_boost[:, 0, -1].float(), (S0 > MIN_BOOST_S).float(), 0.13 + 0.87 * ((7 - sc0) / 6) ** 2,
                        (1 - (sim.Rv - r) / R_FAR).clamp(0, 1), torch.sin(sim.prev_off[:, 0]), torch.cos(sim.prev_off[:, 0])], -1)
    v1 = torch.cat([f_near, f_far, f_head, f_threat, f_big, food_n, food_f, f_wall, f_own, scal], -1)
    if not v2:
        return v1
    V = VIS_SECTORS
    hcx, hcy = vis_cell(hx), vis_cell(hy)
    inwin = ((vis_cell(pts[..., 0]) - hcx[:, None, None]).abs() <= V) & ((vis_cell(pts[..., 1]) - hcy[:, None, None]).abs() <= V)
    known = (inwin & valid).any(-1) & (ar != 0)[None]
    dsf = torch.where(known[..., None] & valid, ds, FAR_BIG)
    s16 = sector_from_rel(rel, FAR_K)
    s16f, dsv = s16.view(E, -1), dsf.view(E, -1)
    b16 = torch.full((E, FAR_K), FAR_BIG, device=dev).scatter_reduce_(1, s16f, dsv, "amin")
    m16 = torch.zeros(E, FAR_K, device=dev).scatter_add_(1, s16f, (dsv < R_VIS).float())
    r32 = torch.full((E, K), FAR_BIG, device=dev).scatter_reduce_(1, secf, dsv, "amin")
    hp = torch.where(known, (1 - hd / R_VIS).clamp(0, 1), 0.0)
    h16 = torch.zeros(E, FAR_K, device=dev).scatter_reduce_(1, s16[..., 0], hp, "amax")
    g16 = torch.zeros(E, FAR_K, device=dev).scatter_reduce_(1, s16[..., 0], torch.where(known, hp * sig, 0.0), "amax")
    Vf = VIS_SECTORS if sim.food_vis is None else min(int(sim.food_vis), VIS_SECTORS)
    fin = ((vis_cell(fpos[..., 0]) - hcx[:, None]).abs() <= Vf) & ((vis_cell(fpos[..., 1]) - hcy[:, None]).abs() <= Vf) & (fval > 0)
    val = torch.where(fin & (fd >= R_FAR) & (fd < R_VIS), fval * (1 - fd / R_VIS), 0.0)
    vfood = torch.log1p(torch.zeros(E, FAR_K, device=dev).scatter_add_(1, sector_from_rel(frel, FAR_K), val) / 20)
    ra = ang[:, None] + torch.arange(FAR_K, device=dev) * (2 * math.pi / FAR_K)
    ux, uy = ra.cos(), ra.sin()
    pu = hx[:, None] * ux + hy[:, None] * uy
    t = -pu + torch.sqrt((pu * pu - (pp - sim.Rv[:, None] ** 2)).clamp(min=0))
    vwall = (1 - t / R_VIS).clamp(0, 1)
    cov = [(r32 < rr).float().mean(-1) for rr in RING_R]
    gap = [max_free_run(r32 < rr) / K for rr in GAP_R]
    kf = known.float()
    crowd = [(kf.sum(-1) / CROWD_N).clamp(max=1), (torch.log1p((kf * S).sum(-1) / S0) / 5).clamp(max=1)]
    far = torch.cat([(1 - b16 / R_VIS).clamp(0, 1), h16, g16, (torch.log1p(m16) / 6).clamp(max=1), vfood, vwall,
                     torch.stack(cov + gap + crowd, -1)], -1)
    return torch.cat([v1, far], -1)


# ------------------------------------------------------------------ log replay primitives (also scene_train.py's replay envs)
REC_COLS = ("x", "y", "ang", "wang", "sp", "S", "boost")  # a record's full-state columns (apply_records cols order)


def rec_cols(sts, dev):
    """[R, 7] float32 (REC_COLS) of snake_state dicts (python floats -> float32, as the per-column tensors were)."""
    return torch.tensor([[float(s_[k]) for k in REC_COLS] for s_ in sts], dtype=torch.float32, device=dev)


def apply_records(sim, ei, ji, tr, full, cols, delay):
    """Recorded snake states into the sim rows (ei, ji): the body of every row is SNAPPED to its record (tr [R, P, 2]
    float32 = body_trail k = 1..P, newest first); rows with full [R] True also get the whole recorded state (cols [R, 7]
    REC_COLS: head, angle, speed, score, queued target heading wang and boost, a fresh boost timer, the action delay
    delay [R]): a (re-)entry. The body-only snap is for a snake replayed up to this record (its head / angle / speed /
    score already are the record's through kin_restore)."""
    P = tr.shape[1]
    sim.trail[ei, ji] = tr.flip(1)  # ring layout: slot P-1 = k = 1 (newest)
    sim.tptr[ei, ji] = P - 1
    if bool(full.any()):
        ei, ji, c, d = ei[full], ji[full], cols[full], delay[full]
        sim.head[ei, ji] = c[:, 0:2]
        ang_, wang_, b_, S_ = c[:, 2], c[:, 3], c[:, 6].bool(), c[:, 5]
        sim.ang[ei, ji] = torch.remainder(ang_, 2 * math.pi)
        sim.sp[ei, ji] = c[:, 4]
        sim.S[ei, ji] = S_
        sim.q_tgt[ei, ji] = wang_[:, None].expand(-1, sim.Q)
        sim.q_boost[ei, ji] = b_[:, None].expand(-1, sim.Q)
        sim.prev_off[ei, ji] = wrap(wang_ - ang_)
        on = b_ & (S_ > MIN_BOOST_S)
        sim.boosting[ei, ji] = on
        sim.prev_boosting[ei, ji] = on
        sim.boost_tmr[ei, ji] = 0.0
        sim.age[ei, ji] = 100000
        sim.latch_left[ei, ji] = 0
        sim.delay[ei, ji] = d


def kin_prestep(sim, km, nxt, sc, offo, boost):
    """Kinematic (MODE_KIN) snakes km [E, N]: set heading / queued target / head so that the coming physics step lands
    exactly on nxt [E, N, 2] (the path point of the next step) at the speed the sim will compute (boost = the queued
    request, held); sc = the current sc_of(sct). Returns (offo, boost) with the km rows set (offset 0, held boost)."""
    dv = nxt - sim.head
    dist = dv.norm(dim=-1)
    ang_pre = torch.where(dist > 1e-4, torch.atan2(dv[..., 1], dv[..., 0]), sim.ang)
    ang_pre = torch.remainder(ang_pre, 2 * math.pi)
    bk = sim.q_boost[..., -1]
    boosting = bk & (sim.S > MIN_BOOST_S)
    tsp = torch.where(boosting, torch.full_like(sc, BOOST_SP), 5.39 + 0.4 * sc)
    sp2 = sim.sp + (tsp - sim.sp).clamp(-SP_ACC * DT, SP_ACC * DT)
    v = sp2 * SPEED_MUL * DT
    hpre = nxt - torch.stack([torch.cos(ang_pre), torch.sin(ang_pre)], -1) * v[..., None]
    sim.ang = torch.where(km, ang_pre, sim.ang)
    sim.q_tgt = torch.where(km[..., None], ang_pre[..., None].expand_as(sim.q_tgt), sim.q_tgt)
    sim.q_boost = torch.where(km[..., None], bk[..., None].expand_as(sim.q_boost), sim.q_boost)
    sim.head = torch.where(km[..., None], hpre, sim.head)
    offo = torch.where(km, torch.zeros_like(offo), offo)
    boost = torch.where(km, bk, boost)
    return offo, boost


def kin_restore(sim, keep, pos, ang, sp, S):
    """After the physics step: the kinematic rows keep [E, N] get the recorded path state of the new step (pos [E, N, 2],
    ang, sp, S [E, N]; eating / boosting must not change it)."""
    sim.head = torch.where(keep[..., None], pos, sim.head)
    sim.ang = torch.where(keep, torch.remainder(ang, 2 * math.pi), sim.ang)
    sim.sp = torch.where(keep, sp, sim.sp)
    sim.S = torch.where(keep, S, sim.S)


# ====================================================================================================== synthetic scenes
@torch.no_grad()
def make_synthetic(a, dev):
    """Record sim runs in the scene format (a known-truth test set). Slots [0, F) (F = --synth-focus) are OUR snakes
    (--synth-actor greedy, else the heuristic bot), the rest a mix of heuristic / cutter / encircler bots (SlitherSim,
    --synth-R arena). Each focus snake is recorded like bot.js's recorder: a frame every 500 ms of its life (state at
    that tick + the action applied at it; snakes with any point within 3500 px, food within 3000 px and in the client's
    7x7-sector window), the last --lead s
    kept. A DEATH scene is written when it dies (not when a snake that respawned < 3 s before, absent from its last
    frame, killed it: a spawn kill has no real-world analogue), a CENSORED scene every --synth-censor-every s of a life.
    Coordinates offset by grd = 21600 like the client; scenes carry "synth": {killer, killer_age_s, focus slot}."""
    os.makedirs(a.make_synthetic, exist_ok=True)
    E, N, R = a.synth_envs, a.synth_snakes, a.synth_R
    Fo = max(1, min(a.synth_focus, N - 1))
    actor = load_actor(a.synth_actor).to(dev) if a.synth_actor else None
    v2 = actor is not None and in_dim_of(actor) > OBS_V1
    F_nat = int(a.synth_food_density * math.pi * R * R)
    sim = SlitherSim(E, N, P=a.P, F_nat=F_nat, F_dead=4096, F_boost=4096, R=R, device=dev, seed=a.seed, obs_v2=v2,
                     spawn_big=a.synth_spawn_big)
    sim.spawn_big_max = a.synth_big_max
    gen = torch.Generator(device=dev).manual_seed(a.seed + 1)
    nb = N - Fo
    n_cut, n_enc = int(round(a.synth_cutters * nb)), int(round(a.synth_encirclers * nb))
    h1 = N - n_cut - n_enc  # heuristic [Fo, h1), cutters [h1, h1 + n_cut), encirclers [h1 + n_cut, N)
    grd = 21600.0
    keep = int(round(a.lead * 1000 / 500)) + 1
    frames = {(e, f): deque(maxlen=keep) for e in range(E) for f in range(Fo)}
    life = torch.zeros(E, N, dtype=torch.long)
    age0 = defaultdict(int)
    last_scene = defaultdict(int)
    T_total = int(round(a.synth_minutes * 60 / DT))
    pol = os.path.splitext(os.path.basename(a.synth_actor))[0] if a.synth_actor else "heuristic"
    n_written = {"death": 0, "censored": 0, "spawn_kill_skipped": 0}
    t_wall = time.time()

    def write(e, f, t_end_ms, censored, synth=None):
        fr = [x for x in frames[(e, f)] if x["t"] <= t_end_ms]
        if len(fr) < a.synth_min_frames:
            return
        sc = {"v": 1, "label": pol, "policy": pol, "ext": "sim", "t_end_ms": t_end_ms, "grd": grd, "flux_grd": R,
              "me_id": fr[-1]["me_id"], "dt_ms": 500, "death": not censored, "censored": censored,
              "synth": dict(synth or {}, focus=f), "frames": fr}
        kind = "censored" if censored else "death"
        fn = os.path.join(a.make_synthetic, f"syn_{kind}_s{a.seed}_e{e}_f{f}_t{int(t_end_ms)}.json.gz")
        with gzip.open(fn, "wt", compresslevel=6) as fh:
            json.dump(sc, fh, separators=(",", ":"))
        n_written[kind] += 1

    def frame_of(st, e, f, t):
        """Recorder frame of focus snake f in env e from a state snapshot st (taken before step t)."""
        pts, valid = st["pts"]
        hdf = st["head"][e, f]
        dpt = torch.where(valid[e], (pts[e] - hdf).norm(dim=-1), torch.full_like(pts[e, ..., 0], 1e9)).amin(-1)
        inc = (dpt <= SNAKE_R).tolist()
        nval = valid[e].sum(-1).tolist()
        sc_ = sim.sc_of(st["sct"][e])
        LF = st["life"][e].tolist()

        def rec(n):
            nv = nval[n] - 1
            hx, hy = st["head"][e, n].tolist()
            a_, po = float(st["ang"][e, n]), float(st["prev_off"][e, n])
            return {"id": n * 100000 + LF[n], "x": round(hx + grd, 1), "y": round(hy + grd, 1), "ang": round(a_, 4),
                    "wang": round(math.remainder(a_ + po, 2 * math.pi) % (2 * math.pi), 4), "sp": round(float(st["sp"][e, n]), 3),
                    "sc": round(float(sc_[n]), 4), "sct": int(st["sct"][e, n]), "S": round(float(st["S"][e, n]), 1),
                    "boost": int(bool(st["boosting"][e, n])), "pts": [round(v, 1) for v in (pts[e, n, 1:nv + 1] + grd).reshape(-1).tolist()]}

        snakes = [rec(f)] + [rec(n) for n in range(N) if n != f and inc[n]]
        fd = (st["food_pos"][e] - hdf).norm(dim=-1)
        win = ((vis_cell(st["food_pos"][e]) - vis_cell(hdf)).abs() <= VIS_SECTORS).all(-1)  # the client's known window
        fi = ((st["food_val"][e] > 0) & (fd <= FOOD_R) & win).nonzero(as_tuple=True)[0]
        foods = []
        for (x, y), z in zip((st["food_pos"][e, fi] + grd).tolist(), torch.sqrt(st["food_val"][e, fi] * 10).tolist()):
            foods += [round(x, 1), round(y, 1), round(z, 2)]
        return {"t": t * STEP_MS, "me_id": f * 100000 + LF[f], "snakes": snakes, "foods": foods,
                "act": {"steer_off": round(float(st["off0"][e, f]), 4), "boost": int(bool(st["b0"][e, f]))}}

    for t in range(T_total):
        obs = sim.obs()
        if actor is not None:
            ls, lb = actor(actor_input(actor, obs[:, :Fo]))
            s0, b0 = ls.argmax(-1), torch.sigmoid(lb[..., 1] - lb[..., 0]) > 0.5
        else:
            s0, b0 = heuristic_action(obs[:, :Fo, :OBS_V1], gen)
        hs, hb = heuristic_action(obs[:, Fo:h1, :OBS_V1], gen)
        parts_s, parts_b = [s0, hs], [b0, hb]
        if n_cut:
            cs, cb = cutter_action(sim, slice(h1, h1 + n_cut), obs, gen)
            parts_s.append(cs); parts_b.append(cb)
        if n_enc:
            es, eb = encircler_action(sim, slice(h1 + n_cut, N), obs, gen)
            parts_s.append(es); parts_b.append(eb)
        steer, boost = torch.cat(parts_s, 1), torch.cat(parts_b, 1)
        off0 = sim.act_off[s0.clamp(max=N_STEER - 1)]  # E, Fo: the offsets step() will apply
        if bool((s0 == MACRO_ENCIRCLE).any()):
            off0 = torch.where(s0 == MACRO_ENCIRCLE, encircle_offsets(sim)[:, :Fo], off0)
        grid = t % 10 == 0  # a frame every 500 ms: the state at time t and the action applied at t
        if grid or a.synth_final_frame:
            st = {"pts": sim.points(), "sct": sim.sct(), "head": sim.head.clone(), "ang": sim.ang.clone(),
                  "sp": sim.sp.clone(), "S": sim.S.clone(), "boosting": sim.boosting.clone(), "prev_off": sim.prev_off.clone(),
                  "food_pos": sim.food_pos.clone(), "food_val": sim.food_val.clone(), "life": life.clone(),
                  "off0": off0.clone(), "b0": b0.clone()}
        if grid:
            for e in range(E):
                for f in range(Fo):
                    frames[(e, f)].append(frame_of(st, e, f, t))
        age_pre = sim.age.clone()
        rew, dead, info = sim.step(steer, boost)
        dl = dead.tolist()
        for e in range(E):
            for f in range(Fo):
                fr = frames[(e, f)]
                if dl[e][f]:
                    if a.synth_final_frame and not grid:  # the recorder's optional final frame: the last tick before death
                        fr.append(frame_of(st, e, f, t))
                    k = int(sim.last_killer[e, f])
                    kid = "wall" if k < 0 else int(k * 100000 + life[e, k])
                    k_age = None if k < 0 else int(age_pre[e, k]) * DT
                    in_last = k < 0 or (bool(fr) and any(x["id"] == kid for x in fr[-1]["snakes"]))
                    if k_age is not None and k_age < 3.0 and not in_last:
                        n_written["spawn_kill_skipped"] += 1  # a snake respawned on top of us: no real-world analogue
                    else:
                        write(e, f, (t + 1) * STEP_MS, False, {"killer": kid, "killer_age_s": k_age, "killer_in_last_frame": in_last})
                    fr.clear()
                    age0[(e, f)] = last_scene[(e, f)] = t + 1
                elif t + 1 - last_scene[(e, f)] >= a.synth_censor_every / DT and t + 1 - age0[(e, f)] >= a.lead / DT:
                    write(e, f, (t + 1) * STEP_MS, True)
                    last_scene[(e, f)] = t + 1
        life += dead.long().cpu()
        if (t + 1) % int(60 / DT) == 0:
            print(f"  synthetic: {(t + 1) * DT / 60:.0f} sim min, {n_written} scenes, {time.time() - t_wall:.0f} s wall", flush=True)
    print(f"synthetic scenes: {n_written} -> {a.make_synthetic}")
    return n_written


