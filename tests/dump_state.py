"""Writes simulator states, observations, logits and actions to a file that parity.mjs checks the browser code
(extension/bot.js) against.   usage: python tests/dump_state.py [POLICY] [--out parity.json]"""
import json, os, sys, math, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../train"))
from sim import (SlitherSim, heuristic_action, wrap, MSCPS, SEG, SPEED_MUL, BOOST_SP, ACT_OFFSETS, MACRO_ENCIRCLE,
                 encircle_offsets, ENC_RATIO, ENC_REACH, ENC_LEAD_T, ENC_ANG_OFF, ENC_SHRINK, ENC_RMIN, ENC_RMAX,
                 ENC_BODY_FRAC, ENC_RMAX_MIN, DT, SP_ACC, TURN_MUL, MIN_BOOST_S, N_STEER, OBS_V1, OBS_V2, FAR_K, FAR_DIM,
                 R_VIS, R_FAR, VIS_SECTOR, VIS_SECTORS, RING_R, GAP_R, CROWD_N)
from arena import ArenaSim
from ppo_model import load_actor
from shield import shield_choose, shield_table, shield_params, policy_choice

args = sys.argv[1:]
OUT = "parity.json"
if "--out" in args:
    i = args.index("--out")
    OUT = args[i + 1]
    del args[i:i + 2]
CKPT = args[0] if args else None

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
GRD = 20000.0
# client tables
fm = [(1 - i / MSCPS) ** 2.25 for i in range(MSCPS)]; fm.append(fm[-1])
fp = [0.0]
for i in range(1, MSCPS + 1): fp.append(fp[-1] + 1 / fm[i - 1])


def client_snakes(sim, e, with_pts=True):
    """Snakes of env e in the client's shape (logical xx/yy, sct + fam reproduce sim.S through the client's score)."""
    pts = sim.points()[0] if with_pts else None
    sct = sim.sct()
    snakes = []
    for n in range(sim.N):
        st = int(sct[e, n]); S = float(sim.S[e, n])
        fam = ((S + 5) / 15 + 1 - fp[st]) * fm[st]
        body = pts[e, n, 1 : min(st, sim.P) + 1].tolist()[::-1] if with_pts else []  # oldest first, newest last (client order)
        snakes.append({"xx": float(sim.head[e, n, 0]) + GRD, "yy": float(sim.head[e, n, 1]) + GRD, "fx": 0, "fy": 0,
                       "ang": float(sim.ang[e, n]), "sp": float(sim.sp[e, n]), "sct": st, "fam": fam, "rsc": 0,
                       "sc": min(6, 1 + (st - 2) / 106), "md": bool(sim.q_boost[e, n, -1]),
                       "pts": [{"xx": x + GRD, "yy": y + GRD, "fx": 0, "fy": 0, "dying": False} for x, y in body]})
    return snakes


def client_score(o, add=0):
    st = min(o["sct"] + add, len(fp) - 1)
    return max(15 * (fp[st] + o["fam"] / fm[st] - 1) - 5, 10.0)


def encircle_ref(snakes):
    """Float64 mirror of extension/bot.js encircle() on client-shaped snakes (scores via the client formula from
    sct + fam) -> list of offsets (0 = no target). Same contract as sim.encircle_offsets: nearest snake (head to head)
    with S < 2x ours within 1500 px; ring centre = its head 0.8 s ahead; aim 1.4 rad further round the ring in the
    direction we face (sign of heading x (centre - us)); ring radius min(max(0.6*dist, 130), max(min(400,
    0.85*sct*SEG/2pi), 78))."""
    def score(o, add=0):
        st = min(o["sct"] + add, len(fp) - 1)
        return max(15 * (fp[st] + o["fam"] / fm[st] - 1) - 5, 10.0)
    out = []
    for me in snakes:
        hx, hy, Sme = me["xx"], me["yy"], score(me, me.get("rsc", 0))
        tgt, dist = None, math.inf
        for o in snakes:
            if o is me or o.get("dead") or not score(o) < ENC_RATIO * Sme:
                continue
            d = math.sqrt((o["xx"] - hx) ** 2 + (o["yy"] - hy) ** 2)
            if d < dist:
                tgt, dist = o, d
        if tgt is None or not dist < ENC_REACH:
            out.append(0.0); continue
        lead = tgt["sp"] * SPEED_MUL * ENC_LEAD_T
        tx, ty = tgt["xx"] + math.cos(tgt["ang"]) * lead, tgt["yy"] + math.sin(tgt["ang"]) * lead
        rx, ry = hx - tx, hy - ty
        theta = math.atan2(ry, rx)
        sign = 1.0 if math.cos(me["ang"]) * -ry - math.sin(me["ang"]) * -rx >= 0 else -1.0
        sct = max(1, min(me["sct"] + me.get("rsc", 0), MSCPS))
        rmax_eff = max(min(ENC_RMAX, ENC_BODY_FRAC * sct * SEG / (2 * math.pi)), ENC_RMAX_MIN)
        rr = min(max(dist * ENC_SHRINK, ENC_RMIN), rmax_eff)
        ax, ay = tx + math.cos(theta + sign * ENC_ANG_OFF) * rr, ty + math.sin(theta + sign * ENC_ANG_OFF) * rr
        out.append((math.atan2(ay - hy, ax - hx) - me["ang"] + math.pi) % (2 * math.pi) - math.pi)
    return out


def adiff(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def synthetic_sim(E=32, N=8, seed=5, radius=1200.0):
    """Random crowds inside a 1200 px disk: sizes log-uniform 10.5..50k (every rmax_eff regime), any heading/speed."""
    s = SlitherSim(E, N, R=4000.0, device=dev, seed=seed)
    u = lambda: torch.rand(E, N, device=dev, generator=s.g)
    r, th = radius * u().sqrt(), 2 * math.pi * u()
    s.head = torch.stack([r * th.cos(), r * th.sin()], -1)
    s.ang = 2 * math.pi * u()
    s.sp = 5.4 + (BOOST_SP - 5.4) * u()
    s.S = torch.exp(math.log(10.5) + u() * (math.log(50000.0) - math.log(10.5)))
    return s


# ---------- observation v2: far block ----------
P_JS = 400  # bot.js P: body points per snake it reads
FAR_TOL = 1e-4  # = tests/parity.mjs OBS_TOL
AMB_ANG = 2e-5  # rad: a point this close to a sector edge may land on either side in float32 (torch) vs float64
AMB_D = 0.01  # px: a distance this close to a threshold (R_FAR, R_VIS, ring radii) may compare either way


def client_foods(s, e):
    """Live food of env e in the client's shape, and the sim food index of each (for the known-food masks)."""
    idx = [f for f, v in enumerate(s.food_val[e].tolist()) if v > 0]
    pos, val = s.food_pos[e].tolist(), s.food_val[e].tolist()
    return [{"xx": pos[f][0] + GRD, "yy": pos[f][1] + GRD, "sz": math.sqrt(10 * val[f])} for f in idx], idx


def client_points(o):
    """bot.js buildObs point set of a snake: k = 0 head, k = 1..min(sct, P) newest alive body points."""
    body = [p for p in reversed(o["pts"]) if not p.get("dying")]
    return [(o["xx"], o["yy"])] + [(p["xx"], p["yy"]) for p in body[: min(o["sct"], P_JS, len(body))]]


def sector64(dx, dy, ang, k):
    """v1 sector rule with k sectors in float64 -> (sector, distance in rad to its nearest edge)."""
    w = 2 * math.pi / k
    r = (math.atan2(dy, dx) - ang + math.pi / k) % (2 * math.pi)
    s = min(int(math.floor(r / w)), k - 1)
    return s, min(abs(r - s * w), abs((s + 1) * w - r))


def max_gap64(occ):
    best = run = 0
    for i in range(2 * len(occ)):
        run = 0 if occ[i % len(occ)] else run + 1
        best = max(best, run)
    return min(best, len(occ)) / len(occ)


def far_ref(snakes, foods, i, grd, R):
    """Float64 mirror of the far block (sim.py FAR_* contract) for snake i of a client-shaped scene, computed the way
    bot.js buildObs does (positions relative to grd, scores from sct + fam, the bot.js point set). Returns (far
    [FAR_DIM], known [per snake 0/1], known_food [per food 0/1], amb16 = 16-sectors whose features a float boundary
    case may change, amb32 = whether the ring scalars may change)."""
    me = snakes[i]
    hx, hy, ang = me["xx"], me["yy"], me["ang"]
    s_me = client_score(me, me.get("rsc", 0))
    cell = lambda v: math.floor((v - grd) / VIS_SECTOR)
    wx, wy = cell(hx), cell(hy)
    inwin = lambda x, y: abs(cell(x) - wx) <= VIS_SECTORS and abs(cell(y) - wy) <= VIS_SECTORS
    vbody, vhead, vbig, cnt, vf = ([0.0] * FAR_K for _ in range(5))
    occ = [[False] * 32 for _ in RING_R]
    amb16, amb32 = set(), False
    known, nk, sum_s = [0] * len(snakes), 0, 0.0
    for j, o in enumerate(snakes):
        if j == i or o.get("dead"):
            continue
        pts = client_points(o)
        if not any(inwin(x, y) for x, y in pts):
            continue
        known[j], nk = 1, nk + 1
        s_j = client_score(o)
        sum_s += s_j
        rj = 14.5 * o["sc"]
        for k, (x, y) in enumerate(pts):
            dx, dy = x - hx, y - hy
            d = math.sqrt(dx * dx + dy * dy)
            ds = max(0.0, d - rj)
            s16, e16 = sector64(dx, dy, ang, FAR_K)
            s32, e32 = sector64(dx, dy, ang, 32)
            if e16 < AMB_ANG:
                amb16 |= {s16, (s16 + 1) % FAR_K, (s16 - 1) % FAR_K}
            amb32 |= e32 < AMB_ANG or any(abs(ds - r) < AMB_D for r in RING_R)
            if abs(ds - R_VIS) < AMB_D:
                amb16.add(s16)
            vbody[s16] = max(vbody[s16], min(1.0, max(0.0, 1 - ds / R_VIS)))
            cnt[s16] += ds < R_VIS
            for ri, r in enumerate(RING_R):
                occ[ri][s32] |= ds < r
            if k == 0:
                hp = min(1.0, max(0.0, 1 - d / R_VIS))
                vhead[s16] = max(vhead[s16], hp)
                vbig[s16] = max(vbig[s16], hp / (1 + math.exp(-math.log(s_j / s_me))))
    known_food = [0] * len(foods)
    for fi, fo in enumerate(foods):
        if fo.get("eaten") or not inwin(fo["xx"], fo["yy"]):
            continue
        known_food[fi] = 1
        dx, dy = fo["xx"] - hx, fo["yy"] - hy
        d = math.sqrt(dx * dx + dy * dy)
        s16, e16 = sector64(dx, dy, ang, FAR_K)
        if abs(d - R_FAR) < AMB_D or abs(d - R_VIS) < AMB_D:
            amb16.add(s16)
        if R_FAR <= d < R_VIS:
            if e16 < AMB_ANG:
                amb16 |= {s16, (s16 + 1) % FAR_K, (s16 - 1) % FAR_K}
            vf[s16] += fo["sz"] * fo["sz"] / 10 * (1 - d / R_VIS)
    px, py = hx - grd, hy - grd
    pp = px * px + py * py
    vwall = []
    for s in range(FAR_K):
        a = ang + s * 2 * math.pi / FAR_K
        pu = px * math.cos(a) + py * math.sin(a)
        t = -pu + math.sqrt(max(0.0, pu * pu - (pp - R * R)))
        vwall.append(min(1.0, max(0.0, 1 - t / R_VIS)))
    scal = [sum(oc) / 32 for oc in occ] + [max_gap64(occ[RING_R.index(r)]) for r in GAP_R]
    scal += [min(1.0, nk / CROWD_N), min(1.0, math.log1p(sum_s / s_me) / 5)]
    far = (vbody + vhead + vbig + [min(1.0, math.log1p(c) / 6) for c in cnt] + [math.log1p(v / 20) for v in vf]
           + vwall + scal)
    assert len(far) == FAR_DIM
    return far, known, known_food, amb16, amb32


def sim_known(s, e, food_idx):
    """The sim's own known masks (sim.far_info from its last obs() with far_debug) for env e: known[n][j] over snakes,
    known_food[n][f] over the client foods (food_idx: sim index of each client food)."""
    N = s.N
    kn = s.far_info["known"][e].int().tolist()
    pos = {f: i for i, f in enumerate(food_idx)}
    kf = [[0] * len(food_idx) for _ in range(N)]
    fs, fi = s.far_info["food_snake"].tolist(), s.far_info["food_idx"].tolist()
    for sn, f in zip(fs, fi):
        if sn // N == e:
            kf[sn % N][pos[f - e * s.F]] = 1
    return kn, kf


def far_scene(name, s, e, obs, me=None):
    """Client-shaped far-block scene of env e of sim s (obs = s.obs() taken with s.far_debug = True)."""
    me = list(range(s.N)) if me is None else me
    sn = client_snakes(s, e)
    fo, fidx = client_foods(s, e)
    kn, kf = sim_known(s, e, fidx)
    R = float(s.Rv[e])
    return {"name": name, "grd": GRD, "flux_grd": R, "snakes": sn, "foods": fo, "prev_off": s.prev_off[e].tolist(),
            "me": me, "obs": [obs[e, n].tolist() for n in me], "known": [kn[n] for n in me],
            "known_food": [kf[n] for n in me], "far_ref": [far_ref(sn, fo, n, GRD, R)[0] for n in me]}


def place(s, e, n, head, ang, S, body):
    """Put snake n of env e at head (x, y) with heading ang, score S and body points body[k-1] = point k (k >= 1)."""
    P = s.P
    s.head[e, n] = torch.tensor(head, dtype=torch.float32)
    s.ang[e, n] = ang
    s.S[e, n] = S
    b = torch.tensor(body[:P] + [body[-1]] * max(0, P - len(body)), dtype=torch.float32)
    s.trail[e, n] = b.flip(0)  # points(): body k sits at trail[(tptr - (k - 1)) % P], tptr = P - 1
    s.tptr[e, n] = P - 1


def edge_sim():
    """Synthetic far-block edge cases (positions relative to the centre, all exactly representable): heads exactly on
    sector edges, snakes known only through a body point just inside the window (x = 1919.75 < 1920 = first column
    outside the window of a head at the origin), heads just outside (x = -1440.25), long curved giants crossing the
    window, food exactly on window edges and exactly at R_FAR, the arena border inside the 3000 px far range."""
    s = SlitherSim(1, 12, P=400, R=3400.0, device=dev, seed=21, obs_v2=True)
    big = lambda sct: float(s.thr[sct]) + 1.0  # score with exactly sct body points
    line = lambda x, y, a, n, sp=24.0: [(x - math.cos(a) * sp * k, y - math.sin(a) * sp * k) for k in range(1, n + 1)]

    def arc(x, y, a, n, rad, sp=24.0):  # body curving left behind the head (radius rad)
        cx, cy = x - math.sin(a) * rad, y + math.cos(a) * rad
        th0 = math.atan2(y - cy, x - cx)
        return [(cx + rad * math.cos(th0 - sp * k / rad), cy + rad * math.sin(th0 - sp * k / rad)) for k in range(1, n + 1)]

    q = lambda v: float(torch.tensor(v, dtype=torch.float32))  # exact float32 value
    spec = [((0.0, 0.0), 0.3, big(60), line(0.0, 0.0, 0.3, 60)),  # me at a sector corner
            ((-1440.0, 960.0), -1.2, big(200), line(-1440.0, 960.0, -1.2, 200)),  # head on a sector edge
            ((1944.0, 0.5), 0.0, big(40), line(1944.0, 0.5, 0.0, 40)),  # head outside, point 1 on x = 1920 (outside), 2 in
            ((1919.75, -1440.0), 0.0, big(30), line(1919.75, -1440.0, 0.0, 30)),  # head just inside (col 3, row -3)
            ((-1440.25, 0.0), 0.0, big(30), line(-1440.25, 0.0, 0.0, 30)),  # head just outside, body further out
            ((2300.0, 1700.0), 2.2, big(400), arc(2300.0, 1700.0, 2.2, 400, 900.0)),  # curved giant across the window
            ((-2600.0, -1500.0), -0.4, big(350), arc(-2600.0, -1500.0, -0.4, 350, 1300.0)),
            ((600.0, -2200.0), 1.9, big(120), line(600.0, -2200.0, 1.9, 120)),
            ((q(1919.9), q(1919.9)), 3.9, big(10), line(1919.9, 1919.9, 3.9, 10)),  # window corner, just inside
            ((1920.0, 1920.0), 3.9, big(10), line(1920.0, 1920.0, 3.9, 10)),  # window corner, just outside
            ((-500.0, 1300.0), 5.0, big(15), line(-500.0, 1300.0, 5.0, 15)),
            ((2900.0, -900.0), 1.0, big(80), line(2900.0, -900.0, 1.0, 80))]  # near the border
    for n, (h, a, S, body) in enumerate(spec):
        place(s, 0, n, h, a, S, [(q(x), q(y)) for x, y in body])
    s.food_val[0, :24] = 0.0
    foods = [(1919.75, 30.0), (1920.0, 30.0), (-1440.0, -1440.0), (-1440.25, 1000.0), (1500.0, 0.0), (0.0, -1500.0),
             (-1440.0, 1919.75), (-1440.0, 1920.0), (1000.0, -1440.0), (1000.0, -1440.25), (1919.75, 1919.75), (2400.0, 0.0)]
    for f, (x, y) in enumerate(foods):
        s.food_pos[0, f] = torch.tensor([x, y])
        s.food_val[0, f] = 4.0 + f
    return s


def f9(v):
    """A float32 value as a 9-digit decimal that identifies it (JS Math.fround(v) restores the float32 exactly)."""
    return float("%.9g" % v)


def f9l(xs):
    return [float("%.9g" % v) for v in xs]


def bits(row):
    return sum(1 << i for i, v in enumerate(row) if v)


sim = SlitherSim(4, 16, device=dev, seed=3, obs_v2=True)  # obs v2 does not change the run (bots read obs[..., :288])
for _ in range(400):  # let snakes grow / spread out
    o = sim.obs(); s, b = heuristic_action(o); sim.step(s, b)
sim.far_debug = True
obs = sim.obs()  # [E, N, OBS_V2]
sim.far_debug = False
enc = encircle_offsets(sim)  # [E, N], same state as obs
e = 0
snakes = client_snakes(sim, e)
foods, food_idx = client_foods(sim, e)
known, known_food = sim_known(sim, e, food_idx)
actor = load_actor(CKPT) if CKPT else None
out = {"grd": GRD, "flux_grd": float(sim.Rv[0]), "fmlts": fm, "fpsls": fp, "snakes": snakes, "foods": foods,
       "prev_off": sim.prev_off[e].tolist(), "obs": obs[e].tolist(), "obs_dim": OBS_V2, "obs_v1_dim": OBS_V1,
       "known": known, "known_food": known_food,
       "far_ref": [far_ref(snakes, foods, n, GRD, float(sim.Rv[e]))[0] for n in range(sim.N)],
       "enc_off": enc[e].tolist(), "enc_scenes": []}
if actor is not None:
    in_dim = actor.l1.in_features  # 298 (v1 policy: reads obs[..., :298]) or 401
    with torch.no_grad():
        out["logits"] = torch.cat(actor(obs[e, :, :in_dim].cpu()), -1).tolist()
    out["n_steer"] = int(actor.out.weight.shape[0]) - 2
    out["policy_obs_dim"] = in_dim

# more far-block scenes: an ArenaSim crowd with giants (K = N-1: its v1 block equals bot.js too) and window edges
arena = ArenaSim(1, 40, K=39, P=400, food_density=79e-6, F_dead=4096, F_boost=4096, R=3000.0, nbr_every=1, device=dev,
                 seed=17, spawn_big=0.5, obs_v2=True)
arena.spawn_big_max = 20000.0
arena.reset()
ga = torch.Generator(device=dev).manual_seed(4)  # own generator: the global RNG stream (crowd sim below) stays as before
for _ in range(60):
    o = arena.obs(); s, b = heuristic_action(o, ga); arena.step(s, b)
arena.far_debug = True
a_obs = arena.obs()
if arena.cell_overflow:
    print("  WARN arena far scene: a food cell overflowed CELL_CAP (its v1 food block will not match bot.js)")
edges = edge_sim()
edges.far_debug = True
out["far_scenes"] = [far_scene("arena crowd (ArenaSim, giants)", arena, 0, a_obs), far_scene("window edges", edges, 0, edges.obs())]

# self-check 3: far block (torch float32) vs the float64 mirror of the contract
fc = {"snakes": 0, "known_bad": 0, "food_bad": 0, "known_pairs": 0, "known_food": 0, "max_diff": 0.0, "over_tol": 0,
      "explained": 0, "unexplained": 0}
for sc in [{"name": "sim env 0", "snakes": snakes, "foods": foods, "flux_grd": out["flux_grd"], "me": list(range(sim.N)),
            "obs": out["obs"], "known": known, "known_food": known_food}] + out["far_scenes"]:
    for i, n in enumerate(sc["me"]):
        ref, kref, fref, amb16, amb32 = far_ref(sc["snakes"], sc["foods"], n, GRD, sc["flux_grd"])
        far = sc["obs"][i][OBS_V1:]
        fc["snakes"] += 1
        fc["known_pairs"] += sum(kref)
        fc["known_food"] += sum(fref)
        if sc["known"][i] != kref:
            fc["known_bad"] += 1
            print(f"  far known-snake mismatch {sc['name']} snake {n}: sim {sc['known'][i]} ref {kref}")
        if sc["known_food"][i] != fref:
            fc["food_bad"] += 1
            print(f"  far known-food mismatch {sc['name']} snake {n}: {sum(a != b for a, b in zip(sc['known_food'][i], fref))} foods")
        for f, (a, b) in enumerate(zip(far, ref)):
            d = abs(a - b)
            fc["max_diff"] = max(fc["max_diff"], d)
            if d <= FAR_TOL:
                continue
            fc["over_tol"] += 1
            ok = (f < 6 * FAR_K and f % FAR_K in amb16) or (6 * FAR_K <= f < 6 * FAR_K + 5 and amb32)
            fc["explained" if ok else "unexplained"] += 1
            if not ok and fc["unexplained"] <= 8:
                print(f"  far mismatch {sc['name']} snake {n} feature {f} (block {f // FAR_K}): sim {a:.6f} ref {b:.6f}")
far_ok = fc["known_bad"] == 0 and fc["food_bad"] == 0 and fc["unexplained"] == 0
print(f"far block vs float64 mirror: {fc['snakes']} snakes in {1 + len(out['far_scenes'])} scenes ({fc['known_pairs']} known "
      f"snake pairs, {fc['known_food']} known food): known-set mismatches {fc['known_bad']} snakes / {fc['food_bad']} food; "
      f"max |diff| {fc['max_diff']:.2e}, {fc['over_tol']} features > {FAR_TOL} ({fc['explained']} on float boundaries) "
      f"{'OK' if far_ok else 'FAIL'}")
out["far_ref_check"] = fc

# more ENCIRCLE scenes: the other envs of this sim, then synthetic crowds
for e2 in range(1, sim.E):
    out["enc_scenes"].append({"name": f"sim env {e2}", "snakes": client_snakes(sim, e2, with_pts=False), "enc_off": enc[e2].tolist()})
syn = synthetic_sim()
enc_syn = encircle_offsets(syn)
for e2 in range(syn.E):
    out["enc_scenes"].append({"name": f"synthetic {e2}", "snakes": client_snakes(syn, e2, with_pts=False), "enc_off": enc_syn[e2].tolist()})

# self-check 1: sim.encircle_offsets vs the float64 mirror of bot.js
worst, bad, with_tgt, total = 0.0, 0, 0, 0
for sc in [{"name": "sim env 0", "snakes": snakes, "enc_off": out["enc_off"]}] + out["enc_scenes"]:
    ref = encircle_ref(sc["snakes"])
    for n, (a, b) in enumerate(zip(sc["enc_off"], ref)):
        d = adiff(a, b); total += 1; with_tgt += b != 0.0
        worst = max(worst, d)
        if d > 1e-3:
            bad += 1
            if bad <= 5: print(f"  encircle mismatch {sc['name']} snake {n}: sim {a:+.5f} ref {b:+.5f}")
print(f"encircle_offsets vs python mirror of bot.js: max |diff| {worst:.2e} rad, {bad} mismatches > 1e-3 "
      f"({with_tgt}/{total} snakes have a target) {'OK' if bad == 0 else 'FAIL'}")
out["enc_ref_check"] = {"max_diff": worst, "mismatches": bad, "with_target": with_tgt, "total": total}

# ---------- safety shield: torch shield (shield.py) on a few states, for tests/parity.mjs to compare with bot.js ----------
SHIELD_CFGS = [{"horizon": 0.6, "margin": 6}, {"horizon": 1.0, "margin": 20}, {"horizon": 0.3, "margin": 0}]
SHIELD_EPS = 0.05  # px: a t cell that differs between implementations counts as a float boundary case if the other
#                    side's t with the margin nudged by -+ SHIELD_EPS brackets it (t only falls as the margin grows)
AMBIG = 1e-5  # rad: offsets this close to +-pi are "turn either way" (see below)
# An offset of +-pi (ACT_OFFSETS[15], rarely ENCIRCLE) puts wrap(tgt - ang) on the +-pi seam at the first rollout step:
# which way the head turns depends on how ang + pi - ang rounds (float32 in the sim / torch shield, float64 in bot.js),
# so those candidates' t can legitimately differ between the two (the sim itself turns whichever way float32 rounds).
# The float64 mirror below reproduces bot.js's rounding exactly; for the torch check it is forced to torch's direction.


def wrap64(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def shield_ref(snakes, i, cfg, R, dm=0.0):
    """Float64 mirror of bot.js shieldEval's rollouts on client-shaped snakes (arena centred at (GRD, GRD), radius R).
    Returns (roll, H, can_boost): roll(off, boost, force=0) = first step 1..H whose head hits a static head/body point
    or a straight-moving head of another snake (distance < 14.5 sc_j + 8 sc_me + margin + dm), or leaves the arena;
    H + 1 if none. force = +-1 makes the first step turn that way (for offsets on the +-pi seam)."""
    H, margin = shield_params(cfg)
    margin += dm
    me = snakes[i]
    hx, hy, ang0, sp0, sc = me["xx"], me["yy"], me["ang"], me["sp"], me["sc"]
    scang = 0.13 + 0.87 * ((7 - sc) / 6) ** 2
    nsp = 5.39 + 0.4 * sc
    reach_me = H * max(BOOST_SP, sp0) * SPEED_MUL * DT
    stat, mov = [], []
    for o in snakes:
        if o is me or o.get("dead"):
            continue
        lim = 14.5 * o["sc"] + 8 * sc + margin
        body = o["pts"][::-1]  # newest first
        for k in range(min(o["sct"], 400, len(body)) + 1):
            x, y = (o["xx"], o["yy"]) if k == 0 else (body[k - 1]["xx"], body[k - 1]["yy"])
            if math.hypot(x - hx, y - hy) < reach_me + lim + 1:  # anything further can never be reached
                stat.append((x, y, lim))
        v = o["sp"] * SPEED_MUL * DT
        mov.append((o["xx"], o["yy"], math.cos(o["ang"]) * v, math.sin(o["ang"]) * v, lim))

    def roll(off, boost, force=0):
        tgt, tsp = ang0 + off, BOOST_SP if boost else nsp
        x, y, a, sp = hx, hy, ang0, sp0
        for k in range(1, H + 1):
            sp += min(max(tsp - sp, -SP_ACC * DT), SP_ACC * DT)
            mt = TURN_MUL * scang * min(sp / 4.8, 1.0) * DT
            da = wrap64(tgt - a)
            if k == 1 and force and (da < 0) != (force < 0):
                da = -da
            a += min(max(da, -mt), mt)
            v = sp * SPEED_MUL * DT
            x += math.cos(a) * v
            y += math.sin(a) * v
            if math.hypot(x - GRD, y - GRD) > R:
                return k
            for px, py, lim in stat:
                if math.hypot(px - x, py - y) < lim:
                    return k
            for mx, my, vx, vy, lim in mov:
                if math.hypot(mx + vx * k - x, my + vy * k - y) < lim:
                    return k
        return H + 1

    return roll, H, client_score(me, me.get("rsc", 0)) > MIN_BOOST_S


def shield_ref_table(snakes, i, offs, cfg, R, dm=0.0, force=None):
    """t[a][b] of the float64 mirror for heading offsets offs; force: {a: +-1} first-step turn for seam offsets."""
    roll, H, can_boost = shield_ref(snakes, i, cfg, R, dm)
    t = []
    for a, off in enumerate(offs):
        f = (force or {}).get(a, 0)
        t0 = roll(off, False, f)
        t.append([t0, roll(off, True, f) if can_boost else t0])
    return t


def shield_ref_select(t, H, probs, a_star, b_star):
    """Selection rules of the shield contract (float64 probabilities, like bot.js) -> (steer, boost 0/1)."""
    nS, b_star = len(probs), int(b_star)
    if t[a_star][b_star] > H:
        return a_star, b_star
    if b_star and t[a_star][0] > H:
        return a_star, 0
    for b in (0, 1):
        best = -1
        for a in range(nS):
            if t[a][b] > H and (best < 0 or probs[a] > probs[best]):
                best = a
        if best >= 0:
            return best, b
    ba, bb = -1, 0
    for b in (0, 1):
        for a in range(nS):
            if ba < 0 or t[a][b] > t[ba][bb] or (t[a][b] == t[ba][bb] and probs[a] > probs[ba]):
                ba, bb = a, b
    return ba, bb


def softmax64(xs):
    m = max(xs)
    p = [math.exp(x - m) for x in xs]
    z = sum(p)
    return [v / z for v in p]


def torch_turn(ang0, off):
    """Which way the torch shield's first rollout step turns for this (float32) heading and offset: +-1."""
    a, o = torch.tensor([ang0], dtype=torch.float32), torch.tensor([off], dtype=torch.float32)
    return 1 if float(wrap((a + o) - a)) >= 0 else -1


def corridor_sim():
    """Synthetic states where only boosting is safe (selection rule 4): we (snake 0) run down a corridor between two
    still bodies (snakes 1, 2) at boost speed with a boosting snake (3) right behind us: slowing down lets it catch us,
    any turn hits a wall. Env e varies the corridor half-width and the gap to the chaser."""
    P = 64
    s = SlitherSim(4, 4, P=P, R=4000.0, device=dev, seed=9)
    big = float(s.thr[40]) + 1.0  # sct 40: 40 body points
    for e, (w, gap) in enumerate([(35.0, 45.0), (38.0, 40.0), (33.0, 50.0), (40.0, 42.0)]):
        for n, (hx, hy, sp, S, spacing) in enumerate([(0.0, 0.0, BOOST_SP, 15.0, 24.0), (400.0, w, 5.79, big, 15.0),
                                                     (400.0, -w, 5.79, big, 15.0), (-gap, 0.0, BOOST_SP, 15.0, 24.0)]):
            s.head[e, n] = torch.tensor([hx, hy]); s.ang[e, n] = 0.0; s.sp[e, n] = sp; s.S[e, n] = S
            k = torch.arange(1, P + 1, device=dev, dtype=torch.float32)
            body = torch.stack([hx - k * spacing, torch.full_like(k, hy)], -1)  # body point k = 1..P along -x
            s.trail[e, n] = body.flip(0)  # points(): body k sits at trail[(tptr - (k - 1)) % P], tptr = P - 1
            s.tptr[e, n] = P - 1
    return s


crowd = SlitherSim(4, 24, R=1400.0, device=dev, seed=11, spawn_big=0.3)
crowd.spawn_big_max = 2500.0
crowd.reset()
for _ in range(150):  # a small crowded arena: bodies everywhere, the wall close
    o_ = crowd.obs(); s_, b_ = heuristic_action(o_); crowd.step(s_, b_)
crowd.obs()
out["shield"] = {"cfgs": SHIELD_CFGS, "eps": SHIELD_EPS, "ambig": AMBIG, "scenes": []}
cells = diff1 = diffn = unexplained = act_bad = act_boundary = cap_rows = rows_total = seam = 0
n_over = {N_STEER: 0, MACRO_ENCIRCLE + 1: 0}  # greedy rows
rule_cnt = [0] * 6
corr = corridor_sim()
for si, (name, s_sim, e2) in enumerate([(f"sim env {i}", sim, i) for i in range(sim.E)] + [(f"crowd env {i}", crowd, i) for i in range(crowd.E)]
                                       + [(f"corridor env {i}", corr, i) for i in range(corr.E)]):
    Ns, nS_max = s_sim.N, MACRO_ENCIRCLE + 1
    sc_snakes = snakes if s_sim is sim and e2 == 0 else client_snakes(s_sim, e2)
    gl = torch.Generator().manual_seed(100 + si)
    ls = torch.randn(Ns, nS_max, generator=gl) * 1.5
    ls[::4] = 0.0  # all-equal steering logits: ties go to the lowest index
    ls[2::8, MACRO_ENCIRCLE] = 4.0  # and some snakes that prefer ENCIRCLE
    lb = torch.randn(Ns, 2, generator=gl) * 1.5
    if s_sim is corr:  # the runner prefers a turn (index 5) without boost
        ls[0] = 0.0; ls[0, 5] = 3.0; lb[0] = torch.tensor([1.0, -1.0])
    mask = torch.zeros(s_sim.E, Ns, dtype=torch.bool, device=dev)
    mask[e2] = True
    R = float(s_sim.Rv[e2])
    enc64 = encircle_ref(sc_snakes)  # what bot.js computes
    enc32 = encircle_offsets(s_sim)[e2].tolist()  # what the torch shield uses
    offs64 = [[*ACT_OFFSETS, enc64[n]] for n in range(Ns)]
    seam_a = [[a for a, off in enumerate(offs64[n]) if abs(abs(wrap64(off)) - math.pi) < AMBIG] for n in range(Ns)]
    scene = {"name": name, "grd": GRD, "flux_grd": R, "snakes": sc_snakes, "steer_logits": ls.tolist(),
             "boost_logits": lb.tolist(), "results": []}
    for ci, cfg in enumerate(SHIELD_CFGS):
        ref_t = [shield_ref_table(sc_snakes, n, offs64[n], cfg, R) for n in range(Ns)]  # = bot.js, rounding included
        force = [{a: torch_turn(sc_snakes[n]["ang"], ACT_OFFSETS[a] if a < N_STEER else enc32[n]) for a in seam_a[n]}
                 for n in range(Ns)]
        ref_tf = [shield_ref_table(sc_snakes, n, offs64[n], cfg, R, force=force[n]) if force[n] else ref_t[n] for n in range(Ns)]
        for nS, greedy in ((N_STEER, True), (nS_max, True), (nS_max, False)):  # sampled (a*, b*): not always the argmax
            lsn, lbn = ls[:, :nS].to(dev), lb.to(dev)
            g1, g2 = (torch.Generator(device=dev).manual_seed(1000 * si + ci) for _ in range(2))
            st_, bo_, ov_, t_ = shield_choose(s_sim, mask, lsn, lbn, cfg, greedy=greedy, gen=g1, max_points=None)  # all points
            a_s, b_s = policy_choice(lsn, lbn, greedy=greedy, gen=g2)  # the same draws as inside shield_choose
            t_cap, H = shield_table(s_sim, mask, nS, cfg)  # the screen's default 512-point cap
            cap_rows += int((t_cap != t_).flatten(1).any(-1).sum())
            rows_total += Ns
            n_over[nS] += int(ov_.sum()) if greedy else 0
            tl = t_.tolist()
            res = {"cfg": ci, "n_steer": nS, "greedy": greedy, "H": H, "t": tl, "a_star": a_s.tolist(), "b_star": [int(v) for v in b_s.tolist()],
                   "steer": st_.tolist(), "boost": [int(v) for v in bo_.tolist()], "overridden": [bool(v) for v in ov_.tolist()],
                   "t_ref": [r[:nS] for r in ref_t], "ref_steer": [], "ref_boost": []}
            # self-check: torch (float32) vs the float64 mirror of bot.js (seam candidates turned torch's way)
            for n in range(Ns):
                probs = softmax64(ls[n, :nS].tolist())
                ra, rb = shield_ref_select(ref_t[n][:nS], H, probs, int(a_s[n]), int(b_s[n]))
                res["ref_steer"].append(ra); res["ref_boost"].append(rb)
                rt = ref_tf[n][:nS]
                seam += sum(tl[n][a] != ref_t[n][a] for a in seam_a[n] if a < nS)
                row_same, lo, hi = True, None, None
                for a in range(nS):
                    for b in range(2):
                        cells += 1
                        if tl[n][a][b] == rt[a][b]:
                            continue
                        row_same = False
                        d = abs(tl[n][a][b] - rt[a][b])
                        diff1 += d == 1
                        diffn += d > 1
                        if lo is None:  # bracket with the margin nudged both ways
                            lo = shield_ref_table(sc_snakes, n, offs64[n][:nS], cfg, R, +SHIELD_EPS, force[n])
                            hi = shield_ref_table(sc_snakes, n, offs64[n][:nS], cfg, R, -SHIELD_EPS, force[n])
                        if not lo[a][b] <= tl[n][a][b] <= hi[a][b]:
                            unexplained += 1
                            if unexplained <= 5:
                                print(f"  shield t mismatch {name} cfg {ci} snake {n} (a {a}, b {b}): torch {tl[n][a][b]} "
                                      f"ref {rt[a][b]} (margin -+{SHIELD_EPS}: {hi[a][b]}..{lo[a][b]})")
                fa, fb = shield_ref_select(rt, H, probs, int(a_s[n]), int(b_s[n]))
                if (fa, fb) != (int(st_[n]), int(bo_[n])):
                    if row_same:
                        act_bad += 1
                        if act_bad <= 5:
                            print(f"  shield choice mismatch {name} cfg {ci} n_steer {nS} snake {n}: torch ({int(st_[n])}, {int(bo_[n])}) ref ({fa}, {fb})")
                    else:
                        act_boundary += 1
                sa, sb = int(st_[n]), int(bo_[n])
                rule_cnt[1 if not ov_[n] else 2 if sa == int(a_s[n]) else 5 if tl[n][sa][sb] <= H else 4 if sb else 3] += 1
            scene["results"].append(res)
    out["shield"]["scenes"].append(scene)
ok = unexplained == 0 and act_bad == 0 and (diff1 + diffn) <= 0.01 * cells and cap_rows == 0
print(f"shield torch vs python mirror of bot.js: {cells} t cells, {diff1} off by 1, {diffn} off by more "
      f"({unexplained} not explained by a {SHIELD_EPS} px margin nudge); choices {act_bad} mismatches "
      f"(+{act_boundary} on boundary rows); 512-point cap changed {cap_rows}/{rows_total} rows {'OK' if ok else 'FAIL'}")
print(f"  coverage: {rows_total} shielded rows, greedy ones overridden {n_over[N_STEER]} (16-steer) / {n_over[MACRO_ENCIRCLE + 1]} "
      f"(17-steer); all: kept {rule_cnt[1]}, only boost dropped {rule_cnt[2]}, re-steered {rule_cnt[3]} (+{rule_cnt[4]} to a "
      f"boosting one), nothing safe {rule_cnt[5]}; "
      f"{seam} +-pi seam cells turn the other way in float64 (expected, see AMBIG)")
out["shield_ref_check"] = {"cells": cells, "off_by_1": diff1, "off_by_more": diffn, "unexplained": unexplained,
                           "choice_mismatch": act_bad, "choice_boundary": act_boundary, "cap_rows": cap_rows, "seam": seam}

# self-check 2: the step dispatch (index MACRO_ENCIRCLE -> encircle offset, 0..15 -> ACT_OFFSETS) and prev_off
g = torch.Generator(device=dev).manual_seed(1)
steer = torch.randint(0, MACRO_ENCIRCLE + 1, (sim.E, sim.N), device=dev, generator=g)
want = torch.where(steer == MACRO_ENCIRCLE, enc, torch.tensor(ACT_OFFSETS, device=dev)[steer.clamp(max=MACRO_ENCIRCLE - 1)])
_, dead, _ = sim.step(steer, torch.zeros(sim.E, sim.N, dtype=torch.bool, device=dev))  # after the dump: state no longer needed
step_err = float(torch.where(dead, 0.0, wrap(sim.prev_off - want).abs()).max())
print(f"step(steer={MACRO_ENCIRCLE}) realizes encircle_offsets in prev_off: max |diff| {step_err:.2e} "
      f"({int((steer == MACRO_ENCIRCLE).sum())} macro picks) {'OK' if step_err < 1e-5 else 'FAIL'}")
out["macro_step_err"] = step_err

json.dump(out, open(OUT, "w"))
print("dumped", len(snakes), "snakes", len(foods), "foods", len(out["enc_scenes"]), "extra encircle scenes",
      len(out["shield"]["scenes"]), "shield scenes ->", OUT)
