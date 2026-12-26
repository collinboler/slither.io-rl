"""Fine-tuning episodes that start from recorded real game states (ppo.py --scene-dir DIR --scene-frac F).

The simulator's states are not quite the real ones, so a share of each PPO batch starts from situations recorded in live games
(real_eval.py writes them to runs/death_scenes), often a few seconds before the agent died. The other snakes are either clones of
human players or replay their recorded paths until our snake changes the situation. One in --scene-holdout lives is never trained on."""
import math, os, random, sys, time, zlib
from collections import OrderedDict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from sim import (wrap, sector_of, vis_cell, DT, SPEED_MUL, BOOST_SP, MIN_BOOST_S, MSCPS, DELAY_P, K, R_NEAR, R_FAR,
    R_OWN, R_FOOD_NEAR, OWN_SKIP, OBS_V1, OBS_V2, N_STEER, score_tables)
from scene_bench import (load_scene, scene_files, is_censored, snake_state, body_trail, prep_scene, SceneSim, obs_me,
    fnum, finite_num, rec_ok, food_items, food_events, STEP_MS, ORB_SZ, PARK_S, MODE_OFF, MODE_KIN, MODE_HOLD,
    MODE_BC, MODE_CTL, rec_cols, apply_records, kin_prestep, kin_restore)
from ppo_model import dist, actor_input  # noqa: E402
from shield import shield_table, shield_select, shield_params, MAX_POINTS  # noqa: E402

RETRY_S = 60.0  # a scene file younger than this that fails to load is retried at the next scan (tester still writing)
FOOD_CACHE = OrderedDict()  # (path, start frame, T) -> food_plan result (LRU, FOOD_CACHE_MAX entries, ~10 KB each)
FOOD_CACHE_MAX = 20000
DEATH_LEAD = (2.0, 10.0)
HIST_S = 1.0  # censored scenes: start frames need this much recorded history
# Start frames whose outcome is already decided by artefacts are rejected (load_rec): our head closer to the arena wall
# than WALL_MARGIN (3 steps at boost speed: the action delay is 1-3 steps; the scene has one flux_grd for all frames, and
# real snakes were recorded alive at r > flux_grd for seconds) or already inside the sim's hit radius of another body
# (sim/real collision radius mismatch). Backstop: an env whose snake dies at a step < EARLY_STEPS is left out of the
# PPO batch entirely (counted: scene_early_drop).
WALL_MARGIN = 3 * BOOST_SP * SPEED_MUL * DT
EARLY_STEPS = 3
_THR = score_tables()[0].double()  # sim.py's score -> segment count table (SlitherSim.sct)
GAP_MS = 1600.0  # replay envs: record gaps longer than this remove a replayed snake (= scene_bench --gap-ms default)
OTHERS = ("bc", "replay", "mix")  # --scene-others
# Replay envs, divergence (module doc, REPLAY UNTIL DIVERGENCE): a replayed snake becomes reactive (BC, mortal) when its
# head comes within REACT_PX of the hit radius of our CURRENT body at a place where our RECORDED body was not (our body is
# closer to its head than the recorded body was by more than GHOST_TOL); TAIL_MS after its last record a holding snake
# becomes reactive too.
REACT_PX = 80.0  # --scene-replay-react-px (0 = never: replayed snakes pass through our body)
GHOST_TOL = 40.0
TAIL_MS = 1000.0  # --scene-replay-tail-ms (< 0 = hold to the end of the window, scene_bench --tail hold)


def split_dirs(specs):
    """--scene-dir values (repeatable, each a comma list) -> list of paths."""
    out = []
    for s in ([specs] if isinstance(specs, str) else specs or []):
        out += [x for x in (q.strip() for q in str(s).split(",")) if x]
    return out


def holdout_key(path, sc=None):
    """The unit of the train / held-out split: one LIFE (its mid scenes and its end share a split), i.e.
    "label|round(life_t0_ms)"; the file basename when the scene has no finite life_t0_ms (older recorders) or cannot be
    read."""
    if sc is None:
        try:
            sc = load_scene(path)
        except (OSError, ValueError, EOFError):
            sc = None
    t0 = sc.get("life_t0_ms") if isinstance(sc, dict) else None
    if finite_num(t0):
        return f"{sc.get('label')}|{int(round(float(t0)))}"
    return os.path.basename(path)


def is_holdout(path, k, sc=None):
    """Held out for evaluation: crc32(holdout_key) % k == 0 (k <= 0: nothing held out)."""
    return k > 0 and zlib.crc32(holdout_key(path, sc).encode()) % k == 0


def start_slack(tab, pts, R, P):
    """(wall slack, body slack) of our snake (row 0) in a start frame: R - |head|, and min over the other snakes' head
    and valid trail points of distance - (14.5 sc_j + 8 sc_me), with sc from S as the sim computes it (SlitherSim.sct /
    sc_of / points: valid points k <= min(sct, P)); < 0 = the sim kills us at the first step."""
    S = tab[:, 6].clamp(min=0)
    sct = (torch.searchsorted(_THR, S.contiguous(), right=True) - 1).clamp(1, MSCPS)
    sc = torch.clamp(1 + (sct.double() - 2) / 106, max=6.0)
    x, y = float(tab[0, 0]), float(tab[0, 1])
    body = float("inf")
    for j in range(1, tab.shape[0]):
        nv = min(int(sct[j]), P)
        p = pts[j][:nv].double()  # rows beyond the recorded ones repeat the last row (sim trail)
        d = math.hypot(float(tab[j, 0]) - x, float(tab[j, 1]) - y)
        if p.numel():
            d = min(d, float(torch.hypot(p[:, 0] - x, p[:, 1] - y).min()))
        body = min(body, d - (14.5 * float(sc[j]) + 8 * float(sc[0])))
    return R - math.hypot(x, y), body


# ====================================================================================================== scene library
class StartFrame:
    """One start frame: ids (ours first, then frame order), tab [n, 8] float64 (x, y, ang, wang, sp, sc, S, boost; sim
    coordinates), pts (per snake the float32 trail rows scene_bench.body_trail gives: the recorded points, or the full
    steady shape when none were recorded; rows beyond len are the last row repeated), our recorded act, me_id, lead."""
    __slots__ = ("fi", "ids", "tab", "pts", "act_off", "act_boost", "me_id", "lead", "n_frame")


class SceneRec:
    """One scene for training: frames as prep_scene keeps them (t list), start frames, food items / presence /
    removals (see food_plan)."""


def _frames(sc):
    """prep_scene's frame preamble: (grd, R, t_end, frames) or a reason string."""
    grd = fnum(sc.get("grd"))
    R = fnum(sc.get("flux_grd")) or grd * 0.98
    t_end = fnum(sc.get("t_end_ms"), float("nan"))
    if not R > 0 or not math.isfinite(t_end):
        return "no flux_grd / grd or t_end_ms"
    fr = []
    for f in sc.get("frames") or []:  # usable frames, with only the usable snake records (finite heads)
        if not isinstance(f, dict) or not finite_num(f.get("t")):
            continue
        sn = [s for s in (f.get("snakes") or []) if rec_ok(s)]
        if sn:
            fr.append(dict(f, snakes=sn))
    fr.sort(key=lambda f: f["t"])
    fr = [f for f in fr if f["t"] <= t_end + 1.0]
    if any(f.get("lag") for f in fr):
        fr = [f for q, f in enumerate(fr) if not f.get("lag") or q == 0 or q == len(fr) - 1]
    if len(fr) < 2:
        return "fewer than 2 frames"
    return grd, R, t_end, fr


def _me_id(sc, f):
    """Our id in frame f, as prep_scene picks it for k0 = f (None when we are not in the frame)."""
    ids = {s.get("id") for s in f["snakes"]}
    me = sc.get("me_id", f.get("me_id"))
    if me in ids:
        return me
    me = f.get("me_id")
    return me if me in ids else None


def load_rec(path, P, n_max, lead=DEATH_LEAD, hist_s=HIST_S, start_bias=0.0, sc=None):
    """Scene file (or its already loaded dict sc) -> (SceneRec, None) or (None, reason). n_max: slots per env (ours +
    the nearest n_max - 1 others)."""
    if sc is None:
        try:
            sc = load_scene(path)
        except (OSError, ValueError, EOFError) as ex:
            return None, f"unreadable: {type(ex).__name__}"
    if not isinstance(sc, dict):
        return None, "bad scene: not a JSON object"
    try:
        return _load_rec(sc, path, P, n_max, lead, hist_s, start_bias)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as ex:
        return None, f"bad scene: {type(ex).__name__}: {str(ex)[:60]}"


def _load_rec(sc, path, P, n_max, lead, hist_s, start_bias):
    got = _frames(sc)
    if isinstance(got, str):
        return None, got
    grd, R, t_end, fr = got
    rec = SceneRec()
    rec.path, rec.name = path, os.path.basename(path)
    rec.censored = is_censored(sc)
    rec.kind = "mid" if rec.censored else "death"
    rec.R, rec.grd, rec.t_end = R, grd, t_end
    rec.t = [float(f["t"]) for f in fr]
    nF = rec.nF = len(fr)
    lo, hi = lead
    # start frames
    starts = []
    rec.n_rejected = 0  # start frames rejected by start_slack (wall / body overlap)
    for fi, f in enumerate(fr):
        ld = (t_end - rec.t[fi]) / 1000.0
        ok = (lo <= ld <= hi) if rec.kind == "death" else (rec.t[fi] - rec.t[0] >= hist_s * 1000.0)
        if not ok:
            continue
        me = _me_id(sc, f)
        if me is None:
            continue
        S = StartFrame()
        S.fi, S.me_id, S.lead = fi, me, ld
        seen, rows = set(), []
        for s in f["snakes"]:
            sid = s.get("id")
            if sid is None or sid in seen:
                continue
            seen.add(sid)
            rows.append((sid, s))
        rows.sort(key=lambda r: r[0] != me)  # ours first, the others keep their frame order (stable sort)
        S.n_frame = len(rows)
        sts = [snake_state(s, grd) for _, s in rows]
        if len(rows) > n_max:  # keep ours + the nearest n_max - 1 others (distance from our head to their body)
            mx, my = sts[0]["x"], sts[0]["y"]
            dd = []
            for q, st in enumerate(sts[1:], 1):
                raw = st["pts"]
                xs = torch.tensor([st["x"]] + [raw[k] - grd for k in range(0, len(raw) - 1, 2)], dtype=torch.float64)
                ys = torch.tensor([st["y"]] + [raw[k + 1] - grd for k in range(0, len(raw) - 1, 2)], dtype=torch.float64)
                dd.append((float(torch.hypot(xs - mx, ys - my).min()) - 14.5 * st["sc"], q))
            keep = {0} | {q for _, q in sorted(dd)[: n_max - 1]}
            rows = [r for q, r in enumerate(rows) if q in keep]
            sts = [st for q, st in enumerate(sts) if q in keep]
        S.ids = [r[0] for r in rows]
        S.tab = torch.tensor([[st["x"], st["y"], st["ang"], st["wang"], st["sp"], st["sc"], st["S"], float(st["boost"])]
                              for st in sts], dtype=torch.float64)
        S.pts = []
        for st in sts:
            n = min(len(st["pts"]) // 2, P)
            tr = body_trail(st, P).float()  # scene_bench's trail (float64 -> float32 exactly as apply_events casts it)
            S.pts.append(tr[:n].clone() if n else tr)
        w_sl, b_sl = start_slack(S.tab, S.pts, R, P)
        if w_sl < WALL_MARGIN or b_sl < 0:
            rec.n_rejected += 1
            continue
        a = f.get("act") or {}
        S.act_off = math.remainder(fnum(a.get("steer_off")), 2 * math.pi) if isinstance(a, dict) else 0.0
        S.act_boost = bool(a.get("boost")) if isinstance(a, dict) else False
        starts.append(S)
    if not starts:
        return None, ("no start frame (death: none %g..%g s before the end; censored: none with %g s history; %d rejected: "
                      "wall / body overlap)" % (lo, hi, hist_s, rec.n_rejected))
    rec.starts = starts
    rec.weights = [math.exp(-start_bias * (S.lead - lo)) if rec.kind == "death" else 1.0 for S in starts]
    # our recorded head per frame for the candidate me ids (food removal rule)
    mids = {S.me_id for S in starts}
    rec.me_id = sc.get("me_id") if sc.get("me_id") in mids else starts[0].me_id
    rec.me_xy = {m: {} for m in mids}
    for fi, f in enumerate(fr):
        for s in f["snakes"]:
            sid = s.get("id")
            if sid in rec.me_xy and fi not in rec.me_xy[sid]:
                st = snake_state(s, grd)
                rec.me_xy[sid][fi] = (st["x"], st["y"], st["sc"])
    # food: scene_bench.food_items over every frame (items keyed by the rounded (x, y, sz)), kept compact: items
    # [n, 3] float64, per frame the sorted item indices (None: the frame has no food list)
    items, pres = food_items(fr, grd)
    rec.n_items = len(items)
    rec.items = torch.tensor(items, dtype=torch.float64).view(-1, 3)
    rec.pres = [None if q is None else torch.tensor(sorted(q), dtype=torch.int32) for q in pres]
    return rec, None


def food_plan(rec, S, T):
    """Food events of an episode starting at start frame S for steps < T, exactly as scene_bench schedules them for
    k0 = S.fi: frame steps quantized from the start (a frame on an already used step is dropped, like prep_scene), then
    scene_bench.food_events on those frames (our recorded head from them). Returns (steps [m], item [m], add [m] bool)
    in schedule order (item = index into rec.items). Cached (LRU) per (scene, start frame, T)."""
    key = (rec.path, S.fi, T)
    got = FOOD_CACHE.get(key)
    if got is not None:
        FOOD_CACHE.move_to_end(key)
        return tuple(x.long() if x.dtype != torch.bool else x for x in got)
    t, f = rec.t, S.fi
    kept, steps = [f], [0]
    for g in range(f + 1, rec.nF):
        i = int(round((t[g] - t[f]) / STEP_MS))
        if i <= steps[-1]:
            continue
        if i >= T:  # events at a frame depend only on the frames before it
            break
        kept.append(g)
        steps.append(i)
    pres = [None if rec.pres[g] is None else set(rec.pres[g].tolist()) for g in kept]
    mxy = rec.me_xy.get(S.me_id, {})
    me = {q: mxy[g] for q, g in enumerate(kept) if g in mxy}
    fev = food_events([tuple(v) for v in rec.items.tolist()], pres, steps, me)
    st = torch.tensor([e[0] for e in fev], dtype=torch.long)
    it = torch.tensor([e[1] for e in fev], dtype=torch.long)
    ad = torch.tensor([e[2] > 0 for e in fev], dtype=torch.bool)
    small = torch.int16 if rec.n_items < 32768 and T < 32768 else torch.int32
    FOOD_CACHE[key] = (st.to(small), it.to(small), ad)
    while len(FOOD_CACHE) > FOOD_CACHE_MAX:
        FOOD_CACHE.popitem(last=False)
    return st, it, ad


# ====================================================================================================== replay plans
def replay_plan(sc, path, fi, ids, N, W, P, gap_ms=GAP_MS):
    """The log replay of the other snakes for an episode starting at frame fi (index into _frames(sc)) = scene_bench's
    --others replay preparation (prep_scene with k0 = that frame: kin_pos / kin_ang / kin_sp / kin_S / mode / hold /
    events) for steps 0..W-1, compact and on the CPU. ids = the env's start-frame slots (StartFrame.ids: ours first, then
    the kept others); a snake that only appears after the start frame gets the next free slot < N in first-appearance
    order (more of them than free slots: the ones whose recorded heads come closest to our recorded head during the
    window are kept, the others dropped, counted); a start-frame snake left out by the nearest-others cap stays out (as in the bc
    envs). prep_scene runs on the frames from fi up to the first one more than W + gap + 1 steps later (food lists and
    lag flags stripped: the lag filter already ran in _frames, food comes from food_plan): a record at a step < W is
    linked to its successor (<= gap steps later) exactly as in the full scene, so every array / event at a step < W is
    the full prep's (self-test). Returns (plan dict, None) or (None, reason)."""
    got = _frames(sc)
    if isinstance(got, str):
        return None, got
    grd, R, t_end, fr = got
    if not 0 <= fi < len(fr) - 1:
        return None, "start frame out of range"
    t0 = float(fr[fi]["t"])
    cut = t0 + (W + int(round(gap_ms / STEP_MS)) + 1) * STEP_MS
    sub = []
    for f in fr[fi:]:
        sub.append({k: v for k, v in f.items() if k not in ("foods", "lag")})
        if f["t"] > cut:
            break
    p, why = prep_scene(dict(sc, frames=sub), os.path.basename(path), (t_end - t0) / 1000.0, (W + 2) * DT, P, gap_ms)
    if p is None:
        return None, why
    if p.ids[0] != ids[0]:
        return None, "our snake differs from the start frame's"
    where = {sid: q for q, sid in enumerate(ids)}
    late = [j for j in range(p.N) if 0 < int(p.first[j]) < W - 1]  # snakes entering during the episode
    free = N - len(ids)
    if len(late) > free:  # not all fit: keep those whose recorded heads come closest to our recorded head
        on = p.mode[:, :W] != MODE_OFF
        d = (p.kin_pos[late, :W] - p.kin_pos[None, 0, :W]).norm(dim=-1)
        d = torch.where(on[late] & on[None, 0], d, torch.full_like(d, float("inf"))).amin(-1)
        keep = set(sorted(late, key=lambda j: (float(d[late.index(j)]), j))[:max(0, free)])
    else:
        keep = set(late)
    src, slots, dropped, nxt = [], [], len(late) - len(keep), len(ids)
    for j, sid in enumerate(p.ids):
        f0 = int(p.first[j])
        if f0 == 0:
            if sid not in where:
                continue  # left out by the nearest-others cap at the start frame (bc envs leave it out too)
            q = where[sid]
        elif j in keep:  # next free slot, in first-appearance order
            q, nxt = nxt, nxt + 1
        else:
            continue  # appears after the episode, or dropped (no slot left)
        src.append(j)
        slots.append(q)
    J = torch.tensor(src, dtype=torch.long)
    row = {j: k for k, j in enumerate(src)}
    ev = [(i, row[j], kind == "act", st) for i in sorted(p.events) if i < W for (j, kind, st) in p.events[i] if j in row]
    trs, cnt = [], []
    for _, _, _, st in ev:  # body_trail rows (float32, as apply_events casts them); rows beyond the recorded ones repeat
        n = min(len(st["pts"]) // 2, P)  # the last one, so only the recorded rows are kept (all P: the spawn shape)
        tr = body_trail(st, P).float()
        trs.append(tr[:n] if n else tr)
        cnt.append(len(trs[-1]))
    plan = {"ids": [p.ids[j] for j in src], "slot": torch.tensor(slots, dtype=torch.long),
            "pos": p.kin_pos[J, :W].float(), "ang": p.kin_ang[J, :W].float(), "sp": p.kin_sp[J, :W].clone(),
            "S": p.kin_S[J, :W].clone(), "mode": p.mode[J, :W].clone(), "hold_ang": p.hold_ang[J].float(),
            "hold_boost": p.hold_boost[J].clone(), "dropped": dropped, "i_end": int(p.i_end), "censored": bool(p.censored),
            "ev_step": torch.tensor([e[0] for e in ev], dtype=torch.long),
            "ev_row": torch.tensor([e[1] for e in ev], dtype=torch.long),
            "ev_act": torch.tensor([e[2] for e in ev], dtype=torch.bool),
            "ev_cols": rec_cols([e[3] for e in ev], "cpu").view(-1, 7),
            "ev_cnt": torch.tensor(cnt, dtype=torch.long),
            "ev_pts": torch.cat(trs) if trs else torch.zeros(0, 2)}
    return plan, None


def _plan_worker_init():
    """Plan worker start: 1 thread, the lowest CPU priority (absolute: a worker forked from a reniced trainer must not
    inherit e.g. nice -15 + 10 = -5, above the real-game testers), and death with the trainer (Linux PR_SET_PDEATHSIG:
    no orphaned workers holding a copy of the trainer's memory)."""
    torch.set_num_threads(1)
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 19)  # scene preparation must never slow the training process (or testers)
    except (OSError, AttributeError):
        pass
    if sys.platform.startswith("linux"):
        try:
            import ctypes, signal
            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL), 0, 0, 0)  # PR_SET_PDEATHSIG = 1
        except (OSError, AttributeError):
            pass
    if os.getppid() == 1:  # the trainer died before the prctl above
        os._exit(0)


def _plan_noop(_=None):
    return os.getpid()


def plan_job(jobs):
    """[(path, fi, ids, N, W, P, gap_ms)] -> pickled [(plan | None, reason)] (worker process; the standard pickler, see
    scene_bench.prep_file_bytes). Jobs of one scene file share one load. Any error of a job fails that job only (its env
    then runs with the BC others)."""
    import pickle
    out, cache = [], {}
    for path, fi, ids, N, W, P, gap in jobs:
        try:
            if path not in cache:
                cache = {path: load_scene(path)}
            sc = cache[path]
            out.append(replay_plan(sc, path, fi, ids, N, W, P, gap) if isinstance(sc, dict) else (None, "bad scene"))
        except Exception as ex:  # noqa: BLE001 (a bad scene file must never end a training run)
            cache = {}
            out.append((None, f"{type(ex).__name__}: {str(ex)[:60]}"))
    return pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL)


class ReplayPlanner:
    """Builds replay plans in worker processes (workers > 0; fork, so a training script without a __main__ guard is not
    re-executed; the workers only touch the CPU), or inline (workers 0). submit(jobs) -> handle; collect(handle) -> list
    of (plan | None, reason) in job order. SceneTrainer submits the NEXT update's jobs before rolling out the current
    one, so the preparation overlaps the GPU work.
    start=True forks the workers now: ppo.py builds the planner right after parsing its arguments, before CUDA and the
    arena exist, so each worker is a copy of a small process (forking at the first rollout copied the whole trainer:
    up to ~2 GB more host RAM once the trainer rewrites its pages). gc.freeze() before that fork keeps the garbage
    collector from un-sharing the inherited objects. A broken pool (a worker killed, e.g. by the OOM killer) never ends
    the run: that update's plans fail (their envs run with the BC others), the pool is rebuilt (counted: rebuilds)."""

    def __init__(self, workers=0, chunk=8, start=False):
        self.workers, self.chunk = int(workers), max(1, int(chunk))
        self.pool, self.rebuilds = None, 0
        self._make_pool(freeze=start)
        if start and self.pool is not None:
            try:  # one trivial job per worker: the fork happens now (all workers at once: fork context)
                list(self.pool.map(_plan_noop, range(self.workers)))
            except Exception:  # noqa: BLE001
                self._broken()

    def _make_pool(self, freeze=False):
        import multiprocessing as mp
        self.pool = None
        if self.workers > 0 and "fork" in mp.get_all_start_methods():
            import concurrent.futures as cf
            if freeze:
                import gc
                gc.collect()
                gc.freeze()
            self.pool = cf.ProcessPoolExecutor(self.workers, mp_context=mp.get_context("fork"),
                                               initializer=_plan_worker_init)

    def _broken(self):
        """Drop a broken pool and start a new one (its workers fork from the current process)."""
        self.close()
        self.rebuilds += 1
        self._make_pool()

    def submit(self, jobs):
        if self.pool is None:
            return ("inline", jobs)
        order = sorted(range(len(jobs)), key=lambda q: (jobs[q][0], q))  # one scene's jobs together: one load
        parts = [order[q:q + self.chunk] for q in range(0, len(order), self.chunk)]
        for attempt in range(2):
            try:
                return ("pool", len(jobs), [(ix, self.pool.submit(plan_job, [jobs[q] for q in ix])) for ix in parts])
            except Exception as ex:  # noqa: BLE001 (BrokenProcessPool, RuntimeError after shutdown, ...)
                why = f"planner {type(ex).__name__}"
                self._broken()
                if self.pool is None:
                    break
        return ("failed", len(jobs), why)

    def collect(self, h):
        import pickle
        if h[0] == "inline":
            return pickle.loads(plan_job(h[1]))
        if h[0] == "failed":
            return [(None, h[2])] * h[1]
        out, broken = [None] * h[1], False
        for ix, fut in h[2]:
            try:
                got = pickle.loads(fut.result())
            except Exception as ex:  # noqa: BLE001 (a worker died: BrokenProcessPool; cancelled; unpicklable)
                got = [(None, f"planner {type(ex).__name__}")] * len(ix)
                broken = True
            for q, r in zip(ix, got):
                out[q] = r
        if broken:
            self._broken()
        return out

    def close(self):
        if self.pool is not None:
            try:
                self.pool.shutdown(wait=False, cancel_futures=True)
            except Exception:  # noqa: BLE001
                pass
            self.pool = None


class SceneLibrary:
    """Training scenes of --scene-dir (held-out ones are only listed). scan() loads new files; draw() samples
    (rec, start frame) pairs."""

    def __init__(self, dirs, holdout_k=5, P=400, n_max=24, lead=DEATH_LEAD, hist_s=HIST_S, start_bias=0.0,
                 max_files=0, mid_share=-1.0, log=print):
        self.dirs, self.k, self.P, self.n_max = list(dirs), int(holdout_k), int(P), int(n_max)
        self.lead, self.hist_s, self.start_bias, self.max_files = tuple(lead), hist_s, start_bias, int(max_files)
        self.mid_share, self.log = mid_share, log
        self.recs, self.holdout, self.bad, self.done = {}, set(), {}, set()

    def scan(self):
        """Load files not seen yet; returns the number of new training scenes."""
        new, t0 = 0, time.time()
        for fn in scene_files(self.dirs):
            if fn in self.done:
                continue
            try:
                sc, why = load_scene(fn), None
            except (OSError, ValueError, EOFError) as ex:
                sc, why = None, f"unreadable: {type(ex).__name__}"
            if sc is not None and is_holdout(fn, self.k, sc if isinstance(sc, dict) else None):
                self.holdout.add(fn)
                self.done.add(fn)
                continue
            rec = None
            if sc is not None:
                rec, why = load_rec(fn, self.P, self.n_max, self.lead, self.hist_s, self.start_bias, sc=sc) \
                    if isinstance(sc, dict) else (None, "bad scene: not a JSON object")
            if rec is None:
                try:
                    young = time.time() - os.path.getmtime(fn) < RETRY_S
                except OSError:
                    young = False
                if young and why.startswith("unreadable"):
                    continue  # probably still being written: retry at the next scan
                self.bad[fn] = why
            else:
                self.recs[fn] = rec
                new += 1
            self.done.add(fn)
        if self.max_files > 0 and len(self.recs) > self.max_files:  # keep the newest files
            def mt(p):
                try:
                    return os.path.getmtime(p)
                except OSError:
                    return 0.0
            for fn in sorted(self.recs, key=mt)[: len(self.recs) - self.max_files]:
                del self.recs[fn]
        if new:
            self.log(f"scenes: +{new} training scenes in {time.time() - t0:.1f} s -> {self.summary()}")
        return new

    def summary(self):
        nd = sum(r.kind == "death" for r in self.recs.values())
        ns = sum(len(r.starts) for r in self.recs.values())
        nr = sum(r.n_rejected for r in self.recs.values())
        return (f"{len(self.recs)} training ({nd} death, {len(self.recs) - nd} censored/mid; {ns} start frames, {nr} "
                f"rejected: wall / body overlap), "
                f"{len(self.holdout)} held out, {len(self.bad)} unusable")

    def write_holdout(self, out_dir):
        if not out_dir:
            return
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "scene_holdout.txt"), "w") as f:
            f.write("".join(os.path.basename(p) + "\n" for p in sorted(self.holdout)))

    def draw(self, n, rng):
        """n (rec, StartFrame) pairs: a training scene (uniform, or censored with probability mid_share when both kinds
        exist), then a start frame by its weight."""
        recs = list(self.recs.values())
        if not recs:
            return []
        deaths = [r for r in recs if r.kind == "death"]
        mids = [r for r in recs if r.kind != "death"]
        out = []
        for _ in range(n):
            if 0 <= self.mid_share <= 1 and deaths and mids:
                r = rng.choice(mids if rng.random() < self.mid_share else deaths)
            else:
                r = rng.choice(recs)
            out.append((r, rng.choices(r.starts, weights=r.weights)[0]))
        return out


# ====================================================================================================== batched sim
class TrainSceneSim(SceneSim):
    """SceneSim + the encircle potential for slot 0 (ArenaSim.encircle_potential's formula with every other snake as a
    neighbour, distances from the current points instead of ArenaSim's neighbour lists refreshed every nbr_every steps).
    Replay envs (SceneEnvs._modes): immortal [E, N] = their snakes while REPLAYED (KIN / HOLD), which NEVER die (no hit on
    any body incl. ours, no wall death, no death orbs, no respawn: a counterfactual kill would credit us for a snake that
    dodged in reality; once one turns reactive (BC) it is mortal like any BC snake), and enc_on [E] scales the encircle
    potential (0 in replay envs). Both None = SceneSim exactly."""
    immortal = None
    enc_on = None
    saved = 0  # deaths of immortal snakes suppressed (tensor once counted; self-test diagnostics)

    def collide(self, pts, valid, sc, chunk=1 << 24):
        hit = super().collide(pts, valid, sc, chunk)
        if self.immortal is None:
            return hit
        self._hit_imm = hit.any(-1) & self.immortal  # (counted in step)
        return hit & ~self.immortal[:, :, None]

    def drop_orbs(self, dead, pts, valid, quit_=None):
        if self.immortal is not None:
            dead = dead & ~self.immortal
        super().drop_orbs(dead, pts, valid, quit_)

    def respawn(self, mask, safe=True):
        if self.immortal is not None:
            mask = mask & ~self.immortal
        return super().respawn(mask, safe)

    def step(self, steer_idx, boost):
        rew, dead, info = super().step(steer_idx, boost)
        if self.immortal is not None:  # left: the wall test of SlitherSim.step (hits are already masked in collide)
            self.saved = self.saved + ((dead & self.immortal) | self._hit_imm).sum()
            dead = dead & ~self.immortal
            info["dead"] = dead
        return rew, dead, info

    def encircle_potential(self, pts, valid):
        E, N = self.E, self.N
        samp, sv = pts[:, :, ::8], valid[:, :, ::8]  # coarse body samples (incl. head), as ArenaSim.update_nbrs
        d = (self.head[:, 0, None, None] - samp).norm(dim=-1)  # E, N, S
        nd = torch.where(sv, d, torch.full_like(d, 1e9)).amin(-1)[:, None, 1:]  # E, 1, N-1 (= ArenaSim nbr_d)
        th = self.head[:, None, 1:]  # E, 1, N-1, 2
        sct = self.sct(); sc = self.sc_of(sct)
        rel = pts[:, :1, None] - th[:, :, :, None]  # E, 1, N-1, P1, 2
        dist_ = rel.norm(dim=-1)
        ring = (250 + 60 * sc[:, None, 1:])[..., None]
        inring = valid[:, :1, None] & (dist_ < ring)
        b = torch.floor((torch.atan2(rel[..., 1], rel[..., 0]) + math.pi) / (2 * math.pi) * 16).long().clamp_(0, 15)
        cov = torch.zeros(E, 1, N - 1, 16, device=self.dev).scatter_reduce_(3, b, inring.float(), "amax").mean(-1)
        St = self.S[:, None, 1:]
        smaller = St < 0.8 * self.S[:, :1, None]
        near = nd < 1500
        val = (self.U(St) - self.U(torch.full_like(St, 10.5))).clamp(min=0)
        self.last_cov = (cov * smaller * near).amax(-1)
        if self.enc_on is not None:  # replay envs: no encircle shaping (their snakes cannot be killed)
            return (cov * val * smaller * near).amax(-1) * self.enc_on[:, None]
        return (cov * val * smaller * near).amax(-1)  # E, 1


@torch.no_grad()
def bc_obs_rows(sim, e, n, pts, valid, sct, sc, chunk=1 << 22):
    """v1 observation [R, OBS_V1] of the snakes (e[r], n[r]) (active ones; an inactive slot has no valid points and a
    masked head) = scene_bench.obs_v1_rows(sim, ...)[e, n] with the same float operations, but only over what counts:
    (row, snake) pairs of snakes with valid points, each pair over its valid point prefix (pairs sorted by length and
    processed in chunks of the longest one, like SlitherSim.far_obs), active heads, and each env's live food packed
    (in scenes ~10 of 24 slots are active, ~70 of 401 points valid, ~600 of 6000 food slots live: ~20x less work).
    Food sums may differ from obs_v1_rows in float summation order only."""
    E, N, P1 = pts.shape[:3]
    R, dev = e.numel(), pts.device
    head, angA, S, sp = sim.head, sim.ang, sim.S, sim.sp
    hx, hy, ang = head[e, n, 0], head[e, n, 1], angA[e, n]
    nv = valid.sum(-1)  # valid points are a prefix (points() masks by k <= nval and by act)
    # --- bodies: pairs (row, snake j with valid points); own body (j = n) feeds f_own only, from k >= OWN_SKIP
    pr, pj = (nv[e] > 0).nonzero(as_tuple=True)
    L, srt = nv[e[pr], pj].sort(descending=True)
    pr, pj, L = pr[srt], pj[srt], L.tolist()
    f_near = torch.zeros(R * K, device=dev)
    f_far = torch.zeros(R * K, device=dev)
    f_own = torch.zeros(R * K, device=dev)
    i = 0
    while i < len(L):
        w = L[i]
        j_ = min(len(L), i + max(1, chunk // w))
        r_, o_ = pr[i:j_], pj[i:j_]
        i = j_
        ee = e[r_]
        p = pts[ee, o_, :w]  # c, w, 2
        vm = valid[ee, o_, :w]
        dx = p[..., 0] - hx[r_, None]
        dy = p[..., 1] - hy[r_, None]
        d = torch.sqrt(dx * dx + dy * dy)
        sec = sector_of(dx, dy, ang[r_, None])
        ds = (d - 14.5 * sc[ee, o_][:, None]).clamp(min=0)
        own = (o_ == n[r_])[:, None]
        enemy = vm & ~own
        mine = vm & own & (sim.karange[:w] >= OWN_SKIP)[None]
        idx = (r_[:, None] * K + sec).view(-1)
        f_near.scatter_reduce_(0, idx, torch.where(enemy, (1 - ds / R_NEAR).clamp(0, 1), 0.0).view(-1), "amax")
        f_far.scatter_reduce_(0, idx, torch.where(enemy, (1 - ds / R_FAR).clamp(0, 1), 0.0).view(-1), "amax")
        f_own.scatter_reduce_(0, idx, torch.where(mine, (1 - ds / R_OWN).clamp(0, 1), 0.0).view(-1), "amax")
    # --- heads: pairs (row, active snake j != row)
    hr, hj = (sim.act[e] & (torch.arange(N, device=dev)[None] != n[:, None])).nonzero(as_tuple=True)
    he = e[hr]
    hdx = head[he, hj, 0] - hx[hr]
    hdy = head[he, hj, 1] - hy[hr]
    hd = torch.sqrt(hdx * hdx + hdy * hdy)
    hsec = sector_of(hdx, hdy, ang[hr])
    hprox = (1 - hd / R_FAR).clamp(0, 1)
    to_me = torch.atan2(-hdy, -hdx)
    approach = torch.cos(angA[he, hj] - to_me).clamp(min=0) * (sp[he, hj] / BOOST_SP)
    bigger = hprox * torch.sigmoid(torch.log(S[he, hj] / S[e[hr], n[hr]]))
    hidx = hr * K + hsec
    f_head = torch.zeros(R * K, device=dev).scatter_reduce_(0, hidx, hprox, "amax")
    f_threat = torch.zeros(R * K, device=dev).scatter_reduce_(0, hidx, hprox * approach, "amax")
    f_big = torch.zeros(R * K, device=dev).scatter_reduce_(0, hidx, bigger, "amax")
    # --- food: each env's live items packed first
    live = sim.food_val > 0
    cnt = live.sum(1)
    Lf = max(1, int(cnt.max()))
    order = torch.sort((~live).to(torch.uint8), dim=1, stable=True).indices[:, :Lf]
    fpos = sim.food_pos.gather(1, order[..., None].expand(-1, -1, 2))
    fval = torch.where(torch.arange(Lf, device=dev)[None] < cnt[:, None], sim.food_val.gather(1, order), 0.0)
    fp, fv = fpos[e], fval[e]  # R, Lf
    fdx = fp[..., 0] - hx[:, None]
    fdy = fp[..., 1] - hy[:, None]
    fd = torch.sqrt(fdx * fdx + fdy * fdy)
    fsec = sector_of(fdx, fdy, ang[:, None])
    if sim.food_vis is not None:
        V = int(sim.food_vis)
        kn = ((vis_cell(fp[..., 0]) - vis_cell(hx)[:, None]).abs() <= V) & ((vis_cell(fp[..., 1]) - vis_cell(hy)[:, None]).abs() <= V)
        fv = torch.where(kn, fv, 0.0)
    fnear = torch.where(fd < R_FOOD_NEAR, fv, 0.0)
    ffar = torch.where((fd >= R_FOOD_NEAR) & (fd < R_FAR), fv * (1 - fd / R_FAR), 0.0)
    food_n = torch.log1p(torch.zeros(R, K, device=dev).scatter_add_(1, fsec, fnear) / 5)
    food_f = torch.log1p(torch.zeros(R, K, device=dev).scatter_add_(1, fsec, ffar) / 20)
    # --- wall, scalars
    Rv = sim.Rv[e]
    ra = ang[:, None] + sim.kang
    ux, uy = ra.cos(), ra.sin()
    pu = hx[:, None] * ux + hy[:, None] * uy
    pp = (hx * hx + hy * hy)[:, None]
    t = -pu + torch.sqrt((pu * pu - (pp - Rv[:, None] ** 2)).clamp(min=0))
    f_wall = (1 - t / R_FAR).clamp(0, 1)
    r = head[e, n].norm(dim=-1)
    scm, Sm = sc[e, n], S[e, n]
    scal = torch.stack([torch.log(Sm) / 10, scm / 6, sct[e, n].float() / MSCPS, sp[e, n] / BOOST_SP,
                        sim.q_boost[e, n, -1].float(), (Sm > MIN_BOOST_S).float(), 0.13 + 0.87 * ((7 - scm) / 6) ** 2,
                        (1 - (Rv - r) / R_FAR).clamp(0, 1), torch.sin(sim.prev_off[e, n]), torch.cos(sim.prev_off[e, n])], -1)
    v = lambda x: x.view(R, K)
    return torch.cat([v(f_near), v(f_far), v(f_head), v(f_threat), v(f_big), food_n, food_f, f_wall, v(f_own), scal], -1)


class BCDriver:
    """The other snakes of the scene envs: ppo.py's Humanlike (sampled steer / boost, its boost hold) with its collision
    shield applied only to the active rows that can possibly need it. A row is left out of shield.shield_table only when
    no candidate move can hit anything within the lookahead (a lower bound on every distance from its observation /
    state, see need_shield), where the shield keeps the policy's own choice (rule 1): the result equals Humanlike's
    shield over all rows (self-test). Inactive rows are not shielded (they are parked and inert)."""

    def __init__(self, hl):
        self.hl = hl
        self.cfg = hl.shield  # applied here instead of inside hl.act
        hl.shield = None
        self.n_rows = self.n_shield = 0

    def reset(self):
        self.hl.held, self.hl.tgt = None, None
        if hasattr(self.hl, "m_tgt"):  # --humanlike-mouse state
            self.hl.m_tgt = self.hl.m_age = self.hl.m_cmd = None
        if getattr(self.hl, "att", None) is not None:  # attack-conditioned clone: new attacker draws
            self.hl.att.reset()

    def need_shield(self, sim, e, n, o, park):
        """bool [R]: rows where some candidate may hit a body / moving head / the wall within the shield horizon."""
        H, margin = shield_params(self.cfg)
        sp0 = sim.sp[e, n]
        reach = H * torch.clamp(sp0, min=BOOST_SP) * SPEED_MUL * DT + 1.0  # = shield_table's bound on our head's travel
        sc_me = sim.sc_of(sim.sct()[e, n])
        # static points: obs f_far = clamp(1 - ds / R_FAR) per sector -> every ds >= R_FAR (1 - max f_far) (1 px slack)
        ds_lb = R_FAR * (1 - o[:, K:2 * K].amax(-1)) - 1.0
        stat = ds_lb < reach + 8 * sc_me + margin
        # moving heads (straight on at their speed): active ones from f_head, parked (inactive) ones at the park spot
        vj = float(sim.sp.max()) * SPEED_MUL * DT
        lim_h = reach + H * vj + 14.5 * 6.0 + 8 * sc_me + margin + 1.0
        heads = R_FAR * (1 - o[:, 2 * K:3 * K].amax(-1)) - 1.0 < lim_h
        parked = (sim.head[e, n] - park[e]).norm(dim=-1) < lim_h
        wall = sim.head[e, n].norm(dim=-1) + reach + 1.0 >= sim.Rv[e]
        return stat | heads | parked | wall

    def max_points(self, sim, e, n, pts, valid, chunk=1 << 22):
        """shield_table's max_points for rows (e, n) that keeps it exact and small: the largest number of static points
        any row can hit within the horizon (slack = distance - hit radius < reach; shield_table keeps the max_points
        smallest-slack points and masks every point with slack >= reach, so any max_points >= that count gives the same
        t), +1 px of slack in the count, at most shield.MAX_POINTS (its default: its own truncation then applies)."""
        H, margin = shield_params(self.cfg)
        reach = H * torch.clamp(sim.sp[e, n], min=BOOST_SP) * SPEED_MUL * DT + 1.0
        sc_all = sim.sc_of(sim.sct())
        lim0 = 8 * sc_all[e, n] + margin + reach + 1.0  # + 14.5 sc_j per obstacle
        nv = valid.sum(-1)
        pr, pj = ((nv[e] > 0) & (torch.arange(sim.N, device=sim.dev)[None] != n[:, None])).nonzero(as_tuple=True)
        L, srt = nv[e[pr], pj].sort(descending=True)
        pr, pj, L = pr[srt], pj[srt], L.tolist()
        cnt = torch.zeros(e.numel(), dtype=torch.long, device=sim.dev)
        i = 0
        while i < len(L):
            w = L[i]
            j_ = min(len(L), i + max(1, chunk // w))
            r_, o_ = pr[i:j_], pj[i:j_]
            i = j_
            ee = e[r_]
            p = pts[ee, o_, :w]
            dx = p[..., 0] - sim.head[ee, n[r_], 0, None]
            dy = p[..., 1] - sim.head[ee, n[r_], 1, None]
            near = valid[ee, o_, :w] & (torch.sqrt(dx * dx + dy * dy) < (lim0[r_] + 14.5 * sc_all[ee, o_])[:, None])
            cnt.scatter_add_(0, r_, near.sum(-1))
        return int(min(MAX_POINTS, max(1, int(cnt.max()) if cnt.numel() else 1)))

    @torch.no_grad()
    def act(self, sim, o_full, e, n, o_rows, park, pts=None, valid=None):
        """o_full [E, N, OBS_V1] (rows (e, n) filled) -> steer [E, N-1], boost [E, N-1] for slots 1.. (pts, valid =
        sim.points() of this state, recomputed when not given)."""
        N = sim.N
        us, ub = self.hl.act(sim, slice(1, N), o_full)
        if self.cfg and e.numel():
            m = self.need_shield(sim, e, n, o_rows, park)
            self.n_rows += e.numel()
            self.n_shield += int(m.sum())
            if bool(m.any()):
                es, ns = e[m], n[m]
                if getattr(self.hl, "att", None) is not None:  # attack-conditioned: its logits need the flag input
                    ls = self.hl.last_ls[es, ns - 1]  # = act()'s own logits of these rows (o_full rows = o_rows)
                else:
                    ls, _ = self.hl.net(actor_input(self.hl.net, o_rows[m]))
                    if self.hl.temp != 1.0:
                        ls = ls / self.hl.temp
                if pts is None:
                    pts, valid = sim.points()
                mp = self.max_points(sim, es, ns, pts, valid)
                t_, H = shield_table(sim, (es, ns), N_STEER, self.cfg, max_points=mp)
                s_, b_, _ = shield_select(t_, H, ls.float(), us[es, ns - 1], ub[es, ns - 1])
                us, ub = us.clone(), ub.clone()
                us[es, ns - 1], ub[es, ns - 1] = s_, b_
        return us, ub


REWARD_ATTRS = ("utility", "kill_coef", "upset_coef", "crowd_coef", "boost_crowd_coef", "death_coef", "boost_reward_scale",
                "death_drop", "food_scale", "eat_mult", "boost_pellets", "food_vis", "enc_coef")


class SceneEnvs:
    """n scene envs in one TrainSceneSim (N slots, P body points). load(draws[, replay, plans]) puts one (rec, start) per
    env (replay[e] True: its other snakes follow replay plan plans[e], else the BC policy); rollout() runs our snake with
    the policy for T steps and returns the PPO buffers. our_kin (self-test): in replay envs our snake is replayed too
    (scene_bench --fidelity kin) instead of the policy."""

    def __init__(self, n, N, P, dev, seed, v2, hl, T=128, Fn=2048, Fo=2048, F_ring=2048, F_boost=1024):
        self.n, self.N, self.P, self.dev, self.v2, self.T = n, N, P, dev, v2, int(T)
        self.bc = BCDriver(hl) if hl is not None else None
        self.Fn, self.Fo = Fn, Fo
        self.sim = TrainSceneSim(n, N, P, Fn, Fo, F_ring, F_boost, dev, seed, v2)
        self.sim.enc_slots = 1
        self.draws = []
        self.overflow = 0
        self.rp = None  # [E] bool: replay envs of the loaded draws (None: none, the bc path exactly)
        self.rp_dropped = 0
        self.our_kin = False
        # replay until divergence (module doc): reaction margin (px, 0 = never), ghost tolerance, hold tail (steps,
        # None = hold to the end)
        self.react_px, self.react_tol = REACT_PX, GHOST_TOL
        self.tail_steps = int(round(TAIL_MS / STEP_MS))

    def sync(self, src):
        """Copy the arena sim's reward coefficients / food rules (call every update: kill coef and boost scale anneal)."""
        for k in REWARD_ATTRS:
            if hasattr(src, k):
                setattr(self.sim, k, getattr(src, k))

    def load(self, draws, replay=None, plans=None):
        """One (rec, StartFrame) per env (len(draws) == n): the state at the start frame (see the module doc). replay
        (list of bool, optional): envs whose other snakes follow plans[e] (replay_plan) instead of the BC policy."""
        sim, E, N, P, dev = self.sim, self.n, self.N, self.P, self.dev
        assert len(draws) == E, (len(draws), E)
        self.draws = draws
        tab = torch.zeros(E, N, 8, dtype=torch.float64)
        present = torch.zeros(E, N, dtype=torch.bool)
        off = torch.zeros(E, N, dtype=torch.long)
        cnt = torch.ones(E, N, dtype=torch.long)
        flat, pos = [], 0
        R = torch.zeros(E)
        act_off, act_b = torch.zeros(E), torch.zeros(E, dtype=torch.bool)
        fe = []  # per env (steps, slots, x, y, val, add)
        self.overflow = 0
        for e, (rec, S) in enumerate(draws):
            n = min(len(S.ids), N)
            tab[e, :n] = S.tab[:n]
            present[e, :n] = True
            for j in range(n):
                p_ = S.pts[j]
                flat.append(p_)
                off[e, j], cnt[e, j] = pos, len(p_)
                pos += len(p_)
            R[e] = rec.R
            act_off[e], act_b[e] = S.act_off, S.act_boost
            st, it, ad = food_plan(rec, S, self.T)
            # env-local food slots: natural items [0, Fn), recorded orbs [Fn, Fn + Fo) (beyond: dropped, counted)
            rel = torch.zeros(rec.n_items, dtype=torch.bool)
            rel[it[ad]] = True
            ri = rel.nonzero(as_tuple=True)[0]
            orb = rec.items[ri, 2] >= ORB_SZ
            rank = torch.where(orb, torch.cumsum(orb.long(), 0) - 1, torch.cumsum((~orb).long(), 0) - 1)
            ok = torch.where(orb, rank < self.Fo, rank < self.Fn)
            self.overflow += int((~ok).sum())
            slot_of = torch.full((rec.n_items,), -1, dtype=torch.long)
            slot_of[ri[ok]] = torch.where(orb, self.Fn + rank, rank)[ok]
            sl = slot_of[it]
            m = sl >= 0
            xy = rec.items[it[m]]
            fe.append((st[m], torch.full_like(st[m], e), sl[m], xy[:, 0].float(), xy[:, 1].float(),
                       (xy[:, 2] * xy[:, 2] / 10).float(), ad[m]))
        # snakes
        flat = torch.cat(flat).to(dev)
        off, cnt, present_d = off.to(dev), cnt.to(dev), present.to(dev)
        idx = off[..., None] + torch.minimum(torch.arange(P, device=dev), cnt[..., None] - 1)
        tr = flat[idx]  # E, N, P, 2: k = 1..P
        tabf = tab.float().to(dev)  # float64 -> float32, as scene_bench's apply_events casts every column
        ang_, wang_ = tabf[..., 2], tabf[..., 3]
        b_ = tabf[..., 7] > 0.5
        S_ = torch.where(present_d, tabf[..., 6], torch.full_like(tabf[..., 6], PARK_S))
        sim.Rv = R.to(dev)
        sim.R = sim.Rv
        sim.trail = torch.where(present_d[..., None, None], tr.flip(2), torch.zeros_like(tr))  # ring slot P-1 = k = 1
        self._tr0 = tr[:, 0]  # our start body k = 1..P (replay envs: the recorded body of our snake, _load_replay)
        sim.tptr = torch.full((E, N), P - 1, dtype=torch.long, device=dev)
        sim.head = tabf[..., 0:2].clone()
        sim.ang = torch.remainder(ang_, 2 * math.pi)
        sim.sp = tabf[..., 4].clone()
        sim.S = S_
        sim.q_tgt = wang_[..., None].expand(-1, -1, sim.Q).clone()
        sim.q_boost = (b_ & present_d)[..., None].expand(-1, -1, sim.Q).clone()
        sim.prev_off = wrap(wang_ - ang_)
        on = b_ & (S_ > MIN_BOOST_S) & present_d
        sim.boosting, sim.prev_boosting = on.clone(), on.clone()
        sim.boost_tmr = torch.zeros(E, N, device=dev)
        sim.age = torch.full((E, N), 100000, dtype=torch.long, device=dev)
        sim.latch_left = torch.zeros(E, N, dtype=torch.long, device=dev)
        r_ = sim.rand(E, N)
        sim.delay = torch.where(r_ < DELAY_P[0], 1, torch.where(r_ < DELAY_P[0] + DELAY_P[1], 2, 3)).long()
        # our previous-action inputs = the recorded act of the start frame (obs scalars 8-9 and 4)
        sim.prev_off[:, 0] = act_off.to(dev)
        sim.q_boost[:, 0, -1] = act_b.to(dev)
        sim.kills = torch.zeros(E, N, device=dev)
        sim.phi = torch.zeros(E, N, device=dev)
        sim.last_near = torch.zeros(E, N, device=dev)
        sim.dead_ptr = torch.zeros(E, dtype=torch.long, device=dev)
        sim.boost_ptr = torch.zeros(E, dtype=torch.long, device=dev)
        sim.food_pos.zero_(); sim.food_val.zero_(); sim.food_t.zero_()
        self.present = present_d
        # parking spot: across the arena from our head (scene_bench)
        me0 = sim.head[:, 0]
        r0 = me0.norm(dim=-1, keepdim=True)
        u0 = torch.where(r0 > 1, me0 / r0.clamp(min=1e-6), torch.tensor([1.0, 0.0], device=dev))
        self.park = -0.9 * sim.Rv[:, None] * u0
        # food events, sorted by step (stable: adds before removals within an env and step)
        cat = [torch.cat([f[q] for f in fe]) for q in range(7)]
        order = torch.sort(cat[0], stable=True).indices
        self.fe = {k: v[order].to(dev) for k, v in zip(("step", "env", "slot", "x", "y", "val", "add"), cat)}
        self.fe_off = torch.searchsorted(cat[0][order], torch.arange(self.T + 1)).tolist()
        self.kind_death = torch.tensor([r.kind == "death" for r, _ in draws], device=dev)
        self.rp, self.rp_dropped = None, 0
        sim.immortal, sim.enc_on = None, None
        if replay is not None and any(replay):
            self._load_replay(replay, plans)

    def _load_replay(self, replay, plans):
        """Replay envs: the plans' kinematic paths / modes / hold targets as [E, N, W] tensors (W = T + 2 steps; slots
        without a plan row stay MODE_OFF: parked) and their record events (body snaps / re-entries) sorted by step. The
        start state stays load()'s (= scene_bench's k0 rebuild of the start frame); a start-frame snake whose mode at
        step 0 is OFF (vanishing at once) is parked, later snakes enter at their first record (full state)."""
        sim, E, N, P, dev, W = self.sim, self.n, self.N, self.P, self.dev, self.T + 2
        assert len(replay) == E and len(plans) == E
        pos = torch.zeros(E, N, W, 2)
        ang, sp, S = torch.zeros(E, N, W), torch.zeros(E, N, W), torch.zeros(E, N, W)
        mode = torch.zeros(E, N, W, dtype=torch.int8)
        hang, hb = torch.zeros(E, N), torch.zeros(E, N, dtype=torch.bool)
        i_end = torch.full((E,), -1, dtype=torch.long)
        ev = {k: [] for k in ("step", "env", "slot", "act", "cols", "cnt", "pts")}
        dropped = 0
        for e, (q, pl) in enumerate(zip(replay, plans)):
            if not q:
                continue
            sl = pl["slot"]
            pos[e, sl], ang[e, sl], sp[e, sl], S[e, sl] = pl["pos"], pl["ang"], pl["sp"], pl["S"]
            mode[e, sl], hang[e, sl], hb[e, sl] = pl["mode"], pl["hold_ang"], pl["hold_boost"]
            i_end[e] = pl["i_end"]
            dropped += pl["dropped"]
            ev["step"].append(pl["ev_step"]); ev["env"].append(torch.full_like(pl["ev_step"], e))
            ev["slot"].append(sl[pl["ev_row"]]); ev["act"].append(pl["ev_act"]); ev["cols"].append(pl["ev_cols"])
            ev["cnt"].append(pl["ev_cnt"]); ev["pts"].append(pl["ev_pts"])
        self.rp_dropped = dropped
        self.W = W
        # hold tail: tail_steps after its first HOLD step a holding snake (not ours) becomes reactive (BC)
        if self.tail_steps is not None and self.tail_steps >= 0:
            hold = mode == MODE_HOLD
            hold[:, 0] = False
            h0 = torch.where(hold.any(-1), hold.to(torch.uint8).argmax(-1), torch.full((E, N), W, dtype=torch.long))
            mode[hold & (torch.arange(W) >= (h0 + self.tail_steps)[..., None])] = MODE_BC
        self.rp_pos, self.rp_ang, self.rp_sp, self.rp_S = pos.to(dev), ang.to(dev), sp.to(dev), S.to(dev)
        self.rp_mode, self.rp_hold_ang, self.rp_hold_boost = mode.to(dev), hang.to(dev), hb.to(dev)
        self.rp_i_end = i_end.to(dev)
        cat = {k: torch.cat(v) for k, v in ev.items()}
        order = torch.sort(cat["step"], stable=True).indices
        cnt = cat["cnt"]
        off = torch.cumsum(cnt, 0) - cnt  # each event's first trail row in the flat pool
        self.rp_ev = {k: cat[k][order].to(dev) for k in ("step", "env", "slot", "act", "cols", "cnt")}
        self.rp_ev["off"] = off[order].to(dev)
        self.rp_pts = cat["pts"].to(dev)
        self.rp_ev_off = torch.searchsorted(cat["step"][order], torch.arange(W + 1)).tolist()
        self.rp = torch.tensor(replay, dtype=torch.bool, device=dev)
        self.rp_slot = self.rp[:, None] & (torch.arange(N, device=dev) >= 1)[None]  # the replayed snakes
        sim.immortal = self.rp_slot
        sim.enc_on = (~self.rp).float()
        self.delay0 = sim.delay.clone()  # a re-entering snake gets its slot's delay again (scene_bench: keyed per slot)
        # divergence: the GHOST = our snake's recorded body: the start body (tail .. neck) + our recorded head path; a
        # path point is known while we are replayed (KIN) and at our last record (first HOLD step); after it the ghost
        # stays the body of the last record. gh_hi [E, W]: index of the ghost head at step t; gh_L: the ghost's length.
        m0 = self.rp_mode[:, 0]
        nh = m0 != MODE_HOLD
        pv = (m0 == MODE_KIN) | (~nh & torch.cat([torch.ones_like(nh[:, :1]), nh[:, :-1]], 1))
        pv[:, 0] = True
        self.gh = torch.cat([self._tr0.flip(1), self.rp_pos[:, 0]], 1)  # E, P + W, 2
        seg = (self.gh[:, 1:] - self.gh[:, :-1]).norm(dim=-1)
        self.gh_cum = torch.cat([torch.zeros(E, 1, device=dev), torch.cumsum(seg, 1)], 1)
        self.gh_ok = torch.cat([torch.ones(E, P, dtype=torch.bool, device=dev), pv], 1)
        ar = torch.arange(W, device=dev)
        self.gh_hi = P + torch.cummax(torch.where(pv, ar, torch.zeros_like(ar)), 1).values
        self.gh_L = self.gh_cum[:, P]
        self.rp_react = torch.zeros(E, N, dtype=torch.bool, device=dev)  # replayed snakes turned reactive (sticky)
        self.rp_bc_seen = torch.zeros(E, N, dtype=torch.bool, device=dev)  # BC at some step (reaction or tail)
        self.rp_gone = 0  # snakes outside the arena when they turned reactive: removed (no orbs)

    def apply_events(self, t, prev_mode, mode_now):
        """Replay envs, step t >= 1: the record events of step t exactly as scene_bench.run_batch.apply_events (a
        snake that is OFF now is skipped; a fresh record ('act') of a snake that was OFF = full state; a record of a
        snake replayed up to here (MODE_KIN before) = body snap; anything else is left alone)."""
        lo, hi = self.rp_ev_off[t], self.rp_ev_off[t + 1]
        if hi <= lo:
            return
        ev = self.rp_ev
        e_, j_, act_ = ev["env"][lo:hi], ev["slot"][lo:hi], ev["act"][lo:hi]
        pm, mn = prev_mode[e_, j_], mode_now[e_, j_]
        full = act_ & (pm == MODE_OFF)
        ok = (mn != MODE_OFF) & (full | (pm == MODE_KIN))
        if not bool(ok.any()):
            return
        e_, j_, full = e_[ok], j_[ok], full[ok]
        off, cnt = ev["off"][lo:hi][ok], ev["cnt"][lo:hi][ok]
        tr = self.rp_pts[off[:, None] + torch.minimum(torch.arange(self.P, device=self.dev)[None], cnt[:, None] - 1)]
        apply_records(self.sim, e_, j_, tr, full, ev["cols"][lo:hi][ok], self.delay0[e_, j_])

    def react(self, t, pts, valid, sc):
        """Replay envs, step t (after the record events, on this step's points): REPLAY UNTIL DIVERGENCE. A replayed
        (KIN / HOLD) snake whose head is within react_px of the hit radius of our current body (14.5 sc_0 + 8 sc_j, as
        SceneSim.collide) while our body there is closer to its head than our RECORDED body (the ghost, _load_replay) was
        by more than react_tol turns reactive now: MODE_BC (driven by the BC policy with its shield from this step on,
        mortal, drops pellets / orbs like any BC snake, our kill / upset reward applies). Where our body is where the
        recorded one was, the record already accounts for it (the real player survived it), so the snake stays
        replayed (a contact there is a sim / real radius or timing artefact). Returns the number of new reactions."""
        if not self.react_px or self.rp is None:
            return 0
        sim = self.sim
        cand = self.rp_slot & ((sim.mode == MODE_KIN) | (sim.mode == MODE_HOLD)) & valid[:, 0].any(-1, keepdim=True)
        if not bool(cand.any()):
            return 0
        ce, cj = cand.nonzero(as_tuple=True)
        d = (sim.head[ce, cj, None] - pts[ce, 0]).norm(dim=-1)  # R, P1: candidate heads vs our body
        d_cur = torch.where(valid[ce, 0], d, torch.full_like(d, float("inf"))).amin(-1)
        near = d_cur - (14.5 * sc[ce, 0] + 8 * sc[ce, cj]) < self.react_px
        if not bool(near.any()):
            return 0
        ce, cj, d_cur = ce[near], cj[near], d_cur[near]
        hi = self.gh_hi[ce, min(t, self.W - 1)]
        cum = self.gh_cum[ce]
        ix = torch.arange(cum.shape[1], device=self.dev)
        on = self.gh_ok[ce] & (ix[None] <= hi[:, None]) & \
            (cum.gather(1, hi[:, None]) - cum <= (self.gh_L[ce] + self.react_tol)[:, None])
        dg = (sim.head[ce, cj, None] - self.gh[ce]).norm(dim=-1)
        d_gh = torch.where(on, dg, torch.full_like(dg, float("inf"))).amin(-1)
        new = d_gh - d_cur > self.react_tol
        if not bool(new.any()):
            return 0
        ce, cj = ce[new], cj[new]
        self.rp_react[ce, cj] = True
        self.rp_bc_seen[ce, cj] = True
        sim.mode = sim.mode.clone()
        sim.mode[ce, cj] = MODE_BC
        sim.immortal = self.rp_slot & (sim.mode != MODE_BC)
        sim.pellet_ok = sim.pellet_ok.clone()
        sim.pellet_ok[ce, cj] = True
        return int(ce.numel())

    def apply_food(self, i):
        lo, hi = self.fe_off[i], self.fe_off[i + 1]
        if hi <= lo:
            return
        sim, fe = self.sim, self.fe
        e_, s_, add = fe["env"][lo:hi], fe["slot"][lo:hi], fe["add"][lo:hi]
        sim.food_pos[e_[add], s_[add]] = torch.stack([fe["x"][lo:hi][add], fe["y"][lo:hi][add]], -1)
        sim.food_val[e_[add], s_[add]] = fe["val"][lo:hi][add]
        sim.food_t[e_[add], s_[add]] = float(sim.t)
        sim.food_val[e_[~add], s_[~add]] = 0.0

    def _modes(self, alive, dead_sim, t=0):
        sim = self.sim
        act = self.present & ~dead_sim
        act[:, 0] = alive
        mode = torch.where(act, torch.full_like(sim.mode, MODE_BC), torch.full_like(sim.mode, MODE_OFF))
        mode[:, 0] = torch.where(alive, torch.full_like(mode[:, 0], MODE_CTL), torch.full_like(mode[:, 0], MODE_OFF))
        if self.rp is None:
            sim.mode, sim.act, sim.pellet_ok = mode, act, act.clone()
        else:  # replay envs: the plan's mode of step t (KIN / HOLD / OFF, BC after the hold tail); a snake that
            # reacted to our diverged body stays reactive (BC) to the end; ours = the policy (CTL) unless our_kin
            rm = self.rp_mode[:, :, min(t, self.W - 1)].clone()
            rm = torch.where(self.rp_react, torch.full_like(rm, MODE_BC), rm)
            m0 = rm[:, 0] if self.our_kin else torch.full_like(rm[:, 0], MODE_CTL)
            rm[:, 0] = torch.where(alive, m0, torch.full_like(m0, MODE_OFF))
            # a replayed snake turning reactive outside the arena (it held straight on past the wall) leaves: no orbs
            nb = (rm == MODE_BC) & self.rp_slot & ~self.rp_bc_seen & ~dead_sim
            if bool(nb.any()):
                gone = nb & (sim.head.norm(dim=-1) >= sim.Rv[:, None])
                if bool(gone.any()):
                    dead_sim |= gone
                    self.rp_gone += int(gone.sum())
                self.rp_bc_seen |= nb & ~gone
            rm = torch.where(dead_sim, torch.zeros_like(rm), rm)
            mode = torch.where(self.rp[:, None], rm, mode)
            act = mode != MODE_OFF
            # boost pellets: ours and the reactive snakes as before; replayed snakes none (their real pellets are in
            # the recorded food; holding snakes would only leave farmable pellets); our_kin like scene_bench (HOLD)
            pel = (mode == MODE_CTL) | (mode == MODE_BC) | (mode == MODE_HOLD)
            sim.immortal = self.rp_slot & (mode != MODE_BC)  # replayed (KIN / HOLD / parked) snakes never die
            sim.mode, sim.act, sim.pellet_ok = mode, act, act & pel & ~sim.immortal
        off = ~act
        if bool(off.any()):  # parked, inert (scene_bench park_inactive)
            sim.head[off] = self.park[:, None].expand(-1, self.N, -1)[off]
            sim.S[off] = PARK_S
            sim.q_boost[off] = False
            sim.boosting[off] = False

    def _obs(self):
        sim = self.sim
        pts, valid = sim.points()
        sct = sim.sct()
        sc = sim.sc_of(sct)
        return pts, valid, sct, sc, obs_me(sim, pts, valid, sct, sc, self.v2)

    @torch.no_grad()
    def rollout(self, actor, critic, T, our_fn=None, others_fn=None):
        """T steps of every env from its start state (load() first). our_fn(obs) -> (steer, boost, logp) replaces
        sampling from the actor (tests); others_fn(sim, o1) -> (steer, boost) for slots 1.. replaces the BC policy.
        Returns obs [T, n, D], steer, boost, logp, value, reward (raw), done, valid [T, n] (our snake alive at the step),
        last_v [n] (critic of the final state, 0 for dead envs) and per-env died / died_at / ret."""
        sim, E, N, dev = self.sim, self.n, self.N, self.dev
        D = OBS_V2 if self.v2 else OBS_V1
        buf = {"obs": torch.zeros(T, E, D, device=dev), "s": torch.zeros(T, E, dtype=torch.long, device=dev),
               "b": torch.zeros(T, E, dtype=torch.long, device=dev), "lp": torch.zeros(T, E, device=dev),
               "v": torch.zeros(T, E, device=dev), "r": torch.zeros(T, E, device=dev),
               "d": torch.ones(T, E, device=dev), "valid": torch.zeros(T, E, dtype=torch.bool, device=dev)}
        alive = torch.ones(E, dtype=torch.bool, device=dev)
        dead_sim = torch.zeros(E, N, dtype=torch.bool, device=dev)
        died_at = torch.full((E,), -1, dtype=torch.long, device=dev)
        ret = torch.zeros(E, device=dev)
        ar = torch.arange(N, device=dev)
        if self.bc is not None:  # fresh episodes: no held boost / target from the previous iteration
            self.bc.reset()
        rp = self.rp is not None
        if rp:
            assert T <= self.T, (T, self.T)
            self.sim.saved = torch.zeros((), dtype=torch.long, device=dev)
        steps_run = 0
        for t in range(T):
            self.apply_food(t)
            prev_mode = sim.mode.clone() if rp else None
            self._modes(alive, dead_sim, t)
            if rp and t > 0:  # step 0 = load()'s start state
                self.apply_events(t, prev_mode, sim.mode)
            pts, valid, sct, sc, o = self._obs()
            if rp:  # divergence: replayed snakes near our diverged body turn reactive (our observation is unaffected)
                self.react(t, pts, valid, sc)
            if t == 0 and sim.enc_coef:  # potential of the start state: no free shaping reward on the first step
                sim.phi[:, :1] = sim.enc_coef * sim.encircle_potential(pts, valid)
            sim.last_near[:, 0] = o[:, :K].amax(-1)  # boost-crowd term: this step's body-near features (as obs())
            if our_fn is None:
                ds, db = dist(actor, o)
                a_s, a_b = ds.sample(), db.sample()
                lp = ds.log_prob(a_s) + db.log_prob(a_b)
            else:
                a_s, a_b, lp = our_fn(o)
            buf["obs"][t], buf["s"][t], buf["b"][t], buf["lp"][t] = o, a_s, a_b, lp
            buf["v"][t] = torch.where(alive, critic(o), torch.zeros_like(lp)) if critic is not None else 0.0
            buf["valid"][t] = alive
            bcm = sim.act[:, 1:] if not rp else (sim.mode[:, 1:] == MODE_BC)  # the reactive snakes
            if others_fn is not None:
                us, ub = others_fn(sim, None)
            elif bool(bcm.any()):
                assert self.bc is not None, "reactive snakes need a BC policy (SceneEnvs(..., hl))"
                be, bn = bcm.nonzero(as_tuple=True)
                bn = bn + 1
                o_rows = bc_obs_rows(sim, be, bn, pts, valid, sct, sc)
                o1 = torch.zeros(E, N, OBS_V1, device=dev)  # full-N rows: Humanlike indexes obs[:, sl]
                o1[be, bn] = o_rows
                us, ub = self.bc.act(sim, o1, be, bn, o_rows, self.park, pts, valid)
            else:
                us = torch.zeros(E, N - 1, dtype=torch.long, device=dev)
                ub = torch.zeros(E, N - 1, dtype=torch.bool, device=dev)
            steer = torch.cat([a_s[:, None], us], 1)
            boost = torch.cat([a_b.bool()[:, None], ub], 1)
            if rp:  # replayed snakes (and ours with our_kin) exactly as scene_bench.run_batch moves them
                mode = sim.mode
                rpx = self.rp_slot & (mode != MODE_BC)  # (reactive ones keep the BC actions)
                steer = torch.where(rpx, torch.zeros_like(steer), steer)
                boost = boost & ~rpx
                offo = torch.full((E, N), float("nan"), device=dev)
                hm = mode == MODE_HOLD  # after their last record: last target heading and boost (--tail hold)
                if bool(hm.any()):
                    offo = torch.where(hm, wrap(self.rp_hold_ang - sim.ang), offo)
                    boost = torch.where(hm, self.rp_hold_boost, boost)
                km = mode == MODE_KIN  # on the recorded path: the physics step lands on the path point of step t + 1
                ii = min(t + 1, self.W - 1)
                if bool(km.any()):
                    offo, boost = kin_prestep(sim, km, self.rp_pos[:, :, ii], sc, offo, boost)
                sim.off_override = offo
            rew, dead, info = sim.step(steer, boost)
            if rp:
                sim.off_override = None
                if bool(km.any()):  # the recorded path state of step t + 1 (eating / boosting must not change it)
                    kin_restore(sim, km & ~dead, self.rp_pos[:, :, ii], self.rp_ang[:, :, ii], self.rp_sp[:, :, ii],
                                self.rp_S[:, :, ii])
            r0, d0 = rew[:, 0], dead[:, 0]
            buf["r"][t] = torch.where(alive, r0, torch.zeros_like(r0))
            buf["d"][t] = torch.where(alive, d0.float(), torch.ones_like(r0))
            ret += buf["r"][t]
            died_at = torch.where(d0 & alive, torch.full_like(died_at, t), died_at)
            alive = alive & ~d0
            dead_sim |= dead & (ar[None] > 0) & sim.act
            steps_run = t + 1
            if not bool(alive.any()):
                break
        last_v = torch.zeros(E, device=dev)
        if bool(alive.any()) and critic is not None:
            prev_mode = sim.mode.clone() if rp else None
            self._modes(alive, dead_sim, steps_run)
            if rp:
                self.apply_events(steps_run, prev_mode, sim.mode)
            o = self._obs()[-1]
            last_v = torch.where(alive, critic(o), last_v)
        # backstop: a death before any action could matter (step < EARLY_STEPS) is a start-state artefact: the env's
        # transitions are left out of the PPO batch (valid False) and the env out of the stats
        early = (died_at >= 0) & (died_at < EARLY_STEPS)
        buf["valid"] &= ~early[None]
        buf.update(last_v=last_v, died=died_at >= 0, died_at=died_at, ret=ret, steps_run=steps_run,
                   kind_death=self.kind_death, alive_end=alive, early=early, dead_others=dead_sim,
                   replay=self.rp if rp else torch.zeros(E, dtype=torch.bool, device=dev),
                   react=self.rp_react.sum(-1) if rp else torch.zeros(E, dtype=torch.long, device=dev),
                   bc_seen=self.rp_bc_seen if rp else None)
        return buf


def gae(r, v, d, last_v, gamma, lam):
    """GAE over [T, A] (r normalised, d = 1 at terminal steps): same recursion as ppo.py's arena loop."""
    T = r.shape[0]
    adv = torch.zeros_like(r)
    g = torch.zeros_like(last_v)
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else v[t + 1]
        nonterm = 1 - d[t]
        delta = r[t] + gamma * nv * nonterm - v[t]
        g = delta + gamma * lam * nonterm * g
        adv[t] = g
    return adv


# ====================================================================================================== ppo.py hook
SCENE_COLS = ["scene_envs", "scene_files", "scene_death_p_death", "scene_death_p_mid", "scene_ret", "scene_len_s",
              "scene_sec", "scene_early_drop"]
# --scene-others replay / mix: appended after SCENE_COLS (scene_death_p_* are then over the bc envs only): replay envs per
# update, their death-within-window rates on death / mid scenes, later snakes without a slot, s waited for the plans
RP_COLS = ["scene_rp_envs", "scene_rp_death_p_death", "scene_rp_death_p_mid", "scene_rp_dropped", "scene_rp_wait",
           "scene_rp_react"]  # (+ snakes per replay env that reacted to our diverged body)


class SceneTrainer:
    """ppo.py's handle: library + envs. rollout() -> buffers (or None while there is no training scene). args may carry
    scene_others (bc / replay / mix; default bc = the original behaviour exactly), scene_replay_p (mix: share of envs
    with replayed others, drawn per env per update), scene_replay_workers (plan worker processes, 0 = inline; or pass
    planner = a ReplayPlanner started early, see ReplayPlanner), scene_replay_react_px / scene_replay_tail_ms (replay
    until divergence; defaults REACT_PX / TAIL_MS). cols = the log columns it reports (SCENE_COLS, + RP_COLS unless bc)."""

    def __init__(self, args, dev, OD, A_arena, P, hl_cls, out_dir, seed=0, log=print, planner=None):
        self.args, self.dev, self.log, self.out = args, dev, log, out_dir
        self.others = getattr(args, "scene_others", "bc") or "bc"
        assert self.others in OTHERS, self.others
        self.rp_p = float(getattr(args, "scene_replay_p", 0.5))
        self.rp_rng = random.Random(seed + 8)  # own stream: the scene draws are the same whatever --scene-others
        self.cols = SCENE_COLS + (RP_COLS if self.others != "bc" else [])
        self.planner = None if self.others == "bc" else (
            planner if planner is not None else ReplayPlanner(getattr(args, "scene_replay_workers", 0)))
        self.rebuilds_logged = 0
        self.pending = None
        self.n_fail, self.fail_why = 0, {}
        f = float(args.scene_frac)
        self.n = max(1, int(round(f / (1 - f) * A_arena)))
        self.T = int(args.T)
        self.lib = SceneLibrary(split_dirs(args.scene_dir), args.scene_holdout, P=P, n_max=args.scene_max_snakes,
                                lead=tuple(args.scene_death_lead), start_bias=args.scene_start_bias,
                                max_files=args.scene_max_files, mid_share=args.scene_mid_share, log=log)
        self.rng = random.Random(seed + 5)
        hl = hl_cls(args.scene_actor_bc, dev, "action", seed=seed + 6, shield=args.scene_bc_shield)
        self.env = SceneEnvs(self.n, args.scene_max_snakes, P, dev, seed + 7, OD > OBS_V1, hl, T=self.T,
                             Fn=args.scene_food_cap[0], Fo=args.scene_food_cap[1])
        self.env.react_px = float(getattr(args, "scene_replay_react_px", REACT_PX))
        tail_ms = float(getattr(args, "scene_replay_tail_ms", TAIL_MS))
        self.env.tail_steps = int(round(tail_ms / STEP_MS)) if tail_ms >= 0 else None
        self.t_scan = time.time()
        self.lib.scan()
        self.lib.write_holdout(out_dir)
        rp_txt = "" if self.others == "bc" else (
            f"; others {self.others}" + (f" (replayed in a share {self.rp_p:g} of the envs)" if self.others == "mix" else "")
            + f", replay plans in {self.planner.workers if self.planner.pool is not None else 0} worker processes"
            + f", reactive near our diverged body within {self.env.react_px:g} px, hold tail "
            + (f"{tail_ms:g} ms" if self.env.tail_steps is not None else "to the end"))
        log(f"scene episodes: {self.n} envs/update (--scene-frac {f:g} of {A_arena} arena streams + these), "
            f"{args.scene_max_snakes} slots, BC others {args.scene_actor_bc} (shield {args.scene_bc_shield}){rp_txt}; "
            f"{self.lib.summary()}; held-out list -> {os.path.join(out_dir, 'scene_holdout.txt')}")

    def maybe_reload(self):
        m = float(self.args.scene_reload_min)
        if m > 0 and time.time() - self.t_scan >= 60 * m:
            self.t_scan = time.time()
            self.lib.scan()
            self.lib.write_holdout(self.out)

    def _draw(self):
        """The next update's draws, its replay envs and their submitted plan jobs (None: no training scene)."""
        draws = self.lib.draw(self.n, self.rng)
        if not draws:
            return None
        rp = [self.others == "replay" or (self.others == "mix" and self.rp_rng.random() < self.rp_p) for _ in draws]
        for e, ((r, S), q) in enumerate(zip(draws, rp)):
            if q and S.fi > r.nF - 2:  # the replay needs a next record: a start at the scene's last frame (censored
                ok = [(S2, w) for S2, w in zip(r.starts, r.weights) if S2.fi <= r.nF - 2]  # scenes) is redrawn
                if ok:
                    draws[e] = (r, self.rp_rng.choices([x[0] for x in ok], weights=[x[1] for x in ok])[0])
                else:
                    rp[e] = False
        jobs = [(r.path, S.fi, list(S.ids), self.env.N, self.T + 2, self.env.P, GAP_MS)
                for (r, S), q in zip(draws, rp) if q]
        return draws, rp, self.planner.submit(jobs)

    def rollout(self, actor, critic, src_sim):
        """One iteration of scene episodes: fresh draws, T steps. Returns the buffers + 'stats' (dict), or None."""
        t0 = time.time()
        rp = plans = None
        wait = 0.0
        if self.others == "bc":
            draws = self.lib.draw(self.n, self.rng)
            if not draws:
                return None
        else:
            cur = self.pending if self.pending is not None else self._draw()
            if cur is None:
                self.pending = None
                return None
            draws, rp, h = cur
            tw = time.time()
            got = iter(self.planner.collect(h))
            wait = time.time() - tw
            if self.planner.rebuilds > self.rebuilds_logged:
                self.rebuilds_logged = self.planner.rebuilds
                self.log(f"scenes: replay plan workers failed: pool rebuilt ({self.planner.rebuilds} so far); that "
                         f"update's replay envs run with the BC others")
            self.pending = self._draw()  # the next update's plans are built while this one runs
            plans = [None] * len(draws)
            for e, q in enumerate(rp):
                if q:
                    pl, why = next(got)
                    if pl is None:  # (file gone / unreadable): this env runs with the BC others
                        rp[e] = False
                        self.n_fail += 1
                        if len(self.fail_why) < 20 and why not in self.fail_why:
                            self.fail_why[why] = draws[e][0].name
                            self.log(f"scenes: replay plan failed ({why}: {draws[e][0].name}): BC others in that env")
                    else:
                        plans[e] = pl
        self.env.sync(src_sim)
        self.env.load(draws, rp, plans)
        b = self.env.rollout(actor, critic, self.T)
        keep = ~b["early"]  # stats over the envs that enter the batch
        kd = b["kind_death"]
        died = b["died"]
        rpm = b["replay"]
        bcm = ~rpm  # (all envs with --scene-others bc)
        nan = float("nan")
        frac = lambda m: (died & m & keep).float().sum().item() / (m & keep).sum().item() if bool((m & keep).any()) else nan
        nk = max(1, int(keep.sum()))
        b["stats"] = {"scene_envs": self.n, "scene_files": len(self.lib.recs), "scene_death_p_death": frac(kd & bcm),
                      "scene_death_p_mid": frac(~kd & bcm), "scene_ret": (b["ret"] * keep).sum().item() / nk,
                      "scene_len_s": b["valid"].float().sum(0)[keep].sum().item() / nk * DT, "scene_sec": time.time() - t0,
                      "scene_early_drop": int(b["early"].sum()), "food_overflow": self.env.overflow}
        if self.others != "bc":
            b["stats"].update({"scene_rp_envs": int(rpm.sum()), "scene_rp_death_p_death": frac(kd & rpm),
                               "scene_rp_death_p_mid": frac(~kd & rpm), "scene_rp_dropped": self.env.rp_dropped,
                               "scene_rp_wait": wait,
                               "scene_rp_react": float(b["react"][rpm].float().mean()) if bool(rpm.any()) else nan})
        return b


def stats(a):
    lib = SceneLibrary(split_dirs(a.scenes), a.holdout, P=400, n_max=a.max_snakes, start_bias=a.start_bias)
    lib.scan()
    print(lib.summary())
    for fn, why in sorted(lib.bad.items()):
        print(f"  unusable {os.path.basename(fn)}: {why}")
    for r in sorted(lib.recs.values(), key=lambda r: r.name):
        print(f"  {r.name}: {r.kind}, {len(r.starts)} starts (leads {r.starts[0].lead:.1f}..{r.starts[-1].lead:.1f} s), "
              f"snakes {max(S.n_frame for S in r.starts)} (kept <= {a.max_snakes}), {r.n_items} food items")
    for fn in sorted(lib.holdout):
        print(f"  held out: {os.path.basename(fn)}")


