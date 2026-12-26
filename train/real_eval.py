"""Plays live games with the extension in headless Chromium and records the results.

  python real_eval.py --games 5                        the policy bundled with the extension
  python real_eval.py my_policy.json --games 5 --label mine
  python real_eval.py --userscript bot.user.js --games 5   a third-party userscript bot under the same conditions

Under ../runs: real_eval.jsonl (one line per game: max_len, kills, best_rank, players, ...), death_scenes/ (states for fine-tuning),
opp_rec/ (nearby players' situations and moves, for cloning; no names)."""
import argparse, json, os, random, shutil, tempfile, time
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")
EXT = os.path.join(HERE, "..", "extension")
OUT = os.path.join(RUNS, "real_eval.jsonl")
DISC = os.path.join(RUNS, "disconnects.jsonl")
CRASHES = os.path.join(RUNS, "crashes.jsonl")


def append_result(game):
    """One JSON line per finished game."""
    os.makedirs(RUNS, exist_ok=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(game) + "\n")


STATES = os.path.join(RUNS, "real_states")  # our bot's full observation every STATE_EVERY s of each life (sim calibration)
STATE_EVERY = 30
STATE_JS = """() => { const R = window.__slitherRL; if (!R || !R.buildObs || !window.slither || slither.dead) return null;
  const r = R.buildObs(slither); return { f: Array.from(r.f), S: r.S, n: slithers.length, players: typeof slither_count === 'number' ? slither_count : null }; }"""  # spawn-and-drop "games" (server kicked us), excluded from stats
DEATHS = os.path.join(RUNS, "deaths")
SCENES = os.path.join(RUNS, "death_scenes")  # bot.js death scenes (last 20 s of the world before each death), .json.gz
OPP = os.path.join(RUNS, "opp_rec")  # real opponents: their observation + chosen target angle (for human-like sim opponents)
TRAJ = os.path.join(RUNS, "real_traj")  # last ~15 s of obs/actions before each real death (npz)

# runs in the page: rolling 3 s of context around our snake, read by Python after death
TRACKER = """
window.__dctx = [];
setInterval(() => { try {
  if (!window.slither || !playing || slither.dead) return;
  const me = slither, hx = me.xx, hy = me.yy, bins = new Uint8Array(32);
  let near = 1e9, nearSct = 0, nearHead = 1e9, headSct = 0, headTo = 0, nOther = 0;
  for (const o of slithers) {
    if (o === me) continue;
    nOther++;
    const r = 14.5 * o.sc;
    for (const p of o.pts) {
      if (p.dying) continue;
      const dx = p.xx - hx, dy = p.yy - hy, d = Math.hypot(dx, dy) - r;
      if (d < 350) bins[Math.floor((Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI) * 32) % 32] = 1;
      if (d < near) { near = d; nearSct = o.sct; }
    }
    const hd = Math.hypot(o.xx - hx, o.yy - hy);
    if (hd < nearHead) { nearHead = hd; headSct = o.sct; headTo = Math.cos(o.ang - Math.atan2(hy - o.yy, hx - o.xx)); }
  }
  const R = typeof flux_grd === 'number' ? flux_grd : grd * 0.98;
  window.__dctx.push({ cov: bins.reduce((a, b) => a + b, 0) / 32, near: Math.round(near), nearSct, mySct: me.sct,
    boost: me.md ? 1 : 0, nearHead: Math.round(nearHead), headSct, headTo: +headTo.toFixed(2),
    wall: Math.round(R - Math.hypot(hx - grd, hy - grd)), nOther, sp: +me.sp.toFixed(1) });
  if (window.__dctx.length > 12) window.__dctx.shift();
} catch (e) {} }, 250);
"""

PROBE = """() => {
  const out = { playing: typeof playing !== 'undefined' && playing, alive: !!(window.slither && !slither.dead) };
  if (out.alive && typeof fpsls !== 'undefined') {
    const sct = Math.min(slither.sct + (slither.rsc || 0), fpsls.length - 1);
    out.len = Math.floor(15 * (fpsls[sct] + slither.fam / fmlts[sct] - 1) - 5);
    out.kills = slither.kill_count || 0;
  }
  out.rank = typeof rank !== 'undefined' ? rank : 0;
  out.of = typeof slither_count !== 'undefined' ? slither_count : 0;
  const m = (document.body.innerText || '').match(/final length was\\s*([0-9]+)/);
  out.final = m ? +m[1] : null;
  out.ckpt = window.__slitherRL && __slitherRL.policy ? __slitherRL.policy.update : null;
  out.dctx = window.__dctx ? window.__dctx.slice() : [];
  return out;
}"""


CALIB_JS = """() => {
  if (!window.slither || !playing) return null;
  const me = slither, out = { R: typeof flux_grd === 'number' ? flux_grd : null, grd, players: slither_count, mySct: me.sct };
  const hx = me.xx, hy = me.yy; let vis = [], nPts = 0;
  for (const o of slithers) {
    if (o === me) continue;
    let dmin = 1e9;
    for (let i = 0; i < o.pts.length; i += 4) { const p = o.pts[i]; if (!p.dying) dmin = Math.min(dmin, Math.hypot(p.xx - hx, p.yy - hy)); }
    dmin = Math.min(dmin, Math.hypot(o.xx - hx, o.yy - hy));
    vis.push([o.sct, Math.round(dmin)]);
  }
  out.snakes = vis;
  let nf = 0; const sz = [];
  for (const f of foods) { if (!f) continue; const d = Math.hypot(f.xx - hx, f.yy - hy); if (d < 1500) { nf++; if (sz.length < 300) sz.push(f.sz); } }
  out.food1500 = nf; out.foodSz = sz;
  out.distCenter = Math.round(Math.hypot(hx - grd, hy - grd));
  try { out.lb = [...document.querySelectorAll('div')].filter(d => /^Leaderboard/.test(d.textContent)).length; } catch (e) {}
  return out;
}"""
CALIB = os.path.join(RUNS, "calib.jsonl")

# Headless Chromium renders the game in software and pegs one core per tester, which stretched the bot's 50 ms
# decision ticks to 50-135 ms (it is trained at 50 ms). The game logic runs in oef(); the global redraw() only
# paints, so testers paint 1 frame in RENDER_EVERY (screenshots stay at most a few frames stale).
RENDER_EVERY = 4
RENDER_THROTTLE = """(() => {
  let n = 0;
  setInterval(() => {
    if (typeof window.redraw === 'function' && !window.redraw.__thr) {
      const r = window.redraw;
      const w = function () { if (++n %% %d === 0) return r.apply(this, arguments); };
      w.__thr = true;
      window.redraw = w;
    }
  }, 250);
})();""" % RENDER_EVERY

# Benchmark mode (--userscript): run a third-party bot userscript instead of the extension. Old userscripts
# (e.g. github.com/j-c-m/Slither.io-bot) use the old globals snake/snakes (now slither/slithers) and snake.lnp.
USERSCRIPT_SHIM = """(() => {
  for (const [o, n] of [['snake', 'slither'], ['snakes', 'slithers']])
    if (!(o in window)) Object.defineProperty(window, o, { get: () => window[n], set: () => {}, configurable: true });
  // snake.lnp (last body point) was dropped from the client; it is the last element of pts
  if (!Object.getOwnPropertyDescriptor(Object.prototype, 'lnp'))
    Object.defineProperty(Object.prototype, 'lnp', { get() { return Array.isArray(this.pts) && this.pts.length ? this.pts[this.pts.length - 1] : undefined; }, configurable: true });
  try { localStorage.setItem('autoRespawn', 'true'); } catch (e) {}
  if (!window.GM_info) window.GM_info = { script: { version: 'benchmark' } };
})();"""
# same respawn rule as bot.js (2.5 s after death, when the play button is ready)
USERSCRIPT_RESPAWN = """(() => {
  let deadSince = 0;
  setInterval(() => { try {
    if (typeof playing === 'undefined' || playing) { deadSince = 0; return; }
    if (!deadSince) deadSince = performance.now();
    if (performance.now() - deadSince > 2500 && window.play_btn && !play_btn.disabled && typeof want_play !== 'undefined' && !want_play) {
      deadSince = 0; play_btn.elem.onclick();
    }
  } catch (e) {} }, 250);
})();"""

# last ~15 s of the bot's observations/actions (bot.js history); for a policy with a steering macro (nSteer > number
# of fixed offsets) it also says so: nSteer, macroIdx = the steer index of the macro (ENCIRCLE)
HISTORY_JS = """() => {
  const R = window.__slitherRL;
  if (!R) return null;
  const h = R.history(), p = R.policy;
  if (h && p && Array.isArray(p.offsets) && p.nSteer > p.offsets.length) { h.nSteer = p.nSteer; h.macroIdx = p.offsets.length; }
  if (h && p && p.cfg) {  // the runtime-factor part of the policy's cfg (for factor_fields' fx_cfg)
    try { const s = {}; for (const k of %s) if (p.cfg[k] !== undefined) s[k] = p.cfg[k]; h.__cfg = JSON.parse(JSON.stringify(s)); } catch (e) {}
  }
  return h;
}"""
FX_CFG_KEYS = ("factorial", "decode", "edge", "escape", "fast")  # policy.json cfg entries of the runtime factors
HISTORY_JS = HISTORY_JS % json.dumps(list(FX_CFG_KEYS))
# mid-life read of this life's factor assignment (bot.js >= 0.1.13 __slitherRL.factors: {decode, edge, escape (P(act),
# not a 0/1 factor)(, fast: 0.1.14)} or null): a cross-check of history()'s, and the fallback when the history read fails
FACTORS_JS = """() => {
  const R = window.__slitherRL;
  if (!R || !window.slither || slither.dead) return null;
  const f = R.factors;
  return f && typeof f === 'object' ? JSON.parse(JSON.stringify(f)) : null;
}"""
FACTORS_AT_S = 10  # age (s) of the mid-life factor read
# the scene of the life that just ended (bot.js >= 0.1.15 takeScene(); null when there is none), as a JSON string (one
# string crosses the Playwright bridge much faster than the nested object: a crowded scene is several MB)
SCENE_JS = """() => {
  const R = window.__slitherRL;
  if (!R || typeof R.takeScene !== 'function') return null;
  const s = R.takeScene();
  return s && s.frames && s.frames.length ? JSON.stringify(s) : null;
}"""
SCENE_GZ_LEVEL = 6  # gzip level: within ~2% of 9's size at less than half its time (a crowded scene is ~8 MB of JSON)
# random-moment scenes (kind "mid"): the last 20 s of a running life at random times (first >= MID_FIRST_S s into the life,
# then exponential gaps of mean MID_MEAN_S s). Death scenes are where the recorded policy died, so any DIFFERENT policy
# looks better on them (selection); on mid scenes the recorded policy survived, so a worse policy dies more there. Both
# together make the paired scene benchmark two-sided, and mid scenes are typical real situations (training starts).
# Only a running life's scene is kept (ended false; a previous life's untaken death scene is dropped, not mislabelled).
SCENE_MID_JS = """() => {
  const R = window.__slitherRL;
  if (!R || typeof R.takeScene !== 'function') return null;
  const s = R.takeScene();
  return s && s.ended === false && s.frames && s.frames.length >= 30 ? JSON.stringify(s) : null;
}"""
MID_FIRST_S, MID_MEAN_S = 25.0, 150.0


def strip(frames, out):
    """oldest -> newest frames side by side at half size"""
    from PIL import Image
    ims = [Image.open(f).convert("RGB").resize((800, 450)) for f in frames]
    s = Image.new("RGB", (800 * len(ims), 450))
    for i, im in enumerate(ims):
        s.paste(im, (800 * i, 0))
    s.save(out, quality=70)


def classify(ctx):
    """Tags for how we died, from the last ~1.5 s of context."""
    if not ctx:
        return ["unknown"]
    last = ctx[-6:]
    end = ctx[-1]
    tags = []
    if max(c["cov"] for c in last) >= 0.6:
        tags.append("encircled")
    if end["wall"] < 200:
        tags.append("wall")
    if end["nearHead"] < 250 and end["headTo"] > 0.5:
        tags.append("head-on/cutoff")
    if end["nearSct"] > 2 * max(end["mySct"], 1):
        tags.append("bigger-snake")
    if any(c["boost"] for c in last[-3:]):
        tags.append("boosting")
    if end["nOther"] >= 8:
        tags.append("crowded")
    return tags or ["other"]


# ---------------------------------------------------------------- runtime factors (bot.js >= 0.1.13 history())
# history() (bot.js 0.1.13 / 0.1.14; for the life that just ended until the next one starts):
#   factors {decode, edge(, fast: 0.1.14 when the policy's design has FAST)} 0/1 (null without a factor cfg);
#   escape {p_act, episodes, act, dropped} or null;
#   episodes [{age: s into the life, act 0/1, trig 600|1200, S, dur s, end clear|timeout|death|open, min_gap, max_cov600,
#     max_cov1200, n ticks, dir, boost, agree, died_within_60s true|false|null}];
#   duty {n, dec, edge_band, edge_band_changed, edge_capped, edge_wall, esc_act, esc_nodir, esc_shadow, edge_band_max30,
#     edge_ticks, edge_zone {near_wall, band, interior} | null, edge_elig, edge_calm}: shares of the life's ticks;
#   tick_dt {p50, p90, n}: ms between decision ticks; tick_cost_ms {p50, p90}: ms of work per tick (whole life);
#   life_t0 / life_end: performance.now() ms of the life's first tick / its end (null while alive);
#   per recorded step: dec_override 0/1, edge_override 0 / 1 band / 2 wall margin, esc_state 0 / 1 shadow / 2 act /
#     3 act without a free run (policy kept)
LIFE_LAG_S = 1.0  # tester life clock (first alive probe -> last alive probe, 1 s apart) runs ~0.5 s late + ~0.5 s early


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf") else None


def _flag01(v):
    if isinstance(v, bool):
        return int(v)
    return int(v != 0) if _num(v) is not None else None


FACTOR_ORDER = ("decode", "edge", "fast")  # bot.js's per-life 0/1 factors in display order (others sorted after them)
NOT_FACTORS = ("escape",)  # keys of the factors read that are not 0/1 factors (escape = P(act) of the ESCAPE episodes)


def _norm_factors(f):
    """{"decode": 0/1, "edge": 0/1, + every other 0/1 factor bot.js reports (fast, ...)} from bot.js's per-life
    assignment (history() factors or the __slitherRL.factors read), else None (decode and edge are always there)."""
    if not isinstance(f, dict):
        return None
    d, e = _flag01(f.get("decode")), _flag01(f.get("edge"))
    if d is None or e is None:
        return None
    out = {"decode": d, "edge": e}
    for k in sorted(f, key=lambda k: (FACTOR_ORDER.index(k) if k in FACTOR_ORDER else len(FACTOR_ORDER), k)):
        if k in out or k in NOT_FACTORS or not isinstance(k, str):
            continue
        v = f[k]
        if isinstance(v, bool) or (_num(v) is not None and v in (0, 1)):  # 0/1 only (a probability is not a factor)
            out[k] = int(v)
    return out


def _pctl(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    i = int(k)
    return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i)


def _episode(e, life_s):
    """bot.js escape episode -> game-line form: {t0, mode, dur, min_gap, len, ttd, died_within_60s, + bot.js extras}.
    life_s: the life's length (s) on the clock the episode ages are measured against, or None."""
    if not isinstance(e, dict):
        return None
    start = e.get("age") if _num(e.get("age")) is not None else e.get("t")  # age: s into the life ("t" in early 0.1.13 drafts)
    if _flag01(e.get("act")) is None or _num(start) is None:
        return None
    t0 = float(start)
    out = {"t0": round(t0, 2), "mode": "act" if _flag01(e["act"]) else "shadow"}
    for k in ("dur", "min_gap", "max_cov600", "max_cov1200", "dir", "boost", "agree"):
        if _num(e.get(k)) is not None:
            out[k] = round(float(e[k]), 4)
    if _num(e.get("S")) is not None:
        out["len"] = int(round(e["S"]))
    for k in ("trig", "n"):
        if _num(e.get(k)) is not None:
            out[k] = int(e[k])
    if isinstance(e.get("end"), str):
        out["end"] = e["end"]
    if life_s is not None:
        out["ttd"] = round(max(0.0, life_s - t0), 1)
    d = e.get("died_within_60s")  # bot.js clock (exact); null while the life was still running
    if isinstance(d, bool):
        out["died_within_60s"] = d
    elif "ttd" in out:
        out["died_within_60s"] = out["ttd"] <= 60
    return out


def fx_seed(cfg):
    """The numeric cfg.factorial.seed of a policy cfg dict (bot.js uses it when Number.isFinite), else None."""
    fac = cfg.get("factorial") if isinstance(cfg, dict) else None
    return _num(fac.get("seed")) if isinstance(fac, dict) else None


def policy_fx_seed(path):
    """fx_seed of the policy.json at path (the file bot.js loads for this browser session), None if unreadable."""
    try:
        with open(path) as f:
            return fx_seed(json.load(f).get("cfg"))
    except Exception:
        return None


def factor_fields(h, life_s, live=None, session_seed=None):
    """Game-line fields of the runtime factors (module doc) from bot.js history() at death (h, may be None) and the
    mid-life read of __slitherRL.factors (live). life_s: the tester's life length (first to last alive probe).
    session_seed: fx_seed of the policy file this browser session loaded. Every field is left out when bot.js does
    not report it (older extensions, no factor cfg)."""
    out = {}
    h = h if isinstance(h, dict) else {}
    fac, lf = _norm_factors(h.get("factors")), _norm_factors(live)
    if fac is None and lf is not None:
        fac, out["factors_src"] = lf, "live"
    if fac is not None:
        out["factors"] = fac
        if lf is not None and lf != fac:
            out["factors_mismatch"] = lf
    if isinstance(h.get("__cfg"), dict) and h["__cfg"]:
        out["fx_cfg"] = h["__cfg"]
    # cfg.factorial.seed: bot.js restarts its mulberry32 stream at every policy load, i.e. every browser session (play()
    # relaunches every 1-4 games), so the draws repeat session after session: not randomized (drop them from comparisons)
    if fac is not None and (session_seed is not None or fx_seed(out.get("fx_cfg")) is not None):
        out["fx_seeded"] = True
    if h.get("ver"):
        out["ext_ver"] = h["ver"]
    if isinstance(h.get("escape"), dict):
        out["esc_info"] = {k: v for k, v in h["escape"].items() if _num(v) is not None}
    t0_, t1_ = _num(h.get("life_t0")), _num(h.get("life_end"))
    bot_s = (t1_ - t0_) / 1000 if t0_ is not None and t1_ is not None and t1_ >= t0_ else None
    if bot_s is not None:
        out["bot_life_s"] = round(bot_s, 2)  # bot.js's clock: first decision tick of the life -> its end
    eps = h.get("episodes")
    if isinstance(eps, list) and (eps or isinstance(h.get("escape"), dict)):
        # ttd on bot.js's clock (life_end - life_t0), else the tester's clock
        ls = bot_s if bot_s is not None else (life_s + LIFE_LAG_S if life_s is not None else None)
        out["escape"] = [x for x in (_episode(e, ls) for e in eps if isinstance(e, dict)) if x is not None]
        if out["escape"]:
            out["escape_clock"] = "bot" if bot_s is not None else "tester"
    duty = h.get("duty")
    if isinstance(duty, dict):
        d = {}
        for k, v in duty.items():
            if _num(v) is not None:
                d[k] = int(v) if k in ("n", "edge_ticks") else round(float(v), 4)  # counts stay counts
            elif isinstance(v, dict):  # edge_zone {near_wall, band, interior}
                d.update({f"{k}.{k2}": round(float(v2), 4) for k2, v2 in v.items() if _num(v2) is not None})
        if d:
            out["duty"] = d
    # the same override shares over the recorded steps (last ~15 s): a cross-check of duty, and the pre-death behaviour;
    # only for a history of a factor life (without a factor cfg bot.js's per-step flags are all 0)
    n = len(h.get("steer") or []) if _norm_factors(h.get("factors")) is not None else 0
    d15 = {}
    for key, name, codes in (("dec_override", "dec", (1,)), ("edge_override", "edge_band", (1,)), ("edge_override", "edge_wall", (2,)),
                             ("esc_state", "esc_shadow", (1,)), ("esc_state", "esc_act", (2,)), ("esc_state", "esc_nodir", (3,))):
        a = h.get(key)
        if isinstance(a, list) and a and len(a) == n:
            d15[name] = round(sum(1 for x in a if x in codes) / n, 4)
    if d15:
        d15["n"] = n
        out["duty15"] = d15
    for keys, name in ((("tick_dt",), "tick_dt"), (("tick_cost_ms", "tick_ms"), "tick_work")):
        v = next((h[k] for k in keys if isinstance(h.get(k), dict)), None)
        if isinstance(v, dict) and _num(v.get("p50")) is not None and _num(v.get("p90")) is not None:
            out[name] = {"p50": round(float(v["p50"]), 2), "p90": round(float(v["p90"]), 2), "src": "bot"}
            if _num(v.get("n")) is not None:
                out[name]["n"] = int(v["n"])
    t = [x for x in (h.get("t") or []) if _num(x) is not None]
    if "tick_dt" not in out and len(t) > 20:  # older bot.js: decision-tick spacing over the recorded steps
        dt = [b - a for a, b in zip(t, t[1:]) if 0 < b - a < 5000]
        if dt:
            out["tick_dt"] = {"p50": round(_pctl(dt, 0.5), 2), "p90": round(_pctl(dt, 0.9), 2), "src": "hist15", "n": len(dt)}
    return out


def traj_flags(h):
    """real_traj npz extras: the per-step factor flags (same length as steer), the life's factors [decode, edge(, fast,
    ...)] and their names (factor_names)."""
    import numpy as np
    out, n = {}, len(h.get("steer") or [])
    for k in ("dec_override", "edge_override", "esc_state"):
        a = h.get(k)
        if n and isinstance(a, list) and len(a) == n and all(_num(x) is not None for x in a):
            out[k] = np.array(a, dtype=np.int8)
    f = _norm_factors(h.get("factors"))
    if f is not None:
        out["factors"] = np.array(list(f.values()), dtype=np.int8)
        out["factor_names"] = np.array(list(f))
    return out


FACTOR_LETTER = {"decode": "D", "edge": "E", "fast": "F"}  # the HUD's letters (others: their first letter)


def fx_tag(game):
    """The HUD's factor combo of a game line: 'D+E', 'D+F', 'E', '-', ..., or '' when not a factorial life."""
    f = game.get("factors")
    if not f:
        return ""
    return ("+".join(FACTOR_LETTER.get(k, k[:1].upper()) for k, v in f.items() if v) or "-") + (" SEEDED" if game.get("fx_seeded") else "")


disc_streak = 0
opp_seq = 0


def save_opp(page, label):
    """Drain the page's opponent recorder (bot.js takeOpp) into runs/opp_rec/<label>_<time>_<pid>_<seq>.npz:
      obs   float16 [n, 298]  observation from the opponent's point of view (bot.js buildObs)
      meta  float64 [n, 7]    [t_ms, snake id, ang, wang, sp, sct, fam]
      aux   float64 [n, k]    columns named in aux_cols (fmt 'opp-v2': uid, inferred boost, previous offset, ...)
      fmt, session, ver, dropped   (files without fmt are 'opp-v1': obs SC+4 always 0, SC+8/9 = heading change)"""
    global opp_seq
    try:
        h = page.evaluate("() => window.__slitherRL && __slitherRL.takeOpp ? __slitherRL.takeOpp() : null")
        if not h or h["n"] <= 0:
            return
        import base64, numpy as np
        n, dim = h["n"], h["dim"]
        raw = base64.b64decode(h["obs"])
        if len(raw) != n * dim * 4:
            raise ValueError(f"obs bytes {len(raw)} != {n}x{dim}x4")
        obs = np.frombuffer(raw, dtype="<f4").reshape(n, dim)
        meta = np.array(h["meta"], dtype=np.float64).reshape(n, 7)  # JSON null (missing field) -> nan
        extra = {}
        if "aux" in h:
            cols = list(h["auxCols"])
            extra = dict(aux=np.array(h["aux"], dtype=np.float64).reshape(n, len(cols)), aux_cols=np.array(cols),
                         fmt=np.array(h["fmt"]), session=np.int64(h["session"]), ver=np.array(h.get("ver") or ""),
                         dropped=np.int64(h.get("dropped") or 0))
        os.makedirs(OPP, exist_ok=True)
        opp_seq += 1
        np.savez_compressed(os.path.join(OPP, f"{label}_{time.strftime('%m%d_%H%M%S')}_{os.getpid()}_{opp_seq}.npz"),
                            obs=obs.astype(np.float16), meta=meta, **extra)
    except Exception as e:
        print("opp save failed", repr(e)[:100], flush=True)


def save_scene(txt, label, game, final_seen, kind="end"):
    """Write bot.js's death scene (SCENE_JS text) to death_scenes/<label>_<time>.json.gz (gzip, compact JSON; a name
    already taken gets _2, _3, ...); returns the file name, or None when there is no scene (no frames). Format v1 (bot.js
    DEATH-SCENE RECORDER):
      v 1, label, policy, ext, t_end_ms (death or censor time, performance.now() ms like the frames' t), grd, flux_grd,
      me_id, dt_ms 500, frames [{t, me_id, snakes [{id, x, y, ang, wang, sp, sc, sct, S, boost 0/1/null, pts flat [x, y, ...]
      head to tail}] (ours first; snakes with any point within 3500 px), foods flat [x, y, sz, ...] (within 3000 px),
      act {steer_off, boost}, (lag: true)}] oldest first (the last 20 s at 2 Hz, up to t_end_ms);
      from bot.js also death (true: a kill, our snake's .dead set by the server's kill message / false: no kill message,
      i.e. socket closed, kicked or quit / null: the life still running), ended, t_end_src ("dead_mtm": the client's
      performance.now() death stamp | "tick" | "now"), life_t0_ms;
      added here: censored (true unless the end was a kill: bot.js death false or the life still running; a death null
      on an ended life, which bot.js >= 0.1.15 does not produce, falls back to the "final length" text, weak evidence
      since a disconnect shows it too) and game {t, max_len, final, seconds, death tags, ckpt (, factors)} = the game
      line's fields (the line's "t" and the scene file name pair the two).
    Testers share runs/: the scene is written to a private temp file (host, pid, random tag: never
    a .json.gz name, so scene_bench skips it) and then claimed under its final name in one atomic step (a hard link,
    which fails if the name exists; else an O_EXCL create of the name, then a rename over it), so two testers on one
    label that finish in the same second never write the same file or lose a scene."""
    import gzip, socket, uuid
    sc = json.loads(txt) if txt else None
    if not isinstance(sc, dict) or not sc.get("frames"):
        return None
    death = sc.get("death")
    sc["label"] = label
    sc["censored"] = bool(death is False or sc.get("ended") is False or (death is None and not final_seen))
    sc["kind"] = kind  # "end": the life's end (death or censored) | "mid": a random moment of a running life (censored)
    g = {k: game[k] for k in ("t", "max_len", "final", "seconds", "death", "ckpt", "factors", "mid_s") if k in game}
    frames = sc.pop("frames")
    sc["game"] = g
    sc["frames"] = frames  # last: the header stays readable at the top of the file
    os.makedirs(SCENES, exist_ok=True)
    stem = f"{label}_{time.strftime('%m%d_%H%M%S')}" + ("_mid" if kind == "mid" else "")
    tmp = os.path.join(SCENES, f".{stem}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=SCENE_GZ_LEVEL) as f:
            f.write(json.dumps(sc, separators=(",", ":")).encode())  # filename "": no temp name in the gzip header
        for k in range(1, 1000):
            fn = stem + (f"_{k}" if k > 1 else "") + ".json.gz"
            path = os.path.join(SCENES, fn)
            try:
                os.link(tmp, path)  # atomic: fails if the name exists; readers never see a partial file
                return fn
            except FileExistsError:
                continue
            except OSError:  # no hard links on this file system: reserve the name, then move the file over it
                try:
                    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                except FileExistsError:
                    continue
                try:
                    os.replace(tmp, path)  # an empty placeholder is visible for this rename only
                except BaseException:
                    os.remove(path)  # never leave the empty placeholder behind (scene_bench would choke on it)
                    raise
                return fn
        raise RuntimeError(f"no free scene name for {stem}")
    finally:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass


def play(policy, games, label, max_game_min=40, url="http://slither.com/io", userscript=None):
    global disc_streak
    os.makedirs(DEATHS, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="slrl_")
    ext = os.path.join(tmp, "ext")
    shutil.copytree(EXT, ext)
    if policy:
        shutil.copy(policy, os.path.join(ext, "policy.json"))
    session_seed = policy_fx_seed(os.path.join(ext, "policy.json")) if not userscript else None
    if session_seed is not None:
        print(f"[{label}] WARNING: policy cfg.factorial.seed = {session_seed:g}: bot.js replays the same factor draws in every "
              f"browser session, so these games' factors are not randomized (lines get fx_seeded; drop them from comparisons)", flush=True)
    shots =[os.path.join(tmp, f"f{i}.jpg") for i in range(3)]  # ring of the last 3 frames
    fi = 0
    results = []
    try:
        with sync_playwright() as pw:
            ctx = pw.chromium.launch_persistent_context(
                os.path.join(tmp, "profile"), channel="chromium", headless=True, viewport={"width": 800, "height": 450},
                args=(["--mute-audio"] if userscript else [f"--disable-extensions-except={ext}", f"--load-extension={ext}", "--mute-audio"]))
            page = ctx.new_page()
            page.add_init_script(TRACKER)
            page.add_init_script("window.__slitherRL_rec = true;")
            page.add_init_script(RENDER_THROTTLE)
            last_opp = time.time()
            for attempt in range(4):
                try:
                    page.goto(url, wait_until="commit", timeout=120000)
                    page.wait_for_function("() => typeof play_btn !== 'undefined'", timeout=120000)
                    if userscript:  # benchmark: third-party bot instead of the extension
                        page.add_script_tag(content=USERSCRIPT_SHIM)
                        page.add_script_tag(content=open(userscript).read())
                        page.add_script_tag(content=USERSCRIPT_RESPAWN)
                    break
                except Exception as e:
                    print("load retry", attempt, repr(e)[:80], flush=True)
                    time.sleep(20 * (attempt + 1))
            else:
                raise RuntimeError("could not load game page")
            game, t0, last_ctx = None, time.time(), []
            probe_fail_since = None
            states, last_state = [], 0.0
            last_alive, last_beat = time.time(), 0
            # the session budget only stops NEW games: a game in progress always runs to its end, however long (dropping
            # or cutting it would remove exactly the longest, biggest games from the stats)
            while len(results) < games and (time.time() - t0 < games * max_game_min * 60 or game is not None):
                time.sleep(1.0)
                try:
                    s = page.evaluate(PROBE)
                    probe_fail_since = None
                except Exception as e:
                    print("probe error", e, flush=True)
                    probe_fail_since = probe_fail_since or time.time()
                    if time.time() - probe_fail_since >= 60:  # the page is gone: never write a partial game as a result
                        if game is not None:
                            with open(CRASHES, "a") as f:
                                f.write(json.dumps({**game, "label": label, "t": time.strftime("%Y-%m-%d %H:%M:%S"), "crash": True}) + "\n")
                        print(f"[{label}] !!! page unresponsive for 60 s: in-progress game (if any) logged to crashes.jsonl, "
                              f"EXCLUDED from results; relaunching the browser", flush=True)
                        break
                    continue
                if time.time() - last_beat > 60:
                    last_beat = time.time()
                    print(f"  . {label} alive={s['alive']} len={s.get('len')} rank={s['rank']}/{s['of']}", flush=True)
                if s["alive"]:
                    last_alive = time.time()
                elif time.time() - last_alive > 300:
                    print(f"[{label}] watchdog: no live game for 5 min, relaunching browser", flush=True)
                    break
                if time.time() - last_opp > 30:
                    last_opp = time.time()
                    save_opp(page, label)
                if s["alive"] and s.get("len"):
                    if game is None:
                        game = {"start": time.time(), "max_len": 0, "best_rank": 10 ** 9, "ckpt": s["ckpt"], "len_curve": []}
                        states, last_state = [], 0.0
                    if time.time() - last_state >= STATE_EVERY:
                        last_state = time.time()
                        try:
                            st_ = page.evaluate(STATE_JS)
                            if st_:
                                states.append((st_["f"], st_["S"], time.time() - game["start"], st_["n"]))
                        except Exception:
                            pass
                    if "_mid_next" not in game:
                        game["_mid_next"] = game["start"] + MID_FIRST_S + random.expovariate(1 / MID_MEAN_S)
                    if time.time() >= game["_mid_next"]:  # a random-moment scene (see SCENE_MID_JS)
                        game["_mid_next"] = time.time() + random.expovariate(1 / MID_MEAN_S)
                        try:
                            mid_s = round(time.time() - game["start"], 1)
                            fn_ = save_scene(page.evaluate(SCENE_MID_JS), label, {**game, "t": time.strftime("%Y-%m-%d %H:%M:%S"),
                                             "mid_s": mid_s, "max_len": game["max_len"]}, True, kind="mid")
                            if fn_:
                                game.setdefault("mid_scenes", []).append(fn_)
                        except Exception as e:
                            print("mid scene failed", repr(e)[:100], flush=True)
                    game["max_len"] = max(game["max_len"], s["len"])
                    game["kills"] = max(game.get("kills", 0), s.get("kills", 0))
                    while len(game.setdefault("kill_t", [])) < game["kills"]:  # seconds into the life of each kill
                        game["kill_t"].append(round(time.time() - game["start"], 1))
                    if s["rank"] > 0:
                        game["best_rank"] = min(game["best_rank"], s["rank"])
                        game["players"] = s["of"]
                    while len(game["len_curve"]) <= int(time.time() - game["start"]) // 15:  # one mark per 15 s of life
                        game["len_curve"].append(s["len"])
                    game["last_len"] = s["len"]
                    if "_fac_live" not in game and time.time() - game["start"] >= FACTORS_AT_S:  # once per life
                        try:
                            game["_fac_live"] = page.evaluate(FACTORS_JS)
                        except Exception:
                            game["_fac_live"] = None
                    game["_alive_t"] = time.time()  # last probe that saw us alive (life length for escape ttd)
                    if time.time() - game.get("_cal", 0) > 20:
                        game["_cal"] = time.time()
                        try:
                            c = page.evaluate(CALIB_JS)
                            if c:
                                c["t"] = time.time()
                                with open(CALIB, "a") as f:
                                    f.write(json.dumps(c) + "\n")
                        except Exception:
                            pass
                    if s["dctx"]:
                        last_ctx = s["dctx"]
                    try:
                        page.screenshot(path=shots[fi % 3], type="jpeg", quality=50)
                        fi += 1
                    except Exception:
                        pass
                elif game is not None and not s["playing"]:
                    game["shield"] = None
                    h = None
                    try:
                        h = page.evaluate(HISTORY_JS)
                        if h and h.get("shield") and isinstance(h.get("sh"), list) and h["sh"]:  # shield on: share overridden
                            game["shield"] = round(sum(1 for x in h["sh"] if x) / len(h["sh"]), 3)
                        mac = {}
                        if h and h.get("nSteer"):  # steering macro policy: steer == macroIdx is ENCIRCLE, not an offset
                            import numpy as np
                            steers = h.get("steer") or []
                            game["n_steer"] = int(h["nSteer"])
                            game["encircle_last"] = round(sum(x == h["macroIdx"] for x in steers) / max(1, len(steers)), 3)
                            mac = dict(n_steer=np.int64(h["nSteer"]), macro_idx=np.int64(h["macroIdx"]))
                        if h and h["n"] > 20:
                            import base64, numpy as np
                            os.makedirs(TRAJ, exist_ok=True)
                            obs = np.frombuffer(base64.b64decode(h["obs"]), dtype="<f4").reshape(h["n"], h["dim"])
                            np.savez_compressed(os.path.join(TRAJ, f"{label}_{time.strftime('%m%d_%H%M%S')}.npz"), obs=obs.astype(np.float16),
                                                steer=np.array(h["steer"]), boost=np.array(h["boost"]), S=np.array(h["S"], dtype=np.float32),
                                                t=np.array(h.get("t", []), dtype=np.float64), geom="logical-v2", **mac, **traj_flags(h))
                    except Exception as e:
                        print("history save failed", repr(e)[:100], flush=True)
                    scene_txt = None
                    try:  # death scene (bot.js >= 0.1.15): taken now, written below once the game line is complete
                        scene_txt = page.evaluate(SCENE_JS)
                    except Exception as e:
                        print("scene read failed", repr(e)[:100], flush=True)
                    try:  # runtime factors (bot.js >= 0.1.13): factors, escape episodes, duty cycles, tick timing
                        game.update(factor_fields(h, game.get("_alive_t", time.time()) - game["start"], game.get("_fac_live"), session_seed))
                    except Exception as e:
                        print("factor fields failed", repr(e)[:100], flush=True)
                    if states:
                        try:
                            import numpy as np
                            os.makedirs(STATES, exist_ok=True)
                            np.savez_compressed(os.path.join(STATES, f"{label}_{time.strftime('%m%d_%H%M%S')}.npz"),
                                                obs=np.array([x[0] for x in states], dtype=np.float16), S=np.array([x[1] for x in states], dtype=np.float32),
                                                age_s=np.array([x[2] for x in states], dtype=np.float32), n_known=np.array([x[3] for x in states], dtype=np.int32))
                        except Exception as e:
                            print("state save failed", repr(e)[:100], flush=True)
                    game["final"] = s["final"] if s["final"] is not None else game.get("last_len")
                    game["seconds"] = round(time.time() - game.pop("start"))
                    for k_ in ("_cal", "_fac_live", "_alive_t", "_mid_next"):
                        game.pop(k_, None)
                    game["reached_1"] = game["best_rank"] == 1
                    game["label"] = label
                    if s.get("dctx"):
                        last_ctx = s["dctx"]
                    game["death"] = classify(last_ctx)
                    game["death_ctx"] = last_ctx[-6:]
                    game["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    frames = [shots[(fi + k) % 3] for k in range(3) if os.path.exists(shots[(fi + k) % 3])]
                    if frames:
                        fn = f"{label}_{time.strftime('%H%M%S')}_{game['max_len']}.jpg"
                        strip(frames, os.path.join(DEATHS, fn))
                        game["death_shot"] = fn
                    fi = 0
                    for f_ in shots:
                        if os.path.exists(f_):
                            os.remove(f_)
                    if game["seconds"] < 5 and game["max_len"] <= 15:
                        with open(DISC, "a") as f:
                            f.write(json.dumps(game) + "\n")
                        print(f"[{label}] disconnected right after spawn; backing off", flush=True)
                        disc_streak += 1
                        save_opp(page, label)
                        ctx.close()
                        time.sleep(min(600, 120 * disc_streak))
                        return results
                    disc_streak = 0
                    if scene_txt:
                        try:
                            fn_ = save_scene(scene_txt, label, game, s.get("final") is not None)
                            if fn_:
                                game["scene"] = fn_
                        except Exception as e:
                            print("scene save failed", repr(e)[:100], flush=True)
                    results.append(game)
                    append_result(game)
                    print(f"[{label}] max {game['max_len']} kills {game.get('kills', 0)} rank {game['best_rank']}/{game.get('players')} "
                          f"{game['seconds']}s died: {','.join(game['death'])}"
                          + (f" encircle(last 15 s) {100 * game['encircle_last']:.0f}%" if "encircle_last" in game else "")
                          + (f" fx {fx_tag(game)}" if game.get("factors") else "")
                          + (f" escape {sum(e['mode'] == 'act' for e in game['escape'])} act / {sum(e['mode'] == 'shadow' for e in game['escape'])} shadow"
                             if game.get("escape") else ""), flush=True)
                    game, last_ctx = None, []
            save_opp(page, label)  # the last <30 s of recordings would otherwise die with the browser
            ctx.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy", nargs="?", help="policy.json (default: the one in extension/)")
    p.add_argument("--games", type=int, default=5)
    p.add_argument("--label", default="manual")
    p.add_argument("--userscript", default=None, help="benchmark a bot userscript instead of the extension")
    a = p.parse_args()
    play(a.policy, a.games, a.label, userscript=a.userscript)
