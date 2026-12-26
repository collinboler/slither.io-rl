"""Behaviour cloning of the players near our snake (runs/opp_rec, written by real_eval.py) into simulator opponents.

  python bc_opponents.py              ../runs/opp_rec -> ../runs/bc_opponent.pt
  python bc_opponents.py --dry-run    self-check on synthetic recordings
Labels: steer = the action whose offset is nearest to the player's wanted heading; boost = the player's inferred boost state."""
import argparse, copy, glob, json, math, os, re, shutil, sys, tempfile, time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")

try:  # single source of truth when torch is installed (sim.py imports torch)
    from sim import ACT_OFFSETS, N_STEER, OBS_DIM, K, N_SCALARS, BOOST_SP, MSCPS
except ImportError:  # numpy-only machine: enough to load, label and split (mirror of sim.py)
    K, N_SCALARS, BOOST_SP, MSCPS = 32, 10, 14.0, 430
    OBS_DIM = 9 * K + N_SCALARS
    ACT_OFFSETS = [0.0, 0.05, -0.05, 0.15, -0.15, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0, 1.6, -1.6, 2.3, -2.3, math.pi]
    N_STEER = len(ACT_OFFSETS)

OFFS = np.array(ACT_OFFSETS, dtype=np.float64)
SC = 9 * K  # first scalar
I_SC, I_SCT, I_SP, I_MD, I_PREV_SIN, I_PREV_COS = SC + 1, SC + 2, SC + 3, SC + 4, SC + 8, SC + 9
FEAT_NAMES = {I_SP: "own speed sp/14", I_MD: "last boost command", I_PREV_SIN: "sin(previous offset)",
              I_PREV_COS: "cos(previous offset)"}
MASK = {"memoryless": [I_SP, I_MD, I_PREV_SIN, I_PREV_COS], "markov": [I_SP]}
META_COLS = 7
V2_COLS = ("uid", "boost", "prev_off_bin")
FNAME = re.compile(r"^(.*)_(\d{4})_(\d{6})_(\d+)(?:_(\d+))?$")  # <label>_<mmdd>_<HHMMSS>_<pid>[_<seq>]
SIZE_BUCKETS = [(0, 50), (50, 150), (150, 300), (300, 10 ** 9)]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- labels

def wrap(a):
    return np.remainder(a + np.pi, 2 * np.pi) - np.pi


def nearest_bin(off):
    """Index into ACT_OFFSETS of the nearest steering offset (angular distance; ties -> lower index, like bot.js snapOff)."""
    return np.abs(wrap(np.asarray(off, np.float64)[..., None] - OFFS)).argmin(-1)


def normal_speed(sct):
    return 5.39 + 0.4 * np.minimum(6.0, 1 + (sct - 2) / 106)


# ---------------------------------------------------------------- loading

def load_file(path, args):
    """One recording -> dict of per-row arrays for its usable rows, or a 'code: detail' string saying why it is skipped."""
    try:
        with np.load(path, allow_pickle=False) as z:
            names = set(z.files)
            obs, meta = z["obs"], z["meta"]
            aux = z["aux"] if "aux" in names else None
            cols = [str(c) for c in z["aux_cols"]] if "aux_cols" in names else []
            fmt = str(z["fmt"]) if "fmt" in names else "opp-v1"
    except Exception as e:
        return f"unreadable: {type(e).__name__}"
    if obs.ndim != 2 or obs.shape[1] < OBS_DIM:
        return f"obs shape: {obs.shape}"
    obs = obs[:, :OBS_DIM]  # extension >= 0.1.11 records the 401-wide v2 obs; the human-like model reads the v1 prefix
    if meta.ndim != 2 or meta.shape != (len(obs), META_COLS):
        return f"meta shape: {meta.shape} for {len(obs)} rows"
    n = len(obs)
    if n == 0:
        return "empty: 0 rows"
    A = {}
    if aux is not None:
        if aux.ndim != 2 or aux.shape != (n, len(cols)):
            return f"aux shape: {aux.shape} for {n} rows, {len(cols)} columns"
        A = {c: aux[:, i].astype(np.float64) for i, c in enumerate(cols)}
    v2 = all(c in A for c in V2_COLS)
    obs = obs.astype(np.float16, copy=False)
    meta = meta.astype(np.float64)
    t, sid, ang, wang, sp, sct = (meta[:, i] for i in range(6))

    keep, drop = np.ones(n, bool), Counter()

    def cut(bad, why):
        b = bad & keep
        if b.any():
            drop[why] += int(b.sum())
            keep[b] = False

    with np.errstate(invalid="ignore"):
        cut(~np.isfinite(wang), "wang_missing")
        cut(~np.isfinite(meta[:, :6]).all(1), "meta_nonfinite")
        if v2:
            cut(~np.isfinite(np.stack([A[c] for c in V2_COLS], 1)).all(1), "aux_nonfinite")
        cut(~np.isfinite(obs).all(1), "obs_nonfinite")
        cut(~((sp > 0) & (sp < 30) & (sct >= 1) & (sct < 1e4)), "implausible")
        # alignment: obs SC+3 is o.sp / 14 taken in the same JS call as meta sp; a mismatch means rows got shuffled
        cut(np.abs(obs[:, I_SP].astype(np.float64) * BOOST_SP - sp) > 0.05 + 0.002 * np.abs(sp), "obs_meta_mismatch")
        if args.min_view > 0 and "known_r" in A and "dist" in A:
            cut(A["known_r"] - A["dist"] < args.min_view, "view_truncated")

    # rows grouped by snake (opp-v2: by life = client snake object), in recorded order
    life = A["uid"] if v2 else sid
    idx = np.flatnonzero(keep)
    order = np.argsort(life[idx], kind="stable")
    o, ks = idx[order], life[idx][order]
    same = np.r_[False, ks[1:] == ks[:-1]]
    dt = np.r_[np.inf, np.diff(t[o])]
    lives = int((~same).sum())
    if v2:
        # uid is per client snake object, so a respawn or a reused id is already a new life, and the recorder only
        # records a snake that has a fresh previous tick: nothing to drop, just count id reuse
        id_reuse = len(set(zip(sid[idx].tolist(), life[idx].tolist()))) - len(set(sid[idx].tolist()))
    else:
        # opp-v1 has no life id: the same id coming back as a much smaller snake (or the clock going backwards) is a
        # new life reusing the id; bot.js then built that row's previous-heading feature from the dead snake
        prev_sct = np.r_[0.0, sct[o][:-1]]
        respawn = same & ((dt <= 0) | (prev_sct - sct[o] > np.maximum(5.0, 0.25 * prev_sct)))
        id_reuse = int(respawn.sum())
        lives += id_reuse
        bad = np.zeros(n, bool)
        bad[o[respawn]] = True
        cut(bad, "respawn")

    b_next = np.full(n, -1, np.int64)
    if v2:  # the boost state at the next record of the same life (markov label); o has no rows cut after it was built
        nx = np.zeros(len(o), bool)
        nx[:-1] = same[1:] & (dt[1:] > 0) & (dt[1:] <= args.next_ms)
        j = np.flatnonzero(nx)
        b_next[o[j]] = A["boost"][o[j + 1]] > 0.5

    sel = np.flatnonzero(keep)
    off = wrap(wang[sel] - ang[sel])
    sp_rule = sp[sel] > normal_speed(sct[sel]) + args.boost_margin
    b_now = A["boost"][sel] > 0.5 if v2 else sp_rule
    view = None
    if v2 and "known_r" in A and "dist" in A:
        view = (A["known_r"] - A["dist"])[sel]
    return dict(
        path=path, fmt=fmt, v2=v2, rows=n, drop=drop, lives=lives, id_reuse=id_reuse, view=view,
        md_nonzero=int((obs[sel, I_MD] != 0).sum()),
        rule_agree=int((sp_rule == b_now).sum()) if v2 else None, rule_boost=int(sp_rule.sum()),
        obs=obs[sel], steer=nearest_bin(off).astype(np.int64), off=off, sct=sct[sel], t=t[sel], sid=sid[sel],
        b_now=b_now.astype(np.int64), b_next=b_next[sel],
        prev=nearest_bin(A["prev_off_bin"][sel]).astype(np.int64) if v2 else np.full(len(sel), -1, np.int64))


def load_all(args):
    paths = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    if args.max_files:
        paths = sorted(paths, key=os.path.getmtime)[-args.max_files:]
    files, skipped, examples = [], Counter(), {}
    t0 = time.time()
    for i, p in enumerate(paths):
        r = load_file(p, args)
        if isinstance(r, str):
            code, _, detail = r.partition(": ")
            skipped[code] += 1
            examples.setdefault(code, f"{os.path.basename(p)}: {detail}")
        elif len(r["steer"]):
            files.append(r)
        else:
            skipped["no usable rows"] += 1
            examples.setdefault("no usable rows", f"{os.path.basename(p)}: {dict(r['drop'])}")
        if (i + 1) % 500 == 0:
            log(f"  loaded {i + 1}/{len(paths)} files ({time.time() - t0:.0f}s)")
    return files, dict(found=len(paths), skipped=dict(skipped), examples=examples)


def choose_mode(files, args):
    v2_rows = sum(len(f["steer"]) for f in files if f["v2"])
    mode = args.mode
    if mode == "auto":
        mode = "markov" if v2_rows >= max(1, args.markov_min_rows) else "memoryless"
    use = [f for f in files if f["v2"]] if mode == "markov" else files
    if not use:
        raise SystemExit("--mode markov needs opp-v2 recordings (aux uid/boost/prev_off_bin); none are usable")
    return mode, use, v2_rows


# ---------------------------------------------------------------- split

def group_of(path, minutes):
    """Files of one tester process within one time block: adjacent 30 s drains share the same opponents."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = FNAME.match(stem)
    if not m or minutes <= 0:
        return stem
    _, md, hms, pid, _ = m.groups()
    return f"{pid}_{md}_{(int(hms[:2]) * 60 + int(hms[2:4])) // minutes}"


def split(files, args):
    """-> train parts, val parts, how. A part is (file, row slice); whole groups of files go to val, never single rows."""
    rows = [len(f["steer"]) for f in files]
    for how, key in (("group" if args.group_min > 0 else "file", lambda f: group_of(f["path"], args.group_min)),
                     ("file", lambda f: f["path"])):
        keys = [key(f) for f in files]
        uniq = sorted(set(keys))
        if len(uniq) >= 2:
            break
    else:  # a single file: its last part in time is val (only the boundary can leak)
        f, n = files[0], rows[0]
        c = min(max(int(round(n * (1 - args.val_frac))), 1), n - 1)
        return [(f, slice(0, c))], [(f, slice(c, n))], "rows (single file: last part in time is val)", (1, 1)
    g_rows = Counter()
    for k, r in zip(keys, rows):
        g_rows[k] += r
    perm = np.random.default_rng(args.seed).permutation(len(uniq))
    val, got, total = set(), 0, sum(rows)
    for i in perm[:-1]:  # never every group
        if val and got >= args.val_frac * total:
            break
        val.add(uniq[i])
        got += g_rows[uniq[i]]
    tr = [(f, slice(None)) for f, k in zip(files, keys) if k not in val]
    va = [(f, slice(None)) for f, k in zip(files, keys) if k in val]
    return tr, va, how, (len(uniq) - len(val), len(val))


def assemble(parts, mode):
    d = {k: np.concatenate([f[k][s] for f, s in parts]) for k in ("obs", "steer", "off", "sct", "b_now", "b_next", "prev")}
    d["boost"] = d["b_next"] if mode == "markov" else d["b_now"]
    d["obs"][:, MASK[mode]] = 0  # the concatenation is a copy
    d["files"] = sorted({os.path.basename(f["path"]) for f, _ in parts})
    return d


# ---------------------------------------------------------------- metrics (numpy)

def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def prior_of(y, n_cls):
    c = np.bincount(y[y >= 0], minlength=n_cls).astype(np.float64)
    return (c + 1) / (c.sum() + n_cls)


def auc(p, y):
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if not pos or not neg:
        return None
    order = np.argsort(p, kind="mergesort")
    _, first, cnt = np.unique(p[order], return_index=True, return_counts=True)
    r = np.empty(len(p))
    r[order] = np.repeat(first + (cnt + 1) / 2, cnt)  # 1-based ranks, ties averaged
    return (r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)


def steer_metrics(ls, y, off, prior, prev=None):
    n = len(y)
    if not n:
        return {"n": 0}
    p = softmax(ls)
    pred = p.argmax(1)
    maj = int(prior.argmax())
    present = np.unique(y)
    turn = (np.abs(off) >= 0.3) & (np.abs(off) <= 2.6)  # clear left / right turns
    pdir = np.sign(OFFS[pred]) * (np.abs(OFFS[pred]) < 3)  # straight and straight-back have no side
    out = dict(
        n=n, acc=(pred == y).mean(), majority_offset=OFFS[maj], majority_acc=(y == maj).mean(),
        balanced_acc=np.mean([(pred[y == c] == c).mean() for c in present]), chance_balanced_acc=1 / len(present),
        top3_acc=(np.argsort(-p, 1)[:, :3] == y[:, None]).any(1).mean(),
        nll=-np.log(p[np.arange(n), y] + 1e-12).mean(), prior_nll=-np.log(prior[y]).mean(),
        angle_err=np.abs(wrap(OFFS[pred] - off)).mean(), angle_err_majority=np.abs(wrap(OFFS[maj] - off)).mean(),
        turn_rows=int(turn.sum()), turn_dir_acc=(pdir[turn] == np.sign(off[turn])).mean() if turn.any() else None)
    out["bits_gained_per_row"] = (out["prior_nll"] - out["nll"]) / math.log(2)
    if prev is not None and len(prev) == n and (prev >= 0).all():
        sw = prev != y
        out.update(copy_prev_acc=(~sw).mean(), switch_frac=sw.mean(), pred_switch_frac=(pred != prev).mean(),
                   acc_on_switch=(pred[sw] == y[sw]).mean() if sw.any() else None,
                   acc_on_stay=(pred[~sw] == y[~sw]).mean() if (~sw).any() else None)
    return out


def per_bin(ls, y):
    n = max(1, len(y))
    p = softmax(ls) if len(y) else np.zeros((0, N_STEER))
    pred = p.argmax(1)
    conf = np.bincount(y * N_STEER + pred, minlength=N_STEER ** 2).reshape(N_STEER, N_STEER)
    rows = []
    for c in np.argsort(OFFS, kind="stable"):
        nt, npred = conf[c].sum(), conf[:, c].sum()
        r = dict(bin=int(c), offset=OFFS[c], n=int(nt), true_frac=nt / n, pred_frac=npred / n,
                 mean_prob=p[:, c].mean() if len(y) else None,
                 recall=conf[c, c] / nt if nt else None, precision=conf[c, c] / npred if npred else None)
        if nt:
            top = int(conf[c].argmax())
            r.update(top_pred_offset=OFFS[top], top_pred_frac=conf[c, top] / nt)
        rows.append(r)
    return rows, conf


def boost_metrics(lb, y, prior, cur=None):
    v = y >= 0
    lb, y = lb[v], y[v]
    n = len(y)
    if not n:
        return {"n": 0}
    p1 = softmax(lb)[:, 1]
    pred = (p1 > 0.5).astype(np.int64)
    maj = int(prior[1] > prior[0])
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    out = dict(
        n=n, true_rate=y.mean(), acc=(pred == y).mean(), majority=maj, majority_acc=(y == maj).mean(),
        balanced_acc=(rec + spec) / 2 if rec is not None and spec is not None else None,
        precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec and rec else 0.0, auc=auc(p1, y),
        nll=-np.log(np.where(y == 1, p1, 1 - p1) + 1e-12).mean(), prior_nll=-np.log(prior[y]).mean(),
        mean_p=p1.mean(), pred_rate=pred.mean())
    if cur is not None:  # markov: the snake's current boost state -> its next one
        c = cur[v]
        out["copy_current_acc"] = (c == y).mean()
        for name, m in (("when_off", c == 0), ("when_on", c == 1)):
            if m.any():
                out[name] = dict(n=int(m.sum()), true_next_on=y[m].mean(), mean_p_on=p1[m].mean())
    return out


def by_size(ls, lb, d, maj):
    pred, p1 = softmax(ls).argmax(1), softmax(lb)[:, 1]
    out = []
    for lo, hi in SIZE_BUCKETS:
        m = (d["sct"] >= lo) & (d["sct"] < hi)
        if not m.any():
            continue
        vb = m & (d["boost"] >= 0)
        out.append(dict(sct=f"{lo}-{hi if hi < 10 ** 9 else 'max'}", n=int(m.sum()),
                        steer_acc=(pred[m] == d["steer"][m]).mean(), majority_acc=(d["steer"][m] == maj).mean(),
                        boost_rate=d["boost"][vb].mean() if vb.any() else None,
                        boost_mean_p=p1[vb].mean() if vb.any() else None))
    return out


def clean(x):
    """JSON-safe: numpy -> python, floats to 6 significant digits, nan/inf -> null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return float(f"{x:.6g}") if math.isfinite(x) else None
    return x


# ---------------------------------------------------------------- training (torch)

def class_weights(y, n_cls, args):
    """Per-class loss weights (n_c / mean n)^-power over present classes when the labels are skewed, else ones."""
    cnt = np.bincount(y[y >= 0], minlength=n_cls).astype(np.float64)
    nz = cnt > 0
    ratio = cnt[nz].max() / cnt[nz].min() if nz.sum() >= 2 else 1.0
    on = nz.sum() >= 2 and args.balance_power > 0 and (args.balance == "on" or (args.balance == "auto" and ratio > args.skew))
    w = np.ones(n_cls)
    if on:
        w[nz] = np.clip((cnt[nz] / cnt[nz].mean()) ** -args.balance_power, 1 / 20, 20)
        w /= (cnt * w).sum() / cnt.sum()  # mean weight 1 over the data (only the ratios matter)
    return w, bool(on), ratio


def train_eval(tr, va, mode, args):
    import torch
    import torch.nn.functional as F
    from ppo_model import Actor

    D = tr["obs"].shape[1]  # OBS_DIM, or OBS_DIM + 1 for an attack-conditioned clone
    assert D == va["obs"].shape[1] and D in (OBS_DIM, OBS_DIM + 1)
    torch.manual_seed(args.seed)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    ws_np, bal_s, ratio_s = class_weights(tr["steer"], N_STEER, args)
    wb_np, bal_b, ratio_b = class_weights(tr["boost"], 2, args)
    calibrate = not args.no_calibrate
    log(f"device {dev} | steer imbalance {ratio_s:.0f}x -> {'weighted' if bal_s else 'plain'} CE | "
        f"boost imbalance {ratio_b:.1f}x -> {'weighted' if bal_b else 'plain'} CE | calibrate {calibrate}")

    to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    Xtr, Str, Btr = to(tr["obs"]), to(tr["steer"]), to(tr["boost"])
    # optional per-row loss weights (bc_scenes.py upweights attack rows); None = every row 1 (as before)
    Wtr = to(np.asarray(tr["w"], np.float32)) if tr.get("w") is not None else None
    Xva, Sva, Bva = to(va["obs"]), to(va["steer"]), to(va["boost"])
    ws = torch.tensor(ws_np, dtype=torch.float32, device=dev)
    wb = torch.tensor(wb_np, dtype=torch.float32, device=dev)

    actor = Actor(in_dim=D).to(dev)
    if args.init:
        try:
            ck = torch.load(args.init, map_location="cpu", weights_only=False)
        except TypeError:  # torch < 1.13
            ck = torch.load(args.init, map_location="cpu")
        sd = dict(ck["actor"] if isinstance(ck, dict) and "actor" in ck else ck)
        if sd["l1.weight"].shape[1] < D:  # an OBS_DIM clone -> attack-conditioned: the flag input starts at weight 0
            w = sd["l1.weight"]
            sd["l1.weight"] = torch.cat([w, w.new_zeros(w.shape[0], D - w.shape[1])], 1)
        actor.load_state_dict(sd)
        log(f"initialised from {args.init}")

    def losses(x, s, b, w=None):
        ls, lb = actor(x)
        v = b >= 0
        if w is None:
            l_b = F.cross_entropy(lb[v], b[v], weight=wb) if bool(v.any()) else lb.sum() * 0.0
            return F.cross_entropy(ls, s, weight=ws), l_b
        # = the class-weighted mean above with every row's weight multiplied by w (equal to it when w == 1)
        ws_r = ws[s] * w
        l_s = (F.cross_entropy(ls, s, reduction="none") * ws_r).sum() / ws_r.sum().clamp(min=1e-9)
        if not bool(v.any()):
            return l_s, lb.sum() * 0.0
        wb_r = wb[b[v]] * w[v]
        l_b = (F.cross_entropy(lb[v], b[v], reduction="none") * wb_r).sum() / wb_r.sum().clamp(min=1e-9)
        return l_s, l_b

    @torch.no_grad()
    def infer(X, S=None, B=None, chunk=32768):
        """-> steer logits, boost logits (numpy), weighted val losses (same objective as training)"""
        LS, LB, num_s, den_s, num_b, den_b = [], [], 0.0, 0.0, 0.0, 0.0
        for i in range(0, len(X), chunk):
            ls, lb = actor(X[i:i + chunk].float())
            if S is not None:
                s, b = S[i:i + chunk], B[i:i + chunk]
                num_s += F.cross_entropy(ls, s, weight=ws, reduction="sum").item()
                den_s += ws[s].sum().item()
                v = b >= 0
                if bool(v.any()):
                    num_b += F.cross_entropy(lb[v], b[v], weight=wb, reduction="sum").item()
                    den_b += wb[b[v]].sum().item()
            LS.append(ls.float().cpu())
            LB.append(lb.float().cpu())
        return torch.cat(LS).numpy(), torch.cat(LB).numpy(), num_s / max(den_s, 1e-9), num_b / max(den_b, 1e-9)

    opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=args.wd)
    n_tr = len(Xtr)
    bs = max(1, min(args.batch, n_tr))
    spe = max(1, n_tr // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * spe, eta_min=args.lr * 0.05)
    best, hist, bad, t0 = None, [], 0, time.time()
    for ep in range(1, args.epochs + 1):
        actor.train()
        perm = torch.randperm(n_tr, device=dev)
        sum_s = torch.zeros((), device=dev)
        sum_b = torch.zeros((), device=dev)
        for i in range(spe):
            j = perm[i * bs:(i + 1) * bs]
            l_s, l_b = losses(Xtr[j].float(), Str[j], Btr[j], None if Wtr is None else Wtr[j])
            loss = l_s + args.boost_coef * l_b
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            sched.step()
            sum_s += l_s.detach()
            sum_b += l_b.detach()
        actor.eval()
        ls, lb, vs, vb = infer(Xva, Sva, Bva)
        vloss = vs + args.boost_coef * vb
        row = dict(epoch=ep, train_steer=sum_s.item() / spe, train_boost=sum_b.item() / spe, val_steer=vs, val_boost=vb,
                   val_loss=vloss, val_steer_acc_weighted_head=(ls.argmax(1) == va["steer"]).mean(),
                   lr=sched.get_last_lr()[0], sec=time.time() - t0)
        hist.append(row)
        log(f"ep {ep:3d}  train {row['train_steer']:.4f}/{row['train_boost']:.4f}  val {vs:.4f}/{vb:.4f}  "
            f"steer acc {row['val_steer_acc_weighted_head']:.3f}  lr {row['lr']:.1e}  {row['sec']:.0f}s")
        if best is None or vloss < best[0] - 1e-5:
            best, bad = (vloss, ep, {k: v.detach().clone() for k, v in actor.state_dict().items()}), 0
        else:
            bad += 1
            if bad >= args.patience:
                log(f"early stop: val loss has not improved for {bad} epochs")
                break

    actor.load_state_dict(best[2])
    zero = MASK[mode]
    with torch.no_grad():
        actor.l1.weight[:, zero] = 0.0  # the saved Actor ignores the masked inputs, whatever the sim puts there
        if calibrate:  # weighted-CE optimum is w_c * p(c|x): remove log w_c to get the players' own frequencies back
            actor.out.bias[:N_STEER] -= torch.log(ws)
            actor.out.bias[N_STEER:] -= torch.log(wb)
        x = Xva[:4096].float()
        x2 = x.clone()
        x2[:, zero] = torch.rand(len(x), len(zero), device=dev) * 2 - 0.5
        (a1, b1), (a2, b2) = actor(x), actor(x2)
        inv = max((a1 - a2).abs().max().item(), (b1 - b2).abs().max().item())
    if inv > 1e-3:
        raise RuntimeError(f"saved Actor still depends on masked inputs (max logit change {inv})")

    ls, lb, _, _ = infer(Xva)  # the saved head
    shift_s = np.log(ws_np) if calibrate else -np.log(ws_np)  # saved -> the other head
    shift_b = np.log(wb_np) if calibrate else -np.log(wb_np)
    prior_s, prior_b = prior_of(tr["steer"], N_STEER), prior_of(tr["boost"], 2)
    prev = va["prev"] if mode == "markov" else None
    cur = va["b_now"] if mode == "markov" else None
    bins, conf = per_bin(ls, va["steer"])
    other = dict(steer=steer_metrics(ls + shift_s, va["steer"], va["off"], prior_s, prev),
                 boost=boost_metrics(lb + shift_b, va["boost"], prior_b, cur))
    sub = np.random.default_rng(args.seed).choice(n_tr, min(n_tr, 100000), replace=False)
    sub.sort()
    tls, tlb, _, _ = infer(Xtr[torch.from_numpy(sub).to(dev)])
    trs = {k: tr[k][sub] for k in ("steer", "off", "boost", "prev", "b_now")}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in actor.state_dict().items()}
    torch.save(sd, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)
    log(f"saved {args.out}")
    return dict(
        class_weights=dict(steer=ws_np, boost=wb_np, steer_weighted=bal_s, boost_weighted=bal_b,
                           steer_imbalance=ratio_s, boost_imbalance=ratio_b, calibrated=calibrate),
        training=dict(device=str(dev), epochs_run=len(hist), best_epoch=best[1], best_val_loss=best[0],
                      seconds=time.time() - t0, history=hist),
        val=dict(head="calibrated" if calibrate else "class-weighted",
                 steer=steer_metrics(ls, va["steer"], va["off"], prior_s, prev),
                 boost=boost_metrics(lb, va["boost"], prior_b, cur),
                 per_bin=bins, confusion=dict(order="rows = true bin, cols = predicted, ACT_OFFSETS index order",
                                              counts=conf),
                 by_size=by_size(ls, lb, va, int(prior_s.argmax())),
                 other_head=dict(head="class-weighted" if calibrate else "calibrated", **other)),
        train_subset=dict(steer=steer_metrics(tls, trs["steer"], trs["off"], prior_s,
                                              trs["prev"] if mode == "markov" else None),
                          boost=boost_metrics(tlb, trs["boost"], prior_b, trs["b_now"] if mode == "markov" else None)),
        checks=dict(masked_inputs_max_logit_change=inv),
    )


# ---------------------------------------------------------------- report

def deploy_notes(mode, calibrate):
    notes = ["Load: a = ppo_model.Actor(); a.load_state_dict(torch.load(out)); feed it raw sim/arena .obs() rows "
             "(ppo.py --n-humanlike does this).",
             "Logits are calibrated to the real players' action frequencies: sample them (ppo_model.dist / "
             "ppo.py Humanlike); argmax picks 'straight' far more often than players do." if calibrate else
             "Logits are class-weighted (--no-calibrate): rare turns and boosts are over-represented when sampled."]
    if mode == "memoryless":
        notes += ["Masked inputs have zero first-layer weights, so the model ignores them: ppo.py --humanlike-prev "
                  "makes no difference for this model.",
                  "Memoryless: it does not know its own last action. A fresh sample every 50 ms step can dither "
                  "between left and right and flicker boost on and off, and every boost onset costs a pellet in the "
                  "sim. Holding each sample for 2 steps (the 100 ms recording cadence) is closer to the data."]
    else:
        notes += ["Uses obs SC+4 (last boost command) and SC+8/9 (last chosen offset) as its previous action, exactly "
                  "as the sim provides them: run ppo.py with --humanlike-prev action (the default), not heading.",
                  "Steering was learned 50 ms (one sim step) apart. Boost transitions were learned 100 ms apart (the "
                  "recording cadence), so re-deciding boost every step makes bursts about half as long as the "
                  "players'; deciding boost every 2nd step and holding it in between matches the data."]
    return notes


def summary(rep):
    d, s = rep["data"], rep["split"]
    log(f"\nmode {rep['mode']} | files: {d['files_found']} found, {d['files_loaded']} usable "
        f"({dict(d['formats'])}), {d['files_used']} used, skipped {d['skipped'] or 'none'}")
    log(f"rows: {d['rows_in_files']} recorded, {d['rows_usable']} usable, dropped {d['dropped'] or 'none'}")
    log(f"split by {s['by']}: train {s['train_rows']} rows / {s['train_files']} files / {s['train_groups']} groups, "
        f"val {s['val_rows']} rows / {s['val_files']} files / {s['val_groups']} groups")
    lab = rep["labels"]
    log(f"steer bins (train freq): " + "  ".join(f"{o:+.2f}:{f:.3f}" for o, f in
                                                 sorted(zip(ACT_OFFSETS, lab["steer_train_freq"]))))
    log(f"boost rate train {lab['boost_train_rate']:.3f} val {lab['boost_val_rate']:.3f}  ({lab['boost_rule']})")
    if "val" not in rep:
        return
    v = rep["val"]
    st, bo = v["steer"], v["boost"]
    log(f"\nVAL ({v['head']} head)")
    log(f"steer: acc {st['acc']:.3f} vs majority {st['majority_acc']:.3f} (always {st['majority_offset']:+.2f}) | "
        f"balanced acc {st['balanced_acc']:.3f} vs chance {st['chance_balanced_acc']:.3f} | top-3 {st['top3_acc']:.3f}")
    log(f"       angle error {st['angle_err']:.3f} rad vs majority {st['angle_err_majority']:.3f} | turn side acc "
        f"{st['turn_dir_acc'] if st['turn_dir_acc'] is None else round(st['turn_dir_acc'], 3)} on {st['turn_rows']} rows | "
        f"NLL {st['nll']:.3f} vs prior {st['prior_nll']:.3f} ({st['bits_gained_per_row']:+.3f} bits/row)")
    if "copy_prev_acc" in st:
        log(f"       copy-last-action baseline {st['copy_prev_acc']:.3f} | switch rows {st['switch_frac']:.3f}: acc "
            f"{st['acc_on_switch']} | predicted switch rate {st['pred_switch_frac']:.3f}")
    log("  per bin (true -> recall, most common prediction):")
    for r in v["per_bin"]:
        if r["n"]:
            log(f"    {r['offset']:+.2f}  n {r['n']:7d} ({r['true_frac'] * 100:5.1f}%)  recall {r['recall']:.3f}  "
                f"-> {r['top_pred_offset']:+.2f} ({r['top_pred_frac'] * 100:4.1f}%)  predicted {r['pred_frac'] * 100:5.1f}%  "
                f"mean p {r['mean_prob']:.3f}")
    if bo.get("n"):
        log(f"boost: acc {bo['acc']:.3f} vs majority {bo['majority_acc']:.3f} | balanced acc {bo['balanced_acc']} | "
            f"P {bo['precision']} R {bo['recall']} F1 {bo['f1']:.3f} AUC {bo['auc']} | rate {bo['true_rate']:.3f}, "
            f"mean p {bo['mean_p']:.3f} | NLL {bo['nll']:.3f} vs prior {bo['prior_nll']:.3f}")
        if "copy_current_acc" in bo:
            log(f"       copy-current baseline {bo['copy_current_acc']:.3f} | off->on {bo.get('when_off')} | "
                f"on->on {bo.get('when_on')}")
    o = v["other_head"]
    log(f"{o['head']} head: steer acc {o['steer']['acc']:.3f}, balanced {o['steer']['balanced_acc']:.3f} | "
        f"boost acc {o['boost'].get('acc')}, balanced {o['boost'].get('balanced_acc')}")
    t = rep["train_subset"]["steer"]
    log(f"train subset: steer acc {t['acc']:.3f}, NLL {t['nll']:.3f} (val {st['nll']:.3f})")
    log(f"best epoch {rep['training']['best_epoch']}/{rep['training']['epochs_run']}, masked-input check "
        f"{rep['checks']['masked_inputs_max_logit_change']:.1e}")


def run(args, train=True):
    files, info = load_all(args)
    if not files:
        raise SystemExit(f"no usable recordings in {args.data} ({info})")
    mode, use, v2_rows = choose_mode(files, args)
    if sum(len(f["steer"]) for f in use) < 20:
        raise SystemExit("fewer than 20 usable rows")
    tr_parts, va_parts, how, (n_tr_g, n_va_g) = split(use, args)
    tr, va = assemble(tr_parts, mode), assemble(va_parts, mode)
    dropped = Counter()
    for f in files:
        dropped.update(f["drop"])
    v1 = [f for f in files if not f["v2"]]
    v2 = [f for f in files if f["v2"]]
    views = np.concatenate([f["view"] for f in v2 if f["view"] is not None] or [np.zeros(0)])
    rep = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"), mode=mode, data_dir=os.path.abspath(args.data),
        out=os.path.abspath(args.out), args=vars(args),
        data=dict(files_found=info["found"], files_loaded=len(files), files_used=len(use), skipped=info["skipped"],
                  skipped_examples=info["examples"], formats=Counter(f["fmt"] for f in files),
                  rows_in_files=sum(f["rows"] for f in files), rows_usable=sum(len(f["steer"]) for f in files),
                  rows_v2=v2_rows, rows_used=len(tr["steer"]) + len(va["steer"]), dropped=dict(dropped),
                  lives=sum(f["lives"] for f in files), id_reuse=sum(f["id_reuse"] for f in files),
                  diagnostics=dict(
                      v1_md_nonzero_frac=sum(f["md_nonzero"] for f in v1) / max(1, sum(len(f["steer"]) for f in v1)),
                      v2_speed_rule_vs_aux_boost_agree=(sum(f["rule_agree"] for f in v2) / v2_rows) if v2_rows else None,
                      v2_view_margin_px_pct=dict(zip(["p5", "p25", "p50", "p75", "p95"],
                                                     np.percentile(views, [5, 25, 50, 75, 95]))) if len(views) else None)),
        split=dict(by=how, train_groups=n_tr_g, val_groups=n_va_g, train_files=len(tr["files"]),
                   val_files=len(va["files"]), train_rows=len(tr["steer"]), val_rows=len(va["steer"]),
                   val_file_names=va["files"][:500]),
        labels=dict(
            act_offsets=ACT_OFFSETS, steer_rule="argmin_k |wrap(wang - ang - ACT_OFFSETS[k])|",
            boost_rule=("next record (same life, <= %g ms) of the recorder's aux boost" % args.next_ms if mode == "markov"
                        else "opp-v1: sp > 5.39 + 0.4*sc + %g; opp-v2: aux boost (same row)" % args.boost_margin),
            steer_train_freq=np.bincount(tr["steer"], minlength=N_STEER) / max(1, len(tr["steer"])),
            steer_val_freq=np.bincount(va["steer"], minlength=N_STEER) / max(1, len(va["steer"])),
            boost_train_rate=tr["boost"][tr["boost"] >= 0].mean() if (tr["boost"] >= 0).any() else 0.0,
            boost_val_rate=va["boost"][va["boost"] >= 0].mean() if (va["boost"] >= 0).any() else 0.0,
            boost_label_coverage=(tr["boost"] >= 0).mean()),
        inputs=dict(masked={str(i): FEAT_NAMES[i] for i in MASK[mode]},
                    how="zeroed in training and val; first-layer weight columns zeroed in the saved Actor"),
        deploy=deploy_notes(mode, not args.no_calibrate),
    )
    for f in files:  # free the per-file copies before training
        f.pop("obs", None)
    if train:
        rep.update(train_eval(tr, va, mode, args))
    rep = clean(rep)
    path = args.report or os.path.splitext(args.out)[0] + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(rep, f, indent=1)
    os.replace(path + ".tmp", path)
    summary(rep)
    log(f"report {path}")
    rep["_tr"], rep["_va"] = tr, va  # for the dry run's checks (not written)
    return rep


# ---------------------------------------------------------------- dry run

def make_synthetic(d, seed=0):
    """Small opp-v1 and opp-v2 recordings with learnable structure (steer: a near-food cue in the target sector;
    boost: a threat cue), plus the defects the loader has to survive."""
    rng = np.random.default_rng(seed)
    FN, THREAT = 5 * K, 3 * K
    sector = lambda a: int(np.floor(np.remainder(a + np.pi / K, 2 * np.pi) / (2 * np.pi / K))) % K
    choices = OFFS[1:]
    for fi in range(12):
        v2 = fi % 2 == 1
        pid, hh, mm = 4000 + fi // 4, 10 + fi // 6, (fi * 7) % 60
        name = f"rel_dry_1015_{hh:02d}{mm:02d}00_{pid}" + (f"_{fi}" if v2 else "")
        snakes = [dict(id=int(rng.integers(1, 65535)), uid=fi * 100 + j, sct=float(rng.integers(100, 420)),
                       ang=rng.uniform(0, 2 * np.pi), off=0.0, b=0, nb=0, cue=False) for j in range(5)]
        X, M, AX = [], [], []
        for tick in range(250):
            t = 5000.0 + 100.0 * tick
            for j, s in enumerate(snakes):
                if not v2 and fi == 0 and j == 0 and tick == 150:
                    s["sct"] = 3.0  # same id, new small life: opp-v1 respawn
                if rng.random() > 0.85:
                    continue
                prev = s["off"]
                if rng.random() < 0.3:
                    s["off"] = 0.0 if rng.random() < 0.55 else float(rng.choice(choices))
                off = s["off"]
                cue = s["cue"] = bool((s["cue"] and rng.random() < 0.8) or rng.random() < 0.05)  # a lasting situation
                if v2:
                    b = s["nb"]  # decided at the previous record
                    s["nb"] = int(cue or (b and rng.random() < 0.7))
                else:
                    b = int(cue or (s["b"] and rng.random() < 0.5))
                s["b"] = b
                sc = min(6.0, 1 + (s["sct"] - 2) / 106)
                fsp = 5.39 + 0.4 * sc
                sp = 14.0 if b else fsp + rng.uniform(-0.2, 0.2)
                x = rng.random(OBS_DIM).astype(np.float32) * 0.3
                x[FN + sector(off)] = 2.0
                if cue:
                    x[THREAT:THREAT + K] = 0.9
                x[I_SC], x[I_SCT], x[I_SP] = sc / 6, min(s["sct"], MSCPS) / MSCPS, sp / BOOST_SP
                x[I_MD] = b if v2 else 0
                pa = prev if v2 else rng.normal(0, 0.1)
                x[I_PREV_SIN], x[I_PREV_COS] = np.sin(pa), np.cos(pa)
                s["ang"] = float(np.remainder(s["ang"] + np.clip(off, -0.2, 0.2), 2 * np.pi))
                wang = float(np.remainder(s["ang"] + off + rng.normal(0, 0.003), 2 * np.pi))
                X.append(x)
                M.append([t + rng.uniform(0, 2), s["id"], s["ang"], wang, sp, s["sct"], rng.random()])
                AX.append([s["uid"], b, prev, prev, 50.0, rng.uniform(50, 700), sp, fsp, off, rng.uniform(1500, 2500)])
                s["sct"] += rng.random() < 0.05
        X, M = np.array(X), np.array(M)
        M[rng.random(len(M)) < 0.02, 3] = np.nan  # wang missing
        M[5, 4] += 3.0  # meta speed disagrees with obs: misaligned row
        X[7, 0] = np.inf  # non-finite observation
        extra = {}
        if v2:
            cols = ["uid", "boost", "prev_off_raw", "prev_off_bin", "prev_dt_ms", "dist", "sp_prev", "fsp", "off", "known_r"]
            extra = dict(aux=np.array(AX), aux_cols=np.array(cols), fmt=np.array("opp-v2"), session=np.int64(fi),
                         ver=np.array("dry"), dropped=np.int64(0))
        np.savez_compressed(os.path.join(d, name + ".npz"), obs=X.astype(np.float16), meta=M, **extra)
    with open(os.path.join(d, "rel_dry_1015_120000_4999.npz"), "wb") as f:
        f.write(rng.bytes(500))  # unreadable
    np.savez_compressed(os.path.join(d, "rel_dry_1015_120100_4999.npz"), obs=np.zeros((10, 100), np.float16),
                        meta=np.zeros((10, 7)))  # wrong observation size
    np.savez_compressed(os.path.join(d, "rel_dry_1015_120200_4999.npz"), obs=np.zeros((0, OBS_DIM), np.float16),
                        meta=np.zeros((0, 7)))  # empty


def dry_run(args):
    try:
        import torch  # noqa: F401
        have_torch = True
    except ImportError:
        have_torch = False
        log("torch is not installed: checking loading / labels / split only (no training)")
    tmp = tempfile.mkdtemp(prefix="bc_dry_")
    data = os.path.join(tmp, "opp_rec")
    os.makedirs(data)
    make_synthetic(data, args.seed)
    fails = []

    def check(ok, what):
        log(f"  [{'ok' if ok else 'FAIL'}] {what}")
        if not ok:
            fails.append(what)

    try:
        for mode in ("memoryless", "markov"):
            log(f"\n===== dry run: {mode} =====")
            a = copy.copy(args)
            a.data, a.mode, a.max_files, a.markov_min_rows = data, mode, 0, 0
            a.out, a.report = os.path.join(tmp, f"bc_{mode}.pt"), None
            a.epochs, a.batch, a.patience = min(args.epochs, 8), min(args.batch, 256), 100
            rep = run(a, train=have_torch)
            tr, va, d = rep["_tr"], rep["_va"], rep["data"]
            check(d["skipped"] == {"unreadable": 1, "obs shape": 1, "empty": 1}, f"broken files skipped: {d['skipped']}")
            dr = d["dropped"]
            check(dr.get("wang_missing", 0) > 0 and dr.get("obs_meta_mismatch", 0) >= 1 and dr.get("obs_nonfinite", 0) >= 1,
                  f"bad rows dropped: {dr}")
            check(dr.get("respawn", 0) >= 1, "opp-v1 id reuse detected as a respawn")
            check(not set(tr["files"]) & set(va["files"]) and len(va["files"]) > 0, "train / val share no file")
            check(rep["split"]["by"] == "group", f"split by tester/time group ({rep['split']})")
            check(tr["steer"].min() >= 0 and tr["steer"].max() < N_STEER, "steer labels in range")
            check(not tr["obs"][:, MASK[mode]].any() and not va["obs"][:, MASK[mode]].any(), "masked inputs zeroed")
            if mode == "markov":
                check(all(f.count("_") == 5 for f in tr["files"] + va["files"]) and (tr["boost"] == -1).any()
                      and (tr["boost"] >= 0).any(),
                      "markov: opp-v2 files only, boost label from the next record (-1 where there is none)")
                check(rep["split"]["train_rows"] + rep["split"]["val_rows"] == d["rows_v2"], "markov uses every opp-v2 row")
            else:
                check(set(rep["data"]["formats"]) == {"opp-v1", "opp-v2"} and (tr["boost"] >= 0).all(),
                      "memoryless: both formats, every row has a boost label")
            if not have_torch:
                continue
            import torch
            from ppo_model import Actor
            net = Actor()
            net.load_state_dict(torch.load(a.out, map_location="cpu"))
            check(not net.l1.weight[:, MASK[mode]].any().item(), "saved Actor: masked first-layer columns are zero")
            check(rep["checks"]["masked_inputs_max_logit_change"] < 1e-4, "saved Actor ignores the masked inputs")
            check(os.path.exists(os.path.splitext(a.out)[0] + ".json"), "JSON report written")
            st, bo = rep["val"]["steer"], rep["val"]["boost"]
            learned = st["acc"] > st["majority_acc"] + 0.05 and (bo.get("auc") or 0) > 0.6
            log(f"  [{'ok' if learned else 'warn'}] learns the synthetic cues: steer acc {st['acc']:.3f} vs majority "
                f"{st['majority_acc']:.3f}, boost AUC {bo.get('auc')}")
    finally:
        if args.keep_dry:
            log(f"\ndry-run files kept in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    log("\ndry run " + ("FAILED: " + "; ".join(fails) if fails else "ok" + ("" if have_torch else " (no torch: training not run)")))
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", nargs="?", default=os.path.join(RUNS, "opp_rec"), help="directory of opp_rec *.npz")
    p.add_argument("--out", default=os.path.join(RUNS, "bc_opponent.pt"), help="Actor state_dict")
    p.add_argument("--report", default=None, help="JSON report (default: --out with .json)")
    p.add_argument("--mode", default="auto", choices=["auto", "memoryless", "markov"])
    p.add_argument("--markov-min-rows", type=int, default=200000, help="auto: usable opp-v2 rows needed for markov")
    p.add_argument("--boost-margin", type=float, default=1.5, help="opp-v1 boost label: sp > normal speed + this")
    p.add_argument("--next-ms", type=float, default=180, help="markov: max gap to the next record of the same life")
    p.add_argument("--min-view", type=float, default=0, help="opp-v2: drop rows with known_r - dist below this (px)")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--group-min", type=int, default=10, help="split unit: files of one tester process per N minutes (0: by file)")
    p.add_argument("--balance", default="auto", choices=["auto", "on", "off"], help="class-weighted CE (auto: if skewed)")
    p.add_argument("--balance-power", type=float, default=0.5, help="weight = (n_c / mean n)^-power")
    p.add_argument("--skew", type=float, default=10, help="auto balance when max/min class count exceeds this")
    p.add_argument("--no-calibrate", action="store_true", help="keep the class-weighted logits")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--boost-coef", type=float, default=1.0)
    p.add_argument("--init", default="", help="start from an Actor checkpoint (e.g. a PPO latest.pt)")
    p.add_argument("--max-files", type=int, default=0, help="only the newest N files")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stats-only", action="store_true", help="labels, filters and split report only (no torch)")
    p.add_argument("--dry-run", action="store_true", help="synthetic recordings in a temp dir, both modes")
    p.add_argument("--keep-dry", action="store_true", help="keep the dry run's temp dir")
    args = p.parse_args()
    if args.dry_run:
        sys.exit(dry_run(args))
    if not args.stats_only:
        try:
            import torch  # noqa: F401
        except ImportError:
            sys.exit("training needs torch (use --stats-only or --dry-run without it)")
    run(args, train=not args.stats_only)


if __name__ == "__main__":
    main()
