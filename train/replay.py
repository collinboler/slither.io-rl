"""Replays the other snakes of a recorded scene: turns their records, one every 500 ms, into a path for every simulator step.

The result for one episode is a "plan", a dict of CPU tensors. Its r rows are snakes, W is the number of steps:
  slot [r]                                simulator slot of each snake
  mode, ang, sp, S [r, W], pos [r, W, 2]  what the snake does and where it is (modes: scene_sim)
  hold_ang, hold_boost [r]                heading and boost once its recording has ended
  rec_*                                   the records themselves: step, row, whether the snake (re-)appears with it, state,
                                          and body points (rec_count[k] rows of rec_points)
scene_replay.py applies plans to the simulator. ReplayPlanner builds them in worker processes."""
import concurrent.futures as cf
import ctypes, gc, math, multiprocessing, os, pickle, signal, sys
from dataclasses import dataclass

import torch

from scene_sim import HOLD, OFF, PATH
from scenes import STEP_MS, BadScene, Snake, body_trail, frame_steps, read_frames, read_json, read_snake
from sim import BOOST_SP, DT, SPEED_MUL

MAX_GAP = 32  # steps (1.6 s); a snake missing for longer is treated as gone and, if it comes back, as new
COAST = 5  # steps a snake that disappears keeps going straight before it is removed


# ---------------------------------------------------------------------------------------------------- paths
def path_fractions(n, va, vb):
    """Share of the distance covered after 0..n steps when the speed changes evenly from va to vb."""
    va, vb = max(va, 0.1), max(vb, 0.1)
    u = torch.arange(n + 1, dtype=torch.float64) / n
    return (va * u + (vb - va) * u * u / 2) / ((va + vb) / 2)


def path_along_body(a, b, n):
    """Head path from record a to record b along b's body, since a snake's body lies where its head has been. None if the
    body does not lead back to a."""
    chord = math.hypot(b.x - a.x, b.y - a.y)
    body = b.pts[:40]
    if not len(body) or chord <= 1e-3:
        return None
    d2 = (body[:, 0] - a.x) ** 2 + (body[:, 1] - a.y) ** 2
    k = int(d2.argmin())
    if float(d2[k]) > 70.0 ** 2:
        return None
    ahead = (float(body[k, 0]) - a.x) * math.cos(a.ang) + (float(body[k, 1]) - a.y) * math.sin(a.ang) > 0
    ends = torch.tensor([[a.x, a.y], [b.x, b.y]], dtype=torch.float64)
    line = torch.cat([ends[:1], body[: k + 1 if ahead else k].flip(0), ends[1:]])
    keep = torch.ones(len(line), dtype=torch.bool)
    keep[1:] = (line[1:] - line[:-1]).norm(dim=-1) > 1e-6
    line = line[keep]
    seg = line[1:] - line[:-1]
    length = seg.norm(dim=-1)
    expected = 0.5 * (a.sp + b.sp) * SPEED_MUL * n * DT
    if float(length.sum()) > max(1.6 * expected, chord * 1.05) + 60.0:
        return None
    start = torch.cat([torch.zeros(1, dtype=torch.float64), length.cumsum(0)])
    s = (path_fractions(n, a.sp, b.sp) * float(start[-1])).clamp(0, float(start[-1]))
    j = (torch.searchsorted(start, s, right=True) - 1).clamp(0, len(length) - 1)
    t = ((s - start[j]) / length[j].clamp(min=1e-9)).clamp(0, 1)[:, None]
    return line[j] + t * seg[j], torch.atan2(seg[j, 1], seg[j, 0])


def path_curve(a, b, n):
    """Smooth head path (cubic Hermite curve) from record a to record b that matches both headings."""
    chord = math.hypot(b.x - a.x, b.y - a.y)
    expected = 0.5 * (a.sp + b.sp) * SPEED_MUL * n * DT
    L = min(max(expected, chord), 1.6 * chord) if chord > 1e-6 else 0.0
    s = torch.arange(n + 1, dtype=torch.float64) / n
    pos_w = (2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2)
    vel_w = (6 * s ** 2 - 6 * s, 3 * s ** 2 - 4 * s + 1, -6 * s ** 2 + 6 * s, 3 * s ** 2 - 2 * s)
    cx = (a.x, L * math.cos(a.ang), b.x, L * math.cos(b.ang))
    cy = (a.y, L * math.sin(a.ang), b.y, L * math.sin(b.ang))
    px, py, dx, dy = (w[0] * c[0] + w[1] * c[1] + w[2] * c[2] + w[3] * c[3]
                      for w, c in ((pos_w, cx), (pos_w, cy), (vel_w, cx), (vel_w, cy)))
    turn = a.ang + s * math.remainder(b.ang - a.ang, 2 * math.pi)
    return torch.stack([px, py], -1), torch.where(dx * dx + dy * dy < 1e-12, turn, torch.atan2(dy, dx))


# ---------------------------------------------------------------------------------------------------- one snake
@dataclass
class Record:
    step: int
    snake: Snake
    in_last_frame: bool
    appears: bool = True  # not a continuation of the previous record


class Track:
    """The path of one snake for steps 0..L-1."""

    def __init__(self, records, L, is_ours):
        self.records = records
        self.pos = torch.zeros(L, 2, dtype=torch.float64)
        self.ang = torch.zeros(L, dtype=torch.float64)
        self.sp, self.S = torch.zeros(L), torch.zeros(L)
        self.mode = torch.zeros(L, dtype=torch.int8)
        self.hold_ang, self.hold_boost = 0.0, False
        for rec, nxt in zip(records, records[1:] + [None]):
            i, a = rec.step, rec.snake
            self.pos[i] = torch.tensor([a.x, a.y], dtype=torch.float64)
            self.ang[i], self.sp[i], self.S[i] = a.ang, a.sp, a.S
            if nxt is not None and continues(rec, nxt):
                nxt.appears = False
                self.follow(rec, nxt)
            elif rec.in_last_frame or (is_ours and nxt is None):
                self.mode[i:] = HOLD
                self.hold_ang, self.hold_boost = a.wang, a.boost
            else:
                self.coast(rec, min(COAST, nxt.step - i - 1 if nxt is not None else COAST))

    def follow(self, rec, nxt):
        a, b, i = rec.snake, nxt.snake, rec.step
        n = nxt.step - i
        span = slice(i, nxt.step + 1)
        pos, ang = path_along_body(a, b, n) or path_curve(a, b, n)
        ang[0], ang[-1] = a.ang, b.ang
        u = torch.arange(n + 1, dtype=torch.float32) / n
        self.pos[span], self.ang[span] = pos, ang
        self.sp[span], self.S[span] = a.sp + (b.sp - a.sp) * u, a.S + (b.S - a.S) * u
        self.mode[i:nxt.step] = PATH

    def coast(self, rec, n):
        a, span = rec.snake, slice(rec.step, rec.step + n + 1)
        ahead = a.sp * SPEED_MUL * DT * torch.arange(n + 1, dtype=torch.float64)
        self.pos[span] = torch.stack([a.x + math.cos(a.ang) * ahead, a.y + math.sin(a.ang) * ahead], 1)
        self.ang[span], self.sp[span], self.S[span] = a.ang, a.sp, a.S
        self.mode[rec.step:rec.step + n] = PATH


def continues(rec, nxt):
    """Whether two records can be the same snake; the game reuses ids, so the distance must be one it can have covered."""
    n = nxt.step - rec.step
    reach = BOOST_SP * SPEED_MUL * n * DT * 1.3 + 100.0
    return n <= MAX_GAP and math.hypot(nxt.snake.x - rec.snake.x, nxt.snake.y - rec.snake.y) <= reach


# ---------------------------------------------------------------------------------------------------- one episode
def replay_plan(sc, first, ids, N, W, P):
    """(plan, number of snakes left out) for an episode of W steps starting at usable frame `first`. ids: the snakes in the
    start state, in slot order (ours first); later arrivals get the free slots up to N."""
    grd, _, frames = read_frames(sc)
    frames = frames[first:]
    end = frames[0]["t"] + (W + MAX_GAP + 1) * STEP_MS  # later frames cannot influence steps < W
    frames = frames[: 1 + next((q for q, f in enumerate(frames) if f["t"] > end), len(frames))]
    steps = frame_steps([f["t"] for f in frames])
    if len(steps) < 2:
        raise BadScene("no frame after the start frame")
    records = {ids[0]: []}
    for step, q in steps:
        for s in frames[q]["snakes"]:
            records.setdefault(s["id"], []).append(Record(step, read_snake(s, grd), q == steps[-1][1]))
    L = max(W, steps[-1][0] + COAST + 2)
    tracks = {sid: Track(recs, L, sid == ids[0]) for sid, recs in records.items()}
    slots, n_left_out = assign_slots(tracks, ids, N, W)
    return pack_plan([(tracks[sid], slot) for sid, slot in slots.items()], W, P), n_left_out


def assign_slots(tracks, ids, N, W):
    """({id: slot}, number of snakes left out). If too many snakes arrive later, those coming closest to us are kept."""
    slots = {sid: q for q, sid in enumerate(ids)}
    start = {sid: t.records[0].step for sid, t in tracks.items()}
    late = [sid for sid in tracks if 0 < start[sid] < W - 1]
    n_free = N - len(ids)
    keep = set(late)
    if len(late) > n_free:
        ours = tracks[ids[0]]

        def closest(sid):
            t = tracks[sid]
            d = (t.pos[:W] - ours.pos[:W]).norm(dim=-1)
            both = (t.mode[:W] != OFF) & (ours.mode[:W] != OFF)
            return float(torch.where(both, d, torch.full_like(d, math.inf)).amin())

        keep = set(sorted(late, key=closest)[:n_free])
    for sid in late:
        if sid in keep:
            slots[sid] = len(slots)
    return {sid: slots[sid] for sid in tracks if sid in slots and (start[sid] == 0 or sid in keep)}, len(late) - len(keep)


def pack_plan(rows, W, P):
    tracks = [t for t, _ in rows]
    records = [(k, r) for k, t in enumerate(tracks) for r in t.records if r.step < W]
    trails = [body_trail(r.snake, P) for _, r in records]
    return {"slot": torch.tensor([slot for _, slot in rows]),
            "pos": torch.stack([t.pos[:W] for t in tracks]).float(), "ang": torch.stack([t.ang[:W] for t in tracks]).float(),
            "sp": torch.stack([t.sp[:W] for t in tracks]), "S": torch.stack([t.S[:W] for t in tracks]),
            "mode": torch.stack([t.mode[:W] for t in tracks]),
            "hold_ang": torch.tensor([t.hold_ang for t in tracks], dtype=torch.float32),
            "hold_boost": torch.tensor([t.hold_boost for t in tracks]),
            "rec_step": torch.tensor([r.step for _, r in records]), "rec_row": torch.tensor([k for k, _ in records]),
            "rec_appears": torch.tensor([r.appears for _, r in records]),
            "rec_state": torch.tensor([r.snake.state for _, r in records], dtype=torch.float32),
            "rec_count": torch.tensor([len(t) for t in trails]), "rec_points": torch.cat(trails)}


# ---------------------------------------------------------------------------------------------------- worker processes
def plan_jobs(jobs):
    """[(path, arguments of replay_plan after sc)] -> pickled [((plan, number left out), None) or (None, error)]. Pickled here
    because multiprocessing would send every tensor through a shared memory file, and run out of file handles."""
    out, scenes = [], {}
    for path, *plan_args in jobs:
        try:
            if path not in scenes:
                scenes = {path: read_json(path)}  # jobs are sorted by path, so one scene in memory is enough
            out.append((replay_plan(scenes[path], *plan_args), None))
        except Exception as ex:  # a bad file must not end a training run
            out.append((None, f"{type(ex).__name__}: {ex}"))
    return pickle.dumps(out)


def start_worker():
    torch.set_num_threads(1)
    os.setpriority(os.PRIO_PROCESS, 0, 19)  # never slow down the training process
    if sys.platform.startswith("linux"):  # end with the training process, even if that is killed
        PR_SET_PDEATHSIG = 1
        ctypes.CDLL("libc.so.6").prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)


class ReplayPlanner:
    """submit(jobs) starts building plans and collect() returns them in order, so that the CPU can prepare the next update while
    the GPU works on this one. workers = 0 builds them in this process.

    Create it with start=True before anything uses CUDA: workers are forked, and a fork of the small early process needs little
    memory. If a worker dies, the plans it was building fail and the workers are restarted."""

    CHUNK = 8  # jobs per task

    def __init__(self, workers, start=False):
        self.workers, self.pool = workers, None
        if workers:
            if start:
                gc.collect()
                gc.freeze()  # keeps the garbage collector from touching, and so copying, memory shared with the workers
            self.start_pool()
            if start:
                list(self.pool.map(abs, range(workers)))  # the first tasks fork the workers

    def start_pool(self):
        self.pool = cf.ProcessPoolExecutor(self.workers, multiprocessing.get_context("fork"), start_worker)

    def restart_pool(self):
        print("scenes: replay workers died and are restarted")
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.start_pool()

    def submit(self, jobs):
        order = sorted(range(len(jobs)), key=lambda q: (jobs[q][0], q))
        parts = [order[q:q + self.CHUNK] for q in range(0, len(order), self.CHUNK)]
        run = self.pool.submit if self.pool else lambda f, x: f(x)
        try:
            return [(part, run(plan_jobs, [jobs[q] for q in part])) for part in parts]
        except cf.BrokenExecutor:  # the workers died while idle
            self.restart_pool()
            return [(part, self.pool.submit(plan_jobs, [jobs[q] for q in part])) for part in parts]

    def collect(self, submitted):
        out, broken = {}, False
        for part, result in submitted:
            try:
                plans = pickle.loads(result.result() if self.pool else result)
            except (cf.BrokenExecutor, cf.CancelledError) as ex:
                plans, broken = [(None, type(ex).__name__)] * len(part), True
            out.update(zip(part, plans))
        if broken:
            self.restart_pool()
        return [out[q] for q in range(len(out))]
