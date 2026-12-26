"""Recorded real-game situations ("scenes") and the library that training draws its start states from.

real_eval.py writes one .json.gz file per scene: up to the last 20 s of a life, one frame every 500 ms. A frame lists every
snake near ours (head, heading, speed, score, body points), the food near our head, and the action our agent took:

  scene  {label, life_t0_ms, t_end_ms, grd, flux_grd, me_id, censored, frames: [frame, ...]}
  frame  {t, snakes: [{id, x, y, ang, wang, sp, sc, sct, S, boost, pts: [x0, y0, x1, y1, ...]}, ...],
          foods: [x, y, size, ...], act: {steer_off, boost}, lag (only while the game client was lagging)}

A scene ends either with our death or, if "censored", at a moment when we were still alive. The recorder writes null for
numbers the game client did not have. All positions are shifted here so that the arena centre is the origin, as in sim.py."""
import gzip, json, math, os, random, time, zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from sim import (BOOST_SP, DT, MSCPS, MSL, SPEED_MUL, START_S, VIS_SECTOR, VIS_SECTORS, SlitherSim, heuristic_action, score_tables,
                 steady_offsets)

STEP_MS = DT * 1000.0  # length of one simulator step
CENSORED_SHARE = 0.5  # share of draws from censored scenes; live play records many more of them than deaths
CENSORED_HISTORY_MS = 1000.0  # a censored scene may start at any frame with at least this much recording before it
WALL_MARGIN = 3 * BOOST_SP * SPEED_MUL * DT  # px; three steps at boost speed, the longest delay before an action takes effect
MAX_NATURAL_FOOD, MAX_ORBS = 2048, 2048  # food slots of one scene in the simulator; further items are dropped
ORB_SIZE = 10.0  # food at least this large was dropped by a dead snake (natural food and boost pellets are smaller)
FOOD_WINDOW = VIS_SECTORS - 1  # map sectors around our head in which food missing from a frame counts as eaten
STATE = ("x", "y", "ang", "wang", "sp", "S", "boost")  # columns of a snake's state vector
SCORE_AT_LENGTH = score_tables()[0].double()


class BadScene(ValueError):
    """The scene cannot be used; the message says why."""


# ---------------------------------------------------------------------------------------------------- reading one scene
def read_json(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def number(v, default=0.0):
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else default


@dataclass
class Snake:
    """One snake in one frame. ang is its heading, wang the heading it is turning towards; pts [n, 2] is its body, head end first."""
    x: float
    y: float
    ang: float
    wang: float
    sp: float
    sc: float
    S: float
    boost: bool
    pts: torch.Tensor

    @property
    def state(self):
        return [float(getattr(self, k)) for k in STATE]


def read_snake(s, grd):
    raw = [math.nan if v is None else v for v in s["pts"]]
    pts = torch.tensor(raw[: len(raw) // 2 * 2], dtype=torch.float64).view(-1, 2)
    missing = (~torch.isfinite(pts).all(1)).nonzero()
    if len(missing):
        pts = pts[: int(missing[0])]
    pts = pts - grd
    x, y = s["x"] - grd, s["y"] - grd
    ang = number(s["ang"], None)
    if ang is None:
        ang = math.atan2(y - float(pts[0, 1]), x - float(pts[0, 0])) % (2 * math.pi) if len(pts) else 0.0
    sc = number(s["sc"]) or min(6.0, 1 + (max(number(s["sct"]), 2) - 2) / 106)
    cruise = 5.39 + 0.4 * sc
    sp = number(s["sp"], cruise)
    boost = bool(s["boost"]) if s["boost"] is not None else sp > cruise + 1.5
    return Snake(x, y, ang, number(s["wang"], ang), sp, sc, max(number(s["S"], START_S), 10.0), boost, pts)


def body_trail(snake, P):
    """The snake's body for the simulator, [1..P, 2], head end first: its recorded points, or a straight body if none were
    recorded. The simulator repeats the last point for the rest of its P slots (see scene_sim.pad_trails)."""
    if len(snake.pts):
        return snake.pts[:P].float()
    behind = MSL / 2 + steady_offsets(P).double()
    return torch.stack([snake.x - math.cos(snake.ang) * behind, snake.y - math.sin(snake.ang) * behind], 1).float()


def read_frames(sc):
    """(grd, arena radius, usable frames). Snakes without a head position are left out, and so are frames recorded while the
    client lagged (their positions are stale), except the first and last of the scene."""
    grd = number(sc["grd"])
    R = number(sc["flux_grd"]) or grd * 0.98
    if not R > 0:
        raise BadScene("no arena radius")
    frames = [dict(f, snakes=[s for s in f["snakes"] if s["x"] is not None and s["y"] is not None]) for f in sc["frames"]]
    frames = [f for f in frames if f["snakes"]]
    frames = [f for q, f in enumerate(frames) if not f.get("lag") or q in (0, len(frames) - 1)]
    if len(frames) < 2:
        raise BadScene("fewer than 2 frames")
    return grd, R, frames


def frame_steps(times):
    """[(simulator step, frame index)] for frame times in ms, counted from the first; a frame on a taken step is skipped."""
    out = [(0, 0)]
    for q, t in enumerate(times[1:], 1):
        step = int(round((t - times[0]) / STEP_MS))
        if step > out[-1][0]:
            out.append((step, q))
    return out


# ---------------------------------------------------------------------------------------------------- start states
@dataclass(eq=False)
class StartFrame:
    """A frame an episode can start from. Row 0 is our snake; ids, states [n, 7] (STATE columns) and trails are per snake."""
    frame: int
    ids: list
    states: torch.Tensor
    trails: list
    act_off: float
    act_boost: bool


@dataclass(eq=False)
class Scene:
    path: str
    died: bool  # ends with our death (else censored)
    R: float  # arena radius
    times: list  # ms, per frame
    starts: list
    n_rejected: int  # frames that could not be start frames, see start_slack
    our_heads: dict  # frame -> our (x, y, size factor)
    food: torch.Tensor  # [n, 3] distinct food items: x, y, size
    food_seen: list  # per frame, the indices of the food items in it


def start_slack(states, trails, R, P):
    """How far (px) our snake is from the wall and from the nearest body, using the simulator's own hit distances. A real
    snake can be recorded slightly past either limit; the simulator would kill it at once, whatever the agent does."""
    length = (torch.searchsorted(SCORE_AT_LENGTH, states[:, STATE.index("S")].contiguous(), right=True) - 1).clamp(1, MSCPS)
    sc = torch.clamp(1 + (length.double() - 2) / 106, max=6.0)
    x, y = float(states[0, 0]), float(states[0, 1])
    body = math.inf
    for j in range(1, len(states)):
        p = trails[j][: min(int(length[j]), P)].double()
        d = min(math.hypot(float(states[j, 0]) - x, float(states[j, 1]) - y),
                float(torch.hypot(p[:, 0] - x, p[:, 1] - y).min()))
        body = min(body, d - (14.5 * float(sc[j]) + 8 * float(sc[0])))
    return R - math.hypot(x, y), body


def nearest_snakes(snakes, n_max):
    """Our snake (first) and the n_max - 1 others whose bodies are closest to our head, in their original order."""
    me = snakes[0][1]

    def gap(s):
        xy = torch.cat([torch.tensor([[s.x, s.y]], dtype=torch.float64), s.pts])
        return float(torch.hypot(xy[:, 0] - me.x, xy[:, 1] - me.y).min()) - 14.5 * s.sc

    order = sorted((gap(s), q) for q, (_, s) in enumerate(snakes[1:], 1))
    keep = {0} | {q for _, q in order[: n_max - 1]}
    return [row for q, row in enumerate(snakes) if q in keep]


def read_start(f, index, me_id, grd, R, P, n_max):
    """StartFrame of frame f, or None if the simulator would kill us immediately."""
    rows = sorted(f["snakes"], key=lambda s: s["id"] != me_id)
    snakes = [(s["id"], read_snake(s, grd)) for s in rows]
    if len(snakes) > n_max:
        snakes = nearest_snakes(snakes, n_max)
    states = torch.tensor([s.state for _, s in snakes], dtype=torch.float64)
    trails = [body_trail(s, P) for _, s in snakes]
    wall, body = start_slack(states, trails, R, P)
    if wall < WALL_MARGIN or body < 0:
        return None
    return StartFrame(index, [sid for sid, _ in snakes], states, trails,
                      math.remainder(number(f["act"]["steer_off"]), 2 * math.pi), bool(f["act"]["boost"]))


def read_scene(sc, path, P, n_max, death_lead):
    """Scene from its JSON contents. Death scenes start death_lead = (lo, hi) seconds before the death. P: body points per
    snake in the simulator; n_max: snakes per scene."""
    grd, R, frames = read_frames(sc)
    times = [float(f["t"]) for f in frames]
    died, me_id = not sc["censored"], sc["me_id"]
    starts, n_rejected, our_heads = [], 0, {}
    for q, f in enumerate(frames):
        me = next((s for s in f["snakes"] if s["id"] == me_id), None)
        if me is None:
            continue
        me = read_snake(me, grd)
        our_heads[q] = (me.x, me.y, me.sc)
        if died:
            usable = death_lead[0] <= (sc["t_end_ms"] - times[q]) / 1000.0 <= death_lead[1]
        else:
            usable = times[q] - times[0] >= CENSORED_HISTORY_MS
        if usable:
            start = read_start(f, q, me_id, grd, R, P, n_max)
            if start is None:
                n_rejected += 1
            else:
                starts.append(start)
    if not starts:
        raise BadScene(f"no start frame ({n_rejected} rejected: wall / body overlap)")
    food, food_seen = read_food(frames, grd)
    return Scene(path, died, R, times, starts, n_rejected, our_heads, food, food_seen)


# ---------------------------------------------------------------------------------------------------- food
def read_food(frames, grd):
    """(distinct items [n, 3], per frame the sorted indices of the items in it). Food does not move, so position and size
    identify an item across frames."""
    index, items, seen = {}, [], []
    for f in frames:
        flat, here = f["foods"], set()
        for x, y, size in zip(flat[::3], flat[1::3], flat[2::3]):
            if x is None or y is None or not size:
                continue
            key = (round(x * 10), round(y * 10), round(size * 100))
            if key not in index:
                index[key] = len(items)
                items.append((x - grd, y - grd, size))
            here.add(index[key])
        seen.append(torch.tensor(sorted(here), dtype=torch.int32))
    return torch.tensor(items, dtype=torch.float64).view(-1, 3), seen


def food_events(scene, first, T):
    """[(step, item, appears)] for an episode of T steps from frame `first`. An item appears when it is first recorded. It
    disappears when a later frame no longer has it although it is close enough for the client to know about it. If our own
    recorded head passed by it, the item stays: we may have eaten it, and in the simulator that is for the agent to do."""
    items = scene.food.tolist()
    kept = [(step, first + q) for step, q in frame_steps(scene.times[first:]) if step < T]
    present, left_to_us, events = set(), set(), []
    before = None  # our head in the previous frame
    for q, (step, g) in enumerate(kept):
        seen = set(scene.food_seen[g].tolist())
        for item in sorted(seen - present):
            events.append((step, item, True))
        present |= seen
        me = scene.our_heads.get(g)
        if q and me is not None:
            for item in sorted(present - seen - left_to_us):
                x, y, _ = items[item]
                if passed_by(before or me, me, x, y):
                    left_to_us.add(item)
                elif all(abs(math.floor(a / VIS_SECTOR) - math.floor(b / VIS_SECTOR)) <= FOOD_WINDOW
                         for a, b in ((x, me[0]), (y, me[1]))):
                    events.append((step, item, False))
                    present.discard(item)
        before = me
    return events


def passed_by(a, b, x, y):
    """Whether our head, moving straight from a to b (x, y, size factor), came within about eating distance of (x, y)."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    vv = vx * vx + vy * vy
    u = 0.0 if vv < 1e-9 else max(0.0, min(1.0, ((x - a[0]) * vx + (y - a[1]) * vy) / vv))
    return math.hypot(x - a[0] - u * vx, y - a[1] - u * vy) < 14.5 * b[2] + 25 + 60


@lru_cache(maxsize=20000)
def food_schedule(scene, first, T):
    """The food_events as int32 tensors (step, simulator food slot, item, appears), and the number of items without a slot.
    Natural food gets slots from 0, orbs from MAX_NATURAL_FOOD."""
    events = food_events(scene, first, T)
    step, item, appears = torch.tensor(events, dtype=torch.long).view(-1, 3).unbind(1)
    used = torch.unique(item)
    orb = scene.food[used, 2] >= ORB_SIZE
    rank = torch.where(orb, orb.cumsum(0), (~orb).cumsum(0)) - 1
    fits = rank < torch.where(orb, MAX_ORBS, MAX_NATURAL_FOOD)
    slot_of = torch.full((len(scene.food),), -1)
    slot_of[used[fits]] = (rank + orb * MAX_NATURAL_FOOD)[fits]
    slot = slot_of[item]
    ok = slot >= 0
    return *(v[ok].int() for v in (step, slot, item, appears)), int((~fits).sum())


# ---------------------------------------------------------------------------------------------------- library
def split_dirs(specs):
    """--scene-dir values (repeatable, each a comma list) -> list of paths."""
    return [d.strip() for s in specs for d in s.split(",") if d.strip()]


def is_holdout(sc, k):
    """One life in k is held out from training. The split is by life because one life can give several scenes."""
    return k > 0 and zlib.crc32(f"{sc['label']}|{int(round(sc['life_t0_ms']))}".encode()) % k == 0


class SceneLibrary:
    """The training scenes in some directories. scan() picks up new files, so live games can add scenes during training."""

    def __init__(self, dirs, holdout_k, P, n_max, death_lead):
        self.dirs, self.holdout_k = dirs, holdout_k
        self.read_args = (P, n_max, tuple(death_lead))
        self.scenes, self.holdout, self.bad = {}, set(), {}  # path -> Scene, paths, path -> why it is unusable

    def scan(self):
        t0, n_before = time.time(), len(self.scenes)
        self.bad = {p: why for p, why in self.bad.items() if why != "unreadable"}  # may have been half written: try again
        for d in self.dirs:
            for path in sorted(str(p) for p in Path(d).glob("*.json.gz")):
                if path not in self.scenes and path not in self.holdout and path not in self.bad:
                    self._add(path)
        if len(self.scenes) > n_before:
            print(f"scenes: +{len(self.scenes) - n_before} training scenes in {time.time() - t0:.1f} s -> {self.summary()}")

    def _add(self, path):
        try:
            sc = read_json(path)
        except (OSError, EOFError, ValueError, zlib.error):
            self.bad[path] = "unreadable"
            return
        try:
            if is_holdout(sc, self.holdout_k):
                self.holdout.add(path)
            else:
                self.scenes[path] = read_scene(sc, path, *self.read_args)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as ex:  # one bad file must not end a run
            self.bad[path] = f"{type(ex).__name__}: {ex}"

    def summary(self):
        scenes = self.scenes.values()
        n_died = sum(s.died for s in scenes)
        return (f"{len(scenes)} training ({n_died} death, {len(scenes) - n_died} censored/mid; "
                f"{sum(len(s.starts) for s in scenes)} start frames, {sum(s.n_rejected for s in scenes)} rejected: "
                f"wall / body overlap), {len(self.holdout)} held out, {len(self.bad)} unusable")

    def write_holdout(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "scene_holdout.txt"), "w") as f:
            f.writelines(os.path.basename(p) + "\n" for p in sorted(self.holdout))

    def draw(self, n, rng: random.Random):
        """n random (Scene, StartFrame) pairs; [] while there are no scenes."""
        scenes = list(self.scenes.values())
        deaths, censored = [s for s in scenes if s.died], [s for s in scenes if not s.died]
        out = []
        for _ in range(n if scenes else 0):
            pool = scenes
            if deaths and censored:
                pool = censored if rng.random() < CENSORED_SHARE else deaths
            scene = rng.choice(pool)
            out.append((scene, rng.choices(scene.starts)[0]))
        return out


# ---------------------------------------------------------------------------------------------------- made-up scenes
@torch.no_grad()
def make_synthetic(seed=0, grd=21600.0, radius=1500.0, n_snakes=16, min_s=8.0, censor_s=12.0):
    """Yields scenes in the recorded format, without end, from a small arena of scripted snakes: one for each death after at
    least min_s seconds of life, and a censored one of each snake that is alive after censor_s seconds. For tests, which
    cannot use recordings of real games."""
    sim = SlitherSim(1, n_snakes, P=128, F_nat=300, F_dead=512, F_boost=512, R=radius, device="cpu", seed=seed)
    gen = torch.Generator().manual_seed(seed + 1)
    ids, next_id, recordings = list(range(n_snakes)), n_snakes, [[] for _ in range(n_snakes)]

    def scene(n, t_ms, censored):
        return {"label": "synthetic", "life_t0_ms": recordings[n][0]["t"] + ids[n], "t_end_ms": t_ms, "grd": grd, "flux_grd": radius,
                "me_id": ids[n], "censored": censored, "frames": list(recordings[n])}

    t = 0
    while True:
        steer, boost = heuristic_action(sim.obs(), gen)
        if t % 10 == 0:  # every 500 ms
            snakes, foods = synthetic_world(sim, ids, grd)
            for n in range(n_snakes):
                act = {"steer_off": float(sim.act_off[steer[0, n]]), "boost": int(boost[0, n])}
                recordings[n].append({"t": t * STEP_MS, "snakes": [snakes[n]] + snakes[:n] + snakes[n + 1:], "foods": foods, "act": act})
        dead = sim.step(steer, boost)[1][0].tolist()
        t += 1
        for n in range(n_snakes):
            life_s = (t * STEP_MS - recordings[n][0]["t"]) / 1000.0 if recordings[n] else 0.0
            if dead[n]:
                if life_s >= min_s:
                    yield scene(n, t * STEP_MS, False)
                ids[n], next_id, recordings[n] = next_id, next_id + 1, []
            elif life_s == censor_s:
                yield scene(n, t * STEP_MS, True)


def synthetic_world(sim, ids, grd):
    """(snake records, flat food list) of env 0 as the recorder would write them."""
    (pts, valid), length = sim.points(), sim.sct()
    snakes = []
    for n, sid in enumerate(ids):
        x, y = (sim.head[0, n] + grd).tolist()
        ang, S = float(sim.ang[0, n]), float(sim.S[0, n])
        snakes.append({"id": sid, "x": x, "y": y, "ang": ang, "wang": ang + float(sim.prev_off[0, n]), "sp": float(sim.sp[0, n]),
                       "sc": float(sim.sc_of(length)[0, n]), "sct": int(length[0, n]), "S": S, "boost": int(sim.boosting[0, n]),
                       "pts": (pts[0, n][valid[0, n]][1:] + grd).flatten().tolist()})
    live = sim.food_val[0] > 0
    size = torch.sqrt(sim.food_val[0, live] * 10)
    return snakes, torch.cat([sim.food_pos[0, live] + grd, size[:, None]], 1).flatten().tolist()


def write_synthetic_scenes(out_dir, n, seed=0):
    """Write n >= 2 usable training scenes, half of them (rounded up) ending in a death and the rest censored."""
    assert n >= 2
    os.makedirs(out_dir, exist_ok=True)
    missing = {False: (n + 1) // 2, True: n // 2}  # by "censored"
    for sc in make_synthetic(seed):
        if not missing[sc["censored"]]:
            continue
        try:
            read_scene(sc, "", 128, 24, (2.0, 6.0))
        except BadScene:
            continue
        while is_holdout(sc, 5):  # with so few scenes, holding some out could leave no deaths to train on
            sc["life_t0_ms"] += 1
        missing[sc["censored"]] -= 1
        kind = "censored" if sc["censored"] else "death"
        with gzip.open(os.path.join(out_dir, f"synthetic_{kind}_{missing[sc['censored']]}.json.gz"), "wt", compresslevel=1) as f:
            json.dump(sc, f)
        if not any(missing.values()):
            return
