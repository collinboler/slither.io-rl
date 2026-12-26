// Recordings for research. They stay in this page's memory; train/real_eval.py reads them from its own test browser.
//   history()    our own last 15 s: observations and actions. Always on, because it is cheap.
//   takeOpp()    what nearby players saw and did, used to train human-like opponents for the simulator
//   takeScene()  the last 20 s of the world around us, so the simulator can replay the moments before a death
// The last two only record when the page has window.__slitherRL_rec set, which real_eval.py does.
(() => {
  const bot = window.__slitherRL;
  const { TICK_MS, BOOST_SPEED, OBS_DIM, BOOST_INPUT, EXT_VERSION } = bot;
  const { wrapAngle, lengthOf, cruiseSpeed, packRows, mapCell } = bot;

  // ---------- one life: timing and rule statistics ----------
  const DT_BINS = 1000; // 1 ms each: time between decisions
  const COST_BINS = 1000; // 0.1 ms each: time spent on a decision

  // decode: settings of the DECODE rule in this life, or null; tickMs: time between decisions (see bot.js)
  function newLife(now, decode, fast) {
    return {
      start: now, end: null, decode, fast: !!fast, tickMs: fast ? fast.tick_ms : TICK_MS,
      steer: -1, boostOn: false, boostSince: 0, // state of the DECODE rule
      decisions: 0, decodeChanges: 0, lastDecision: 0, lastRow: -Infinity,
      rows: [], dtHist: new Uint32Array(DT_BINS + 1), costHist: new Uint32Array(COST_BINS + 1),
    };
  }

  function countInto(hist, bin) { hist[Math.min(hist.length - 1, Math.max(0, Math.round(bin)))]++; }

  function percentile(hist, q, binWidth) {
    const n = hist.reduce((a, b) => a + b, 0);
    if (!n) return null;
    let seen = 0;
    const bin = hist.findIndex((c) => (seen += c) > q * (n - 1));
    return +((bin < 0 ? hist.length - 1 : bin) * binWidth).toFixed(3);
  }

  // ---------- history ----------
  const HISTORY_MS = 299 * TICK_MS; // 300 rows, 50 ms apart
  const MAX_ROWS = 600;

  // With the fast clock, keeps only about one decision per 50 ms: the simulator's step
  function recordDecision(life, now, row) {
    if (life.fast && now - life.lastRow < TICK_MS - life.tickMs / 2) return;
    life.lastRow = now;
    const { rows } = life;
    rows.push(row);
    while (rows.length > MAX_ROWS || row.t - rows[0].t > HISTORY_MS) rows.shift();
  }

  // The current life, or the one that just ended until the next one starts. Per row: steer (output number), off
  // (heading offset), boost, S (length), t (ms), sh / dec_override (1 where the shield / DECODE changed the network's
  // choice). obs is base64 of float32 [n, dim]. Times are performance.now() ms.
  function history() {
    const { life } = bot, rows = life ? life.rows : [], shield = bot.activeShield();
    const column = (key) => rows.map((r) => r[key]);
    return {
      n: rows.length, dim: OBS_DIM, obs: packRows(column('f'), OBS_DIM), ver: EXT_VERSION,
      steer: column('steer'), off: column('off'), boost: column('boost'), S: column('S'), t: column('t'),
      sh: column('sh'), dec_override: column('dec'),
      shield: shield ? { horizon: shield.horizon, margin: shield.margin } : null,
      factors: bot.factors, // which rules were on
      duty: bot.factors && { n: life.decisions, dec: +(life.decodeChanges / Math.max(1, life.decisions)).toFixed(4) },
      tick_dt: life && { p50: percentile(life.dtHist, 0.5, 1), p90: percentile(life.dtHist, 0.9, 1), n: life.decisions },
      tick_cost_ms: life && { p50: percentile(life.costHist, 0.5, 0.1), p90: percentile(life.costHist, 0.9, 0.1) },
      life_t0: life && life.start, life_end: life && life.end,
    };
  }

  // ---------- opponents ----------
  // Every 100 ms, for the 4 nearest snakes within 700 px: the observation from THEIR point of view plus their choice.
  // The server sends each snake's wanted heading, so wang - ang is what the player is steering towards.
  const OPP_RADIUS = 700, OPP_NEAREST = 4, OPP_MAX_ROWS = 4000;
  const MAX_GAP_MS = 150; // a snake's previous state is only used when it is this fresh
  const AUX_COLUMNS = ['uid', 'boost', 'prev_off_raw', 'prev_off_bin', 'prev_dt_ms', 'dist', 'sp_prev', 'fsp', 'off', 'known_r', 'win_off'];
  // = ACT_OFFSETS in train/sim.py
  const ACT_OFFSETS = [0, 0.05, -0.05, 0.15, -0.15, 0.3, -0.3, 0.6, -0.6, 1, -1, 1.6, -1.6, 2.3, -2.3, Math.PI];
  const SESSION = Math.floor(Math.random() * 2147483647);
  let oppRows = [], oppDropped = 0, oppTicks = 0, nextUid = 0;
  let tracked = new WeakMap(); // snake object -> its previous state. The client makes a new object for every new snake.
  let tracking = false;

  const nearestOffset = (off) => {
    const error = (a) => Math.abs(wrapAngle(off - a));
    return ACT_OFFSETS.reduce((best, a) => (error(a) < error(best) ? a : best));
  };

  // The client only says whether WE boost. For others, read it from the speed: up to 14 while boosting, falling
  // back afterwards. trend: sign of the last speed change. null when undecidable.
  function inferBoost(snake, trend) {
    if (!Number.isFinite(snake.sp)) return null;
    if (!(snake.sp > cruiseSpeed(snake.sc) + 1)) return 0;
    if (snake.sp >= BOOST_SPEED - 0.5) return 1;
    return trend === undefined ? null : trend > 0 ? 1 : 0;
  }

  function recordOpponents() { // every 50 ms
    if (!window.__slitherRL_rec) return;
    const me = window.slither;
    if (!me || me.dead || typeof playing === 'undefined' || !playing || (typeof lagging !== 'undefined' && lagging)) {
      if (tracking) { tracked = new WeakMap(); tracking = false; } // stale data: start over
      return;
    }
    tracking = true;
    const now = performance.now(), store = ++oppTicks % 2 === 0, near = [];
    for (const o of slithers) {
      if (o === me || o.dead || !Number.isFinite(o.ang) || !Number.isFinite(o.wang) || !Number.isFinite(o.sp)) continue;
      const off = wrapAngle(o.wang - o.ang);
      let prev = tracked.get(o);
      if (!prev) { prev = { uid: ++nextUid, t: 0, off: 0, sp: o.sp, trend: 0 }; tracked.set(o, prev); }
      if (Math.abs(o.sp - prev.sp) > 0.04) prev.trend = Math.sign(o.sp - prev.sp);
      if (store && prev.t > 0 && now - prev.t <= MAX_GAP_MS) {
        const dist = Math.hypot(o.xx - me.xx, o.yy - me.yy);
        if (dist < OPP_RADIUS) near.push({ o, dist, off, boost: inferBoost(o, prev.trend), prev: { ...prev } });
      }
      Object.assign(prev, { t: now, off, sp: o.sp });
    }
    if (!near.length) return;
    near.sort((a, b) => a.dist - b.dist);

    let knownRadius = 0; // farthest food we know of: how much of the opponent's view we can reconstruct
    for (const food of foods) if (food && !food.eaten) knownRadius = Math.max(knownRadius, Math.hypot(food.xx - me.xx, food.yy - me.yy));

    for (const { o, dist, off, boost, prev } of near.slice(0, OPP_NEAREST)) {
      const prevBin = nearestOffset(prev.off);
      const { f } = bot.buildObs(o, prevBin);
      f[BOOST_INPUT] = boost;
      // map cells between their view window and ours, which is all we know about
      const windowShift = Math.max(Math.abs(mapCell(o.xx) - mapCell(me.xx)), Math.abs(mapCell(o.yy) - mapCell(me.yy)));
      oppRows.push({
        f, meta: [now, o.id, o.ang, o.wang, o.sp, o.sct, o.fam],
        aux: [prev.uid, boost, prev.off, prevBin, now - prev.t, dist, prev.sp, cruiseSpeed(o.sc), off, knownRadius, windowShift],
      });
    }
    const extra = oppRows.length - OPP_MAX_ROWS;
    if (extra > 0) { oppDropped += extra; oppRows.splice(0, extra); }
  }

  // Returns the rows and empties the buffer. meta columns: t_ms, id, ang, wang, sp, sct, fam.
  function takeOpp() {
    const rows = oppRows, dropped = oppDropped;
    oppRows = [];
    oppDropped = 0;
    return {
      n: rows.length, dim: OBS_DIM, obs: packRows(rows.map((r) => r.f), OBS_DIM), meta: rows.map((r) => r.meta),
      aux: rows.map((r) => r.aux), auxCols: AUX_COLUMNS, fmt: 'opp-v2', session: SESSION, ver: EXT_VERSION, dropped,
    };
  }

  // ---------- scenes ----------
  // A frame of the world every 500 ms, plus the newest one ("tail"), refreshed every 50 ms, so that a scene ends right
  // before the death. The format is what train/scenes.py reads.
  const FRAME_MS = 500, MAX_FRAMES = 40, TAIL_MS = 50;
  const SNAKE_RADIUS = 3500, FOOD_RADIUS = 3000; // px around our head
  let scene = null; // the current life's
  let finishedScene = null; // the last ended life's, until takeScene()

  const round = Math.round;
  const rounded = (v, scale) => { const r = round(v * scale) / scale; return Number.isFinite(r) ? r : null; };
  const px = (v) => rounded(v, 10);
  const deathStamp = () => (typeof dead_mtm !== 'undefined' && Number.isFinite(dead_mtm) ? dead_mtm : null);

  function startScene(now) {
    scene = { start: now, stampBefore: deathStamp(), frames: [], tail: null, nextFrame: now, nextTail: now, me: null, head: null, arena: null };
  }

  function sceneSnake(o, me) { // null when no part of it is close enough
    const close = (p) => { const dx = p.xx - me.xx, dy = p.yy - me.yy; return dx * dx + dy * dy <= SNAKE_RADIUS * SNAKE_RADIUS; };
    let near = o === me || close(o);
    const pts = [];
    for (let i = (o.pts || []).length - 1; i >= 0; i--) { // from head to tail
      const p = o.pts[i];
      if (!p || p.dying) continue;
      near = near || close(p);
      pts.push(px(p.xx), px(p.yy));
    }
    if (!near) return null;
    const prev = tracked.get(o);
    return {
      id: o.id, x: px(o.xx), y: px(o.yy), ang: rounded(o.ang, 1e4), wang: rounded(o.wang, 1e4), sp: rounded(o.sp, 1e3),
      sc: rounded(o.sc, 1e4), sct: o.sct, S: px(lengthOf(o, o === me ? o.rsc || 0 : 0)),
      boost: o === me ? (o.md ? 1 : 0) : inferBoost(o, prev && prev.trend), pts,
    };
  }

  function sceneFrame(now, off, boost) {
    const me = slither;
    const others = slithers.filter((o) => o && o !== me && !o.dead && Number.isFinite(o.xx) && Number.isFinite(o.yy));
    const food = [];
    for (const item of foods) {
      if (!item || item.eaten) continue;
      const dx = item.xx - me.xx, dy = item.yy - me.yy;
      if (dx * dx + dy * dy <= FOOD_RADIUS * FOOD_RADIUS) food.push(px(item.xx), px(item.yy), rounded(item.sz, 100));
    }
    const frame = {
      t: now, me_id: me.id, snakes: [me, ...others].map((o) => sceneSnake(o, me)).filter(Boolean), foods: food,
      act: { steer_off: rounded(off, 1e4), boost: boost ? 1 : 0 },
    };
    if (typeof lagging !== 'undefined' && lagging) frame.lag = true;
    scene.me = me;
    scene.head = scene.head || { policy: bot.policyName() || null, ext: EXT_VERSION, me_id: me.id };
    scene.arena = { grd, flux_grd: typeof flux_grd === 'number' ? flux_grd : null };
    return frame;
  }

  function recordScene(now, off, boost) { // after each decision
    if (!window.__slitherRL_rec) return;
    const full = now >= scene.nextFrame;
    if (!full && now < scene.nextTail) return;
    scene.nextTail = now + TAIL_MS;
    if (full) { // stay on the 500 ms grid, unless the page stalled for longer than that
      scene.nextFrame += FRAME_MS;
      if (scene.nextFrame <= now) scene.nextFrame = now + FRAME_MS;
    }
    try {
      const frame = sceneFrame(now, off, boost);
      if (full) {
        scene.frames.push(frame);
        if (scene.frames.length > MAX_FRAMES) scene.frames.shift();
        scene.tail = null;
      } else {
        frame.tail = true;
        scene.tail = frame;
      }
    } catch (e) { /* the client was changing its state: skip this frame */ }
  }

  function sceneData(end, ended) {
    let death = null, source = ended ? 'tick' : 'now';
    if (ended && scene.me) {
      death = scene.me.dead === true; // only a real death sets this; a lost connection does not
      const stamp = deathStamp(); // the client's own time of death is a little earlier than when we notice
      if (death && stamp !== null && stamp !== scene.stampBefore && stamp >= scene.start && stamp <= end && end - stamp <= 10000) {
        end = stamp;
        source = 'dead_mtm';
      }
    }
    const frames = [...scene.frames, scene.tail].filter((f) => f && f.t <= end);
    return {
      v: 1, label: null, ...scene.head, t_end_ms: end, ...scene.arena, dt_ms: FRAME_MS, death, ended, t_end_src: source,
      life_t0_ms: scene.start, frames,
    };
  }

  function endScene(now) {
    if (scene && scene.frames.length) finishedScene = sceneData(now, true);
    scene = null;
  }

  // The last ended life's scene (once), else the running life's so far, else null
  function takeScene() {
    const now = performance.now();
    if (!finishedScene && scene && !bot.isPlaying()) endScene(now); // over, but the control loop has not noticed yet
    if (finishedScene) {
      const done = finishedScene;
      finishedScene = null;
      return done;
    }
    return scene && scene.frames.length ? sceneData(now, false) : null;
  }

  Object.assign(bot, { newLife, countInto, recordDecision, history, recordOpponents, takeOpp, startScene, recordScene, endScene, takeScene });
})();
