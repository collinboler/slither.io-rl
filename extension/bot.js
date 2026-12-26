// Runs in the page's MAIN world so it can read slither.io's globals (slither, slithers, foods, grd...).
// The observation built here must match train/sim.py SlitherSim.obs() exactly (v1, and v2 = v1 + far block with obs_v2=True).
(() => {
  const TAU = Math.PI * 2;
  const K = 32, R_NEAR = 400, R_FAR = 1500, R_OWN = 600, R_FOOD_NEAR = 300, OWN_SKIP = 6;
  const MIN_BOOST_S = 11, BOOST_SP = 14, MSCPS = 430, P = 400, N_SCALARS = 10;
  const OBS_DIM = K * 9 + N_SCALARS; // = OBS_V1 (298): the v1 observation, unchanged
  // Observation v2 = the v1 observation followed by the FAR block (= train/sim.py OBS_V2 / FAR_*; keep in sync).
  // The server sends 480 px map sectors and the client knows about a 7x7-sector window around our head's sector, so the
  // far block only uses snakes / food inside that window ("known"), out to R_VIS. buildObs() always builds the full v2
  // observation; a policy reads its first policy.obs_dim (298 for every v1 policy, so those behave exactly as before).
  const OBS_V1 = OBS_DIM;
  const FAR_K = 16, R_VIS = 3000, VIS_SECTOR = 480, VIS_SECTORS = 3;
  const RING_R = [600, 1200, 2400]; // ring coverage radii; the gap scalars use the last two
  const FAR_DIM = 6 * FAR_K + 3 + 2 + 2; // 103
  const OBS_V2 = OBS_V1 + FAR_DIM; // 401
  const TICK_MS = 50; // the decision clock (sim step); a FAST life decides every cfg.fast.tick_ms instead (RUNTIME FACTORS)
  const SEG = 42 * (1 - 0.43); // 23.94 px steady-state body point spacing (sim.py SEG = MSL * (1 - CST))
  const SPEED_MUL = 31.25; // px per second per server speed unit (sim.py SPEED_MUL)
  const DT = 0.05, SP_ACC = 17, TURN_MUL = 0.033 * 125; // sim.py DT, SP_ACC (sp units / s), TURN_MUL (shield rollouts)
  const DEFAULT_BOOST_THRESHOLD = 0.5; // = loader.js / popup.js DEFAULTS.boostThreshold

  let policy = null;
  // shield: 'auto' (on iff policy.json has cfg.shield) | 'on' (cfg.shield or the defaults) | 'off'.
  // boostThresholdSet: the user moved the popup slider (then it beats policy.json cfg.boostThreshold).
  let settings = { autoRespawn: true, hud: true, greedy: true, boostThreshold: DEFAULT_BOOST_THRESHOLD, boostThresholdSet: false, shield: 'auto', statsReset: 0 };
  let prevOff = 0;
  let last = { steer: 0, boost: false, ms: 0 };
  let deadSince = 0;
  let best = 0;
  let lifeBest = 0; // longest length reached in the current life
  // Run stats per model (key = the HUD's model label), kept in this page's localStorage on the user's machine only:
  // runs = finished lives, avg / top = mean / max of each life's longest length. Popup "Reset run stats" clears them.
  const STATS_KEY = 'slitherRL_runStats_v1';
  function loadStats() {
    try { const v = JSON.parse(localStorage.getItem(STATS_KEY) || '{}'); return v && typeof v === 'object' ? v : {}; } catch (e) { return {}; }
  }
  function saveStats(v) { try { localStorage.setItem(STATS_KEY, JSON.stringify(v)); } catch (e) {} }
  const modelKey = () => (policy ? policy.name || 'ckpt ' + policy.update : '');
  function recordRun(len) {
    if (!policy || !(len > 0)) return;
    const all = loadStats(), k = modelKey(), r = all[k] || { n: 0, sum: 0, top: 0 };
    r.n += 1; r.sum += len; r.top = Math.max(r.top, len); r.last = len;
    all[k] = r; saveStats(all);
  }
  function maybeResetStats(t) { // popup button: settings.statsReset = time of the last click
    if (!(t > 0)) return;
    const all = loadStats();
    if ((all._resetAt || 0) >= t) return;
    saveStats({ _resetAt: t });
  }
  // last ~15 s of (observation, action) for offline analysis of deaths; memory only, never sent anywhere. One row per
  // decision, the last HIST rows (14.95 s at 50 ms). A FAST life keeps one decision per >= TICK_MS - tick_ms / 2 ms
  // (50 ms apart at tick_ms 25, 40 at 20, 35 at 35; 40 in a hidden tab, whose worker drives it every 20 ms) and trims
  // by time instead: the rows of the last HIST_SPAN_MS (= 300 rows at 50 ms spacing), so its row count can differ
  // from 300 (<= 2 * HIST: rows are >= 25 ms apart)
  const HIST = 300, HIST_SPAN_MS = (HIST - 1) * TICK_MS;
  let hist = [];
  let wasActive = false;
  // runtime factors (see RUNTIME FACTORS): the current life's state (kept after death until the next life starts, so
  // history() can report it), the factor draw source, and buildObs's ring occupancy output for ESCAPE
  let life = null;
  let fxRand = () => Math.random();
  let fastRand = () => Math.random(); // the FAST draws' own stream (see RUNTIME FACTORS)
  let fastTimer = 0, fastTimerMs = 0; // the FAST clock (tickFast): interval id and period, 0 = none
  const ringOut = { occ600: null, occ1200: null };

  // ---------- policy ----------
  function b64f32(s) {
    const bin = atob(s);
    const buf = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
    return new Float32Array(buf.buffer);
  }

  // Steering head: n_steer logits. The first act_offsets.length are fixed offsets from the current heading; a policy
  // trained with --macro-encircle has one more (n_steer = 17, json.macro = {"16": "encircle"}) whose offset comes from
  // the scripted ENCIRCLE controller (encircle() below). Older 16-steer policies have no macro and work as before.
  // Optional json.cfg (deploy settings that travel with the policy): {"shield": {"horizon": s, "margin": px},
  // "boostThreshold": p, "factorial" / "decode" / "edge" / "escape" / "fast": runtime factors, see RUNTIME FACTORS below}.
  // Policies without cfg behave exactly as before.
  function loadPolicy(json) {
    // obs_dim: 298 (v1: reads obs[0:298]) or 401 (v2: v1 + far block); its first layer must read exactly that many
    const inDim = Array.isArray(json.layers) && json.layers.length ? json.layers[0].in : undefined;
    if ((json.obs_dim !== OBS_V1 && json.obs_dim !== OBS_V2) || inDim !== json.obs_dim) {
      console.warn('[slither-rl] obs_dim mismatch', json.obs_dim, '(first layer in', inDim, '), expected', OBS_V1, 'or', OBS_V2);
      return;
    }
    const nFixed = json.act_offsets.length;
    const nSteer = json.n_steer || nFixed;
    const outLayer = json.layers[json.layers.length - 1];
    if (outLayer.out !== nSteer + 2) {
      console.warn('[slither-rl] policy output size', outLayer.out, 'does not match n_steer + 2 =', nSteer + 2);
      return;
    }
    const macro = json.macro || {};
    if (nSteer > nFixed && (macro[nFixed] || 'encircle') !== 'encircle') {
      console.warn('[slither-rl] unknown steering macro', macro[nFixed], '- it will steer straight');
    }
    policy = {
      obsDim: json.obs_dim,
      offsets: json.act_offsets,
      nSteer,
      macro,
      layers: json.layers.map((l) => ({ inp: l.in, out: l.out, w: b64f32(l.w), b: b64f32(l.b) })),
      update: json.update,
      name: json.name,
      ext: json.ext,
      cfg: json.cfg && typeof json.cfg === 'object' ? json.cfg : null,
    };
    policy.fx = factorConfig(policy.cfg); // null unless cfg has factorial / decode / edge / escape / fast
    fxRand = policy.fx && policy.fx.seed !== null ? mulberry32(policy.fx.seed) : () => Math.random();
    fastRand = policy.fx && policy.fx.seed !== null ? mulberry32(policy.fx.seed ^ FAST_SEED_XOR) : () => Math.random();
    syncFastClock();
    console.log('[slither-rl] policy loaded', json.name || '', 'update', json.update, nSteer > nFixed ? '(+encircle)' : '',
      json.obs_dim > OBS_V1 ? '(obs v2)' : '', policy.cfg ? 'cfg ' + JSON.stringify(policy.cfg) : '');
  }

  function forward(x) {
    let h = x;
    policy.layers.forEach((l, li) => {
      const y = new Float32Array(l.out);
      for (let o = 0; o < l.out; o++) {
        let s = l.b[o];
        const row = o * l.inp;
        for (let i = 0; i < l.inp; i++) s += l.w[row + i] * h[i];
        y[o] = li < policy.layers.length - 1 && s < 0 ? 0 : s;
      }
      h = y;
    });
    return h;
  }

  function sample(logits) {
    let m = -Infinity;
    for (const v of logits) m = Math.max(m, v);
    const p = logits.map((v) => Math.exp(v - m));
    const z = p.reduce((a, b) => a + b, 0);
    let r = Math.random() * z;
    for (let i = 0; i < p.length; i++) if ((r -= p[i]) <= 0) return i;
    return p.length - 1;
  }

  // ---------- observation ----------
  const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
  const wrapA = (a) => { a = (a + Math.PI) % TAU; return (a < 0 ? a + TAU : a) - Math.PI; }; // = sim.py wrap: [-pi, pi)

  function sectorOf(dx, dy, ang) {
    let rel = Math.atan2(dy, dx) - ang + Math.PI / K;
    rel = ((rel % TAU) + TAU) % TAU;
    const s = Math.floor(rel / (TAU / K));
    return s >= K ? K - 1 : s;
  }

  // sectorOf with the direction given as its angle a = atan2(dy, dx) and n sectors (sector 0 straight ahead); for n = K
  // it is exactly sectorOf (same float operations), so one atan2 serves both the 32- and the 16-sector features
  function sectorOfA(a, ang, n) {
    let rel = a - ang + Math.PI / n;
    rel = ((rel % TAU) + TAU) % TAU;
    const s = Math.floor(rel / (TAU / n));
    return s >= n ? n - 1 : s;
  }

  // longest circular run of empty sectors in occ (K entries, 0 = empty) / K: 1 when nothing is there
  function maxGap(occ) {
    let best = 0, run = 0;
    for (let i = 0; i < 2 * K && best < K; i++) {
      if (occ[i % K]) run = 0;
      else if (++run > best) best = run;
    }
    return Math.min(best, K) / K;
  }

  function scoreOf(o, sctAdd = 0) {
    const sct = Math.min(o.sct + sctAdd, fpsls.length - 1);
    return 15 * (fpsls[sct] + o.fam / fmlts[sct] - 1) - 5;
  }

  function alivePts(o) {
    const out = [];
    for (let i = o.pts.length - 1; i >= 0; i--) {
      const p = o.pts[i];
      if (!p.dying) out.push(p); // newest first
    }
    return out;
  }

  // Observation v2 of snake `me` (our own snake, or another one for the opponent recorder): Float32Array(OBS_V2) =
  //  [0, OBS_V1)       v1: 9 blocks of K = 32 sectors + 10 scalars (= sim.py SlitherSim.obs v1; unchanged)
  //  [OBS_V1, OBS_V2)  far block (= sim.py far block, obs_v2=True). Window: with coordinates relative to the arena centre
  //    (xx - grd, yy - grd) our window is the map sectors floor(x / 480) within VIS_SECTORS (3) columns / rows of our
  //    head's sector. An enemy snake is KNOWN iff its head or one of its body points (the v1 point set: k = 0 head,
  //    k = 1..min(sct, P) newest alive points) lies in the window; then all of its points / its head count. Food is
  //    known iff it lies in the window. 16-sector blocks use the v1 sector rule with 16 sectors (sector 0 ahead):
  //      vbody  max over known enemy points of clamp(1 - ds / R_VIS), ds = max(0, d - 14.5 sc_j) (as v1)
  //      vhead  max over known enemy heads of clamp(1 - d / R_VIS)
  //      vbig   max over known enemy heads of clamp(1 - d / R_VIS) * sigmoid(log(S_j / S_me))
  //      vmass  min(1, log1p(number of known enemy points with ds < R_VIS) / 6)
  //      vfood  log1p(sum over known food with R_FAR <= d < R_VIS of sz^2/10 * (1 - d / R_VIS) / 20)
  //      vwall  clamp(1 - t / R_VIS), t = distance along the sector-centre ray to the border (as v1 wall)
  //    then 7 scalars: ring coverage (share of the 32 v1 sectors holding a known enemy point with ds < r) for r = 600,
  //    1200, 2400; the longest circular run of empty 32-sectors / 32 for r = 1200, 2400; min(1, known snakes / 50);
  //    min(1, log1p(sum of known enemy scores / ours) / 5).
  // dbg (parity tests only): an object that receives known = [known snake objects], knownFood = [indices into foods].
  // ring (ESCAPE only): an object that receives occ600 / occ1200 = the Uint8Array(K) ring occupancies behind the coverage
  // and gap scalars (sector s = direction ang + s 2pi/K, as every 32-sector block); f is the same with or without it.
  function buildObs(me, prevOverride, dbg, ring) {
    const po = prevOverride === undefined ? prevOff : prevOverride;
    const f = new Float32Array(OBS_V2);
    const NEAR = 0, FAR = K, HEAD = 2 * K, THREAT = 3 * K, BIG = 4 * K, FN = 5 * K, FF = 6 * K, WALL = 7 * K, OWN = 8 * K, SC = 9 * K;
    const VBODY = OBS_V1, VHEAD = VBODY + FAR_K, VBIG = VHEAD + FAR_K, VMASS = VBIG + FAR_K, VFOOD = VMASS + FAR_K;
    const VWALL = VFOOD + FAR_K, VSC = VWALL + FAR_K;
    // logical positions (no fx/fy display smoothing), like the sim and the server
    const hx = me.xx, hy = me.yy;
    const ang = me.ang;
    const S = Math.max(scoreOf(me, me.rsc || 0), 10);
    const sc = me.sc;

    // far-block window: map sectors (relative to the arena centre) within VIS_SECTORS of our head's sector
    const G = grd; // arena centre (a page global: read once)
    const wx = Math.floor((hx - G) / VIS_SECTOR), wy = Math.floor((hy - G) / VIS_SECTOR);
    const inWin = (x, y) => {
      const cx = Math.floor((x - G) / VIS_SECTOR) - wx;
      if (cx < -VIS_SECTORS || cx > VIS_SECTORS) return false;
      const cy = Math.floor((y - G) / VIS_SECTOR) - wy;
      return cy >= -VIS_SECTORS && cy <= VIS_SECTORS;
    };
    const mass = new Float64Array(FAR_K); // known enemy points with ds < R_VIS per 16-sector
    const occ = [new Uint8Array(K), new Uint8Array(K), new Uint8Array(K)]; // per RING_R: 32-sector occupied
    let nKnown = 0, sumKnownS = 0;
    if (dbg) { dbg.known = []; dbg.knownFood = []; }

    for (const o of slithers) {
      if (o === me || o.dead) continue;
      const rj = 14.5 * o.sc;
      const ox = o.xx, oy = o.yy;
      const pts = alivePts(o);
      const nval = Math.min(o.sct, P);
      const nk = Math.min(nval, pts.length);
      let known = inWin(ox, oy); // head, else the first body point found in the window
      for (let k = 0; !known && k < nk; k++) known = inWin(pts[k].xx, pts[k].yy);
      // k = 0 head, k = 1..nval body
      for (let k = 0; k <= nk; k++) {
        let px, py;
        if (k === 0) { px = ox; py = oy; } else { const p = pts[k - 1]; px = p.xx; py = p.yy; }
        const dx = px - hx, dy = py - hy;
        const d = Math.sqrt(dx * dx + dy * dy);
        let s = -1;
        if (known && d - rj < R_VIS) { // far block: one atan2 for the 16- and the 32-sector index
          const a = Math.atan2(dy, dx);
          s = sectorOfA(a, ang, K); // === sectorOf(dx, dy, ang)
          const s16 = sectorOfA(a, ang, FAR_K);
          const ds = Math.max(0, d - rj);
          const v = 1 - ds / R_VIS;
          if (v > f[VBODY + s16]) f[VBODY + s16] = v;
          mass[s16]++;
          if (ds < RING_R[2]) {
            occ[2][s] = 1;
            if (ds < RING_R[1]) { occ[1][s] = 1; if (ds < RING_R[0]) occ[0][s] = 1; }
          }
        }
        if (d - rj > R_FAR) continue;
        const ds = Math.max(0, d - rj);
        if (s < 0) s = sectorOf(dx, dy, ang);
        const n = clamp01(1 - ds / R_NEAR), fa = clamp01(1 - ds / R_FAR);
        if (n > f[NEAR + s]) f[NEAR + s] = n;
        if (fa > f[FAR + s]) f[FAR + s] = fa;
      }
      // head features
      const dx = ox - hx, dy = oy - hy;
      const hd = Math.sqrt(dx * dx + dy * dy);
      const hprox = clamp01(1 - hd / R_FAR);
      if (hprox > 0) {
        const s = sectorOf(dx, dy, ang);
        const toMe = Math.atan2(-dy, -dx);
        const threat = hprox * Math.max(0, Math.cos(o.ang - toMe)) * (o.sp / BOOST_SP);
        const Sj = Math.max(scoreOf(o), 10);
        const big = hprox / (1 + Math.exp(-Math.log(Sj / S)));
        if (hprox > f[HEAD + s]) f[HEAD + s] = hprox;
        if (threat > f[THREAT + s]) f[THREAT + s] = threat;
        if (big > f[BIG + s]) f[BIG + s] = big;
      }
      if (known) {
        if (dbg) dbg.known.push(o);
        const Sj = Math.max(scoreOf(o), 10);
        nKnown++;
        sumKnownS += Sj;
        if (hd < R_VIS) {
          const s16 = sectorOfA(Math.atan2(dy, dx), ang, FAR_K);
          const v = 1 - hd / R_VIS;
          const big = v / (1 + Math.exp(-Math.log(Sj / S)));
          if (v > f[VHEAD + s16]) f[VHEAD + s16] = v;
          if (big > f[VBIG + s16]) f[VBIG + s16] = big;
        }
      }
    }
    for (let s = 0; s < FAR_K; s++) f[VMASS + s] = Math.min(1, Math.log1p(mass[s]) / 6);
    for (let r = 0; r < 3; r++) {
      let n = 0;
      for (let s = 0; s < K; s++) n += occ[r][s];
      f[VSC + r] = n / K;
    }
    f[VSC + 3] = maxGap(occ[1]);
    f[VSC + 4] = maxGap(occ[2]);
    if (ring) { ring.occ600 = occ[0]; ring.occ1200 = occ[1]; }
    f[VSC + 5] = Math.min(1, nKnown / 50);
    f[VSC + 6] = Math.min(1, Math.log1p(sumKnownS / S) / 5);

    // own body (skip the points right behind the head)
    {
      const pts = alivePts(me);
      const nval = Math.min(me.sct, P);
      const r = 14.5 * sc;
      for (let k = OWN_SKIP; k <= Math.min(nval, pts.length); k++) {
        const p = pts[k - 1];
        const dx = p.xx - hx, dy = p.yy - hy;
        const ds = Math.max(0, Math.sqrt(dx * dx + dy * dy) - r);
        const v = clamp01(1 - ds / R_OWN);
        if (v > 0) {
          const s = sectorOf(dx, dy, ang);
          if (v > f[OWN + s]) f[OWN + s] = v;
        }
      }
    }

    // food
    const fn = new Float32Array(K), ff = new Float32Array(K);
    const vfood = new Float64Array(FAR_K);
    for (let i = 0; i < foods.length; i++) {
      const fo = foods[i];
      if (!fo || fo.eaten) continue;
      if (dbg && inWin(fo.xx, fo.yy)) dbg.knownFood.push(i);
      const dx = fo.xx - hx, dy = fo.yy - hy;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d >= R_FAR) { // far block: known food from R_FAR out to R_VIS
        if (d < R_VIS && inWin(fo.xx, fo.yy)) vfood[sectorOfA(Math.atan2(dy, dx), ang, FAR_K)] += ((fo.sz * fo.sz) / 10) * (1 - d / R_VIS);
        continue;
      }
      const v = (fo.sz * fo.sz) / 10;
      const s = sectorOf(dx, dy, ang);
      if (d < R_FOOD_NEAR) fn[s] += v; else ff[s] += v * (1 - d / R_FAR);
    }
    for (let s = 0; s < K; s++) {
      f[FN + s] = Math.log1p(fn[s] / 5);
      f[FF + s] = Math.log1p(ff[s] / 20);
    }
    for (let s = 0; s < FAR_K; s++) f[VFOOD + s] = Math.log1p(vfood[s] / 20);

    // wall: map is a circle centered at (grd, grd)
    const R = typeof flux_grd === 'number' && flux_grd > 0 ? flux_grd : grd * 0.98;
    const px = hx - grd, py = hy - grd;
    const pp = px * px + py * py;
    for (let s = 0; s < K; s++) {
      const a = ang + (s * TAU) / K;
      const ux = Math.cos(a), uy = Math.sin(a);
      const pu = px * ux + py * uy;
      const t = -pu + Math.sqrt(Math.max(0, pu * pu - (pp - R * R)));
      f[WALL + s] = clamp01(1 - t / R_FAR);
    }
    for (let s = 0; s < FAR_K; s++) { // the same rays for the 16 far sectors, out to R_VIS
      const a = ang + (s * TAU) / FAR_K;
      const ux = Math.cos(a), uy = Math.sin(a);
      const pu = px * ux + py * uy;
      const t = -pu + Math.sqrt(Math.max(0, pu * pu - (pp - R * R)));
      f[VWALL + s] = clamp01(1 - t / R_VIS);
    }

    const r = Math.sqrt(pp);
    const sct = me.sct + (me.rsc || 0);
    f[SC + 0] = Math.log(S) / 10;
    f[SC + 1] = sc / 6;
    f[SC + 2] = Math.min(sct, MSCPS) / MSCPS;
    f[SC + 3] = me.sp / BOOST_SP;
    f[SC + 4] = me.md ? 1 : 0;
    f[SC + 5] = S > MIN_BOOST_S ? 1 : 0;
    f[SC + 6] = 0.13 + 0.87 * Math.pow((7 - sc) / 6, 2);
    f[SC + 7] = clamp01(1 - (R - r) / R_FAR);
    f[SC + 8] = Math.sin(po);
    f[SC + 9] = Math.cos(po);
    return { f, S };
  }

  // ---------- ENCIRCLE macro (JS port of train/sim.py encircle_offsets; keep in sync, checked by tests/parity.mjs) ----------
  // Target: the nearest snake (head to head) smaller than ENC_RATIO x our score, if closer than ENC_REACH. Aim at a point
  // on a ring around where its head will be in ENC_LEAD_T s, ENC_ANG_OFF rad further round than us, in the direction we
  // already face (target on our left -> counter-clockwise, else clockwise). Ring radius shrinks with distance and is
  // capped so our own body can close it. Returns the heading offset in [-pi, pi); 0 (straight) when there is no target.
  // = sim.py ENC_* constants
  const ENC_RATIO = 2.0, ENC_REACH = 1500, ENC_LEAD_T = 0.8, ENC_ANG_OFF = 1.4, ENC_SHRINK = 0.6, ENC_RMIN = 130;
  const ENC_RMAX = 400, ENC_BODY_FRAC = 0.85, ENC_RMAX_MIN = 78;
  function encircle(me) {
    const hx = me.xx, hy = me.yy;
    const Sme = Math.max(scoreOf(me, me.rsc || 0), 10);
    let tgt = null, dist = Infinity;
    for (const o of slithers) {
      if (o === me || o.dead || !Number.isFinite(o.xx) || !Number.isFinite(o.yy)) continue;
      if (!(Math.max(scoreOf(o), 10) < ENC_RATIO * Sme)) continue;
      const dx = o.xx - hx, dy = o.yy - hy;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d < dist) { dist = d; tgt = o; }
    }
    if (!tgt || !(dist < ENC_REACH)) return { off: 0, tgt: null, dist, sign: 0, rr: 0 };
    const lead = (Number.isFinite(tgt.sp) ? tgt.sp : 0) * SPEED_MUL * ENC_LEAD_T;
    const ta = Number.isFinite(tgt.ang) ? tgt.ang : 0;
    const tx = tgt.xx + Math.cos(ta) * lead, ty = tgt.yy + Math.sin(ta) * lead; // predicted target head = ring centre
    const rx = hx - tx, ry = hy - ty; // ring centre -> us
    const theta = Math.atan2(ry, rx);
    const cross = Math.cos(me.ang) * -ry - Math.sin(me.ang) * -rx; // heading x (centre - us)
    const sign = cross >= 0 ? 1 : -1;
    const sct = Math.max(1, Math.min(me.sct + (me.rsc || 0), MSCPS)); // = sim.sct() (score-derived, clamped)
    const rmaxEff = Math.max(Math.min(ENC_RMAX, (ENC_BODY_FRAC * sct * SEG) / TAU), ENC_RMAX_MIN);
    const rr = Math.min(Math.max(dist * ENC_SHRINK, ENC_RMIN), rmaxEff);
    const a = theta + sign * ENC_ANG_OFF;
    const ax = tx + Math.cos(a) * rr, ay = ty + Math.sin(a) * rr;
    const off = wrapA(Math.atan2(ay - hy, ax - hx) - me.ang);
    return { off: Number.isFinite(off) ? off : 0, tgt, dist, sign, rr };
  }

  // Heading offset for steering index `steer` of the loaded policy -> { off, macro } (macro: null for a fixed offset).
  function steerOffset(steer, me) {
    const nFixed = policy.offsets.length;
    if (steer < nFixed) return { off: policy.offsets[steer], macro: null };
    if (steer === nFixed && policy.nSteer > nFixed && (policy.macro[nFixed] || 'encircle') === 'encircle') {
      return { off: encircle(me).off, macro: 'encircle' };
    }
    return { off: 0, macro: 'unknown' };
  }

  // ---------- safety shield (same contract as the sim's shield; keep in sync) ----------
  // After the policy picks (a*, b*), a short kinematic lookahead vetoes a choice that would collide:
  //  - candidates: every steering index a (its offset as steerOffset() gives it: fixed, or the ENCIRCLE offset at the
  //    current state) x boost b in {0, 1}; b = 1 only if our score > MIN_BOOST_S, else (a, 1) is the same as (a, 0)
  //  - rollout of our head: target heading ang + off(a) held fixed, H = round(horizon / DT) steps of exactly the
  //    sim.step kinematics (speed ramp towards BOOST_SP or 5.39 + 0.4 sc, turn limit TURN_MUL scang min(sp/4.8, 1) DT,
  //    move sp SPEED_MUL DT), sc / scang of our current size held fixed
  //  - obstacles: every other live snake's head + body points exactly as buildObs() uses them (static), plus its head
  //    moving straight on at its current speed; a hit is any of them closer than 14.5 sc_j + 8 sc_me + margin (the
  //    sim's collision radius + margin), or our head outside the arena radius R that buildObs() uses
  //  - t(a, b) = first step that hits, H + 1 if none (safe)
  //  - choice: (1) (a*, b*) if safe; (2) else (a*, 0) if b* = 1 and that is safe; (3) else the safe (a, 0) with the
  //    highest policy probability; (4) else the safe (a, 1) likewise; (5) else the latest hit t, then the highest
  //    probability, then b = 0. Equal probabilities -> lowest index. Deterministic.
  const SHIELD_DEFAULTS = { horizon: 0.6, margin: 6 };
  const SHIELD_MAX_H = 100; // 5 s of lookahead at most: bounds the per-tick cost of a malformed cfg
  const SIM_OFFSETS = [0.0, 0.05, -0.05, 0.15, -0.15, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0, 1.6, -1.6, 2.3, -2.3, Math.PI]; // = sim.py ACT_OFFSETS

  function pyRound(x) { // Python round(): exact halves go to the even neighbour (H must match the sim's round())
    const f = Math.floor(x), d = x - f;
    return d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 === 0 ? f : f + 1;
  }

  // {horizon (s), margin (px), H (steps)} from a cfg.shield-like object; missing / invalid fields take the defaults
  function shieldParams(cfg) {
    const c = cfg && typeof cfg === 'object' ? cfg : {};
    const horizon = Number.isFinite(c.horizon) && c.horizon >= 0 ? c.horizon : SHIELD_DEFAULTS.horizon;
    const margin = Number.isFinite(c.margin) ? c.margin : SHIELD_DEFAULTS.margin;
    return { horizon, margin, H: Math.min(pyRound(horizon / DT), SHIELD_MAX_H) };
  }

  // The shield config in force ({horizon, margin, H}), or null when it is off: settings.shield 'off' -> off, 'on' ->
  // policy.json cfg.shield or the defaults, 'auto' (default) -> on iff the loaded policy has cfg.shield.
  function activeShield() {
    if (!policy || settings.shield === 'off') return null;
    const pc = policy.cfg ? policy.cfg.shield : null;
    const has = pc === true || (!!pc && typeof pc === 'object');
    if (settings.shield === 'on' || has) return shieldParams(has ? pc : null);
    return null;
  }

  // policy.json cfg.boostThreshold replaces the default threshold unless the user set one in the popup (flag
  // boostThresholdSet, or a stored value other than the default from before the flag existed)
  function boostThreshold() {
    const userSet = settings.boostThresholdSet === true || settings.boostThreshold !== DEFAULT_BOOST_THRESHOLD;
    const pc = policy && policy.cfg ? policy.cfg.boostThreshold : undefined;
    return !userSet && Number.isFinite(pc) ? pc : settings.boostThreshold;
  }

  // offset of steering index a: the loaded policy's (steerOffset); with no policy loaded, the sim's ACT_OFFSETS with
  // index 16 = ENCIRCLE (so parity tests can call shield() on their own)
  function candOffset(a, me) {
    if (policy) return steerOffset(a, me);
    if (a < SIM_OFFSETS.length) return { off: SIM_OFFSETS[a], macro: null };
    if (a === SIM_OFFSETS.length) return { off: encircle(me).off, macro: 'encircle' };
    return { off: 0, macro: 'unknown' };
  }

  function softmax(logits) {
    let m = -Infinity;
    for (const v of logits) m = Math.max(m, v);
    const p = logits.map((v) => Math.exp(v - m));
    const z = p.reduce((a, b) => a + b, 0);
    return p.map((v) => v / z);
  }

  // probs: steering probabilities (length = number of steering indices); aStar, bStar (0/1): the policy's choice.
  // Returns { steer, boost (0/1), overridden, t: [[t(a, 0), t(a, 1)] per a], off, macro (of the chosen steer), H }.
  function shieldEval(me, probs, aStar, bStar, cfg) {
    const { margin, H } = shieldParams(cfg);
    const nS = probs.length;
    const offs = [];
    for (let a = 0; a < nS; a++) offs.push(candOffset(a, me));
    const hx = me.xx, hy = me.yy, ang0 = me.ang, sp0 = me.sp, scMe = me.sc;
    const scang = 0.13 + 0.87 * Math.pow((7 - scMe) / 6, 2);
    const nsp = 5.39 + 0.4 * scMe;
    const canBoost = Math.max(scoreOf(me, me.rsc || 0), 10) > MIN_BOOST_S;
    const acc = SP_ACC * DT;
    // Obstacles our head can reach. It moves at most H * max(sp, BOOST_SP) * SPEED_MUL * DT px (sp only ramps towards
    // a target <= BOOST_SP), so anything further than that plus its hit distance can never be hit: the filter changes
    // no result, it only keeps the rollouts cheap. Hit distances are stored squared.
    const reachMe = H * Math.max(BOOST_SP, Number.isFinite(sp0) ? sp0 : 0) * SPEED_MUL * DT;
    const px = [], py = [], pl = []; // static points
    const mx = [], my = [], mvx = [], mvy = [], ml = []; // moving heads: now, displacement per step
    for (const o of slithers) {
      if (o === me || o.dead) continue;
      const lim = 14.5 * o.sc + 8 * scMe + margin;
      if (!(lim > 0)) continue; // distance < lim <= 0 never happens
      const lim2 = lim * lim, reach = reachMe + lim, reach2 = reach * reach;
      const pts = alivePts(o);
      const nval = Math.min(o.sct, P);
      for (let k = 0; k <= Math.min(nval, pts.length); k++) { // = buildObs: k = 0 head, k = 1..nval newest body points
        let x, y;
        if (k === 0) { x = o.xx; y = o.yy; } else { const p = pts[k - 1]; x = p.xx; y = p.yy; }
        const dx = x - hx, dy = y - hy;
        if (dx * dx + dy * dy <= reach2) { px.push(x); py.push(y); pl.push(lim2); }
      }
      const v = o.sp * SPEED_MUL * DT;
      const rm = reach + H * Math.abs(v), dx = o.xx - hx, dy = o.yy - hy;
      if (dx * dx + dy * dy <= rm * rm) { mx.push(o.xx); my.push(o.yy); mvx.push(Math.cos(o.ang) * v); mvy.push(Math.sin(o.ang) * v); ml.push(lim2); }
    }
    const R = typeof flux_grd === 'number' && flux_grd > 0 ? flux_grd : grd * 0.98; // = buildObs wall
    const nP = px.length, nM = mx.length;
    function rollout(off, b) {
      const tgt = ang0 + off, tsp = b ? BOOST_SP : nsp;
      let x = hx, y = hy, a = ang0, sp = sp0;
      for (let k = 1; k <= H; k++) {
        const ds = tsp - sp;
        sp += ds > acc ? acc : ds < -acc ? -acc : ds;
        const mt = TURN_MUL * scang * Math.min(sp / 4.8, 1) * DT;
        const da = wrapA(tgt - a);
        a += da > mt ? mt : da < -mt ? -mt : da;
        const v = sp * SPEED_MUL * DT;
        x += Math.cos(a) * v;
        y += Math.sin(a) * v;
        const wx = x - grd, wy = y - grd;
        if (Math.sqrt(wx * wx + wy * wy) > R) return k;
        for (let i = 0; i < nP; i++) { const dx = px[i] - x, dy = py[i] - y; if (dx * dx + dy * dy < pl[i]) return k; }
        for (let i = 0; i < nM; i++) { const dx = mx[i] + mvx[i] * k - x, dy = my[i] + mvy[i] * k - y; if (dx * dx + dy * dy < ml[i]) return k; }
      }
      return H + 1;
    }
    const memo = new Map(); // equal offsets (e.g. ENCIRCLE with no target = straight) roll out once
    const tOf = (off, b) => {
      const key = b + ':' + off;
      let r = memo.get(key);
      if (r === undefined) { r = rollout(off, b); memo.set(key, r); }
      return r;
    };
    const t = offs.map(({ off }) => { const t0 = tOf(off, 0); return [t0, canBoost ? tOf(off, 1) : t0]; });

    const bs = bStar ? 1 : 0;
    let steer = aStar, boost = bs;
    const safe = (a, b) => !!t[a] && t[a][b] > H;
    if (nS > 0 && !safe(aStar, bs)) {
      const likedSafe = (b) => { // safe index with the highest probability, lowest index on ties
        let best = -1;
        for (let a = 0; a < nS; a++) if (t[a][b] > H && (best < 0 || probs[a] > probs[best])) best = a;
        return best;
      };
      let a1;
      if (bs === 1 && safe(aStar, 0)) boost = 0;
      else if ((a1 = likedSafe(0)) >= 0) { steer = a1; boost = 0; }
      else if ((a1 = likedSafe(1)) >= 0) { steer = a1; boost = 1; }
      else { // nothing is safe: put the hit off longest
        let ba = -1, bb = 0;
        for (const b of [0, 1]) {
          for (let a = 0; a < nS; a++) {
            if (ba < 0 || t[a][b] > t[ba][bb] || (t[a][b] === t[ba][bb] && probs[a] > probs[ba])) { ba = a; bb = b; }
          }
        }
        steer = ba; boost = bb;
      }
    }
    const o = offs[steer] || { off: 0, macro: 'unknown' };
    return { steer, boost, overridden: steer !== aStar || boost !== bs, t, off: o.off, macro: o.macro, H };
  }

  // ---------- RUNTIME FACTORS (factorial test of decode / edge / escape / fast rules on top of the policy) ----------
  // Off unless policy.json cfg has "factorial", "decode", "edge", "escape" or "fast": without them none of this runs and
  // the bot steers, boosts and records exactly as before (checked tick by tick against the
  // previous bot.js). With them:
  //   cfg.factorial = {decode: p, edge: p, escape_act: p, seed?: n}. At the start of each life DECODE is on with
  //     probability p (only in greedy mode) and EDGE likewise, one draw each; ESCAPE is watched in every life and each
  //     trigger episode draws act (p escape_act: the escape steering is applied) or shadow (computed and logged only).
  //     Draws use Math.random, or with seed a mulberry32 stream started when the policy loads (reproducible tests).
  //     A factor missing from factorial is on (p = 1) iff its parameter block below is present, else off; ESCAPE is
  //     watched only with factorial.escape_act or cfg.escape.
  //   cfg.factorial.fast = p (0.1.14): FAST is on in a life with probability p, one draw at life start from its own
  //     stream (fastRand: mulberry32(seed ^ FAST_SEED_XOR) with a seed, else Math.random; p 0 or 1 draws nothing), so
  //     adding FAST to a cfg leaves every other draw exactly as it was. Missing from factorial: on (p = 1) iff cfg.fast is
  //     present; with neither, FAST is not part of the design (no draw, no FAST clock, history() factors without "fast").
  //   cfg.decode / cfg.edge / cfg.escape / cfg.fast: parameters (any missing field takes the *_DEFAULTS value below;
  //     fast.tick_ms is clamped to [FAST_MIN_MS, TICK_MS]).
  // FAST (decision clock): the life's decisions (buildObs, forward, action choice, these factors, the shield) run every
  //   tick_ms on their own timer (tickFast) instead of every TICK_MS; the 50 ms clock still starts the life (its first
  //   decision) and notices its end. Every duration in the rules is in ms (latches, windows, refractory and calm times,
  //   the band duty, weighted by the ms between decisions), so they keep their meaning at any rate; counts are of
  //   decisions (history duty.n, episode n) and the duty shares are shares of decisions. history() keeps one decision per
  //   >= TICK_MS - tick_ms / 2 ms (about 50 ms apart at tick_ms 25) over the last 15 s (HIST_SPAN_MS, by time: the row
  //   count can differ from 300, see HIST); the opponent recorder keeps its own 50 ms clock; tick_dt is the realized
  //   interval. The policy was trained at 50 ms steps: its previous-steering
  //   input (obs SC+8/9) is the previous decision's, tick_ms ago. In a hidden tab the worker clock (20 ms) drives it: at
  //   most one decision per worker message. The game client sends the steering angle at most every ~33 ms and boost
  //   changes at most every ~50 ms (oef), so tick_ms below ~17 ms (one 60 fps frame) cannot help.
  //   A steering offset is relative to the heading at the decision (target = ang + off) and the sim turns at most
  //   ~0.09-0.2 rad per 50 ms step, so re-deciding a small offset every tick_ms turns up to 50 / tick_ms (frame-capped)
  //   times faster than the policy learned. fast.anchor_ms > 0 (default 0 = off): a decision that keeps the fixed
  //   steering index of the anchor decision less than anchor_ms after it keeps the anchor's absolute target heading
  //   (the 50 ms turn semantics at anchor_ms 50); a new index, the ENCIRCLE macro or anchor_ms elapsed re-anchors.
  // DECODE (replaces greedy argmax + threshold): boost turns on when pBoost > on_thr, stays on >= latch_ms and until
  //   pBoost < off_thr; steering keeps the previous index (ENCIRCLE included) unless another logit exceeds its logit by
  //   > margin (or max_hold_ms > 0 has passed). An unsafe kept index is left to the safety shield when it is on (the
  //   shield replaces an unsafe choice by the best safe one, which is the argmax whenever that is safe).
  // EDGE (length S >= min_len): dW = R - |head - (grd, grd)|, R = flux_grd (or grd * 0.98) as buildObs uses.
  //   Wall margin (S >= wall_min_len, default min_len): while dW < max(wall_px, wall_turns x turn radius at the current
  //   size and speed), a choice whose target heading points outward (radial component > 0) is replaced by the
  //   highest-logit fixed offset that does not. Band: when dW > band_out or dW < band_in and calm (no enemy head within
  //   head_r px, near food mass (FN block, sz^2/10 units) <= food_mass, no ESCAPE episode in progress, act or shadow),
  //   steer the fixed offset closest to tangential travel in the current rotation sense tilted toward dW = target
  //   (tilt = clamp((dW - target) / gain, +-max_tilt) of a radial unit). The override starts only after calm_on_ms of
  //   continuous calm outside the band (a debounce: a head near head_r or food near food_mass would otherwise switch it
  //   every tick; 0 = the plain gate) and stops at once when calm ends. The band override's share of time over the last
  //   duty_window_ms is capped: at duty_cap it stops until the share is back to duty_release (blocks, not alternate ticks).
  //   The zone / eligibility / calm shares are logged in every factor life (EDGE off too: the control arm's baseline).
  // ESCAPE (S >= min_len): trigger cov600 >= on600 or (cov1200 >= on1200 and gap1200 <= on_gap) (far-block scalars
  //   FAR_SC + 0 / 1 / 3); episode ends when cov600 < off600 and cov1200 < off1200, after max_ms, or at death; then
  //   refractory_ms without a new one. Direction (escapeDir): the centre of the widest free run of 32-sectors, 1200 px
  //   ring first (first_r; a free 1200 sector is free at 600 too, so it is a way out through the ring), then 600 px;
  //   the border ray counts as occupied within the radius (wall_occ); runs with an enemy head within head_r px within
  //   head_span sectors of the run centre (both sides alike: sectors floor(c) - span .. ceil(c) + span) are skipped (a
  //   head that close always occupies its own sector, so this is what keeps us out of a narrow run beside a head);
  //   steer = the closest fixed offset. Boost when a free run exists, S > boost_min_len and the 1200 px gap shrank by
  //   >= boost_shrink sectors over boost_window_ms or cov600 >= boost_cov600; a press lasts until boost_latch_ms after
  //   the last such tick, also through ticks without a free run and past the episode's end (then it steers toward the
  //   last free run's direction; while S > boost_min_len): every escape press is >= boost_latch_ms. Those latch-only
  //   ticks are act ticks (esc_state 2: the applied action is not the policy's).
  // Priority: ESCAPE (act) > wall margin > EDGE band > DECODE-filtered policy; the safety shield, when on, vets the result.
  // FAST changes only when decisions happen, not what they are.
  const DECODE_DEFAULTS = { on_thr: 0.55, off_thr: 0.45, latch_ms: 500, margin: 0.25, max_hold_ms: 0 };
  const EDGE_DEFAULTS = { min_len: 3000, wall_min_len: null, wall_px: 300, wall_turns: 2, band_in: 1500, band_out: 3000,
    target: 2250, gain: 1500, max_tilt: 1, head_r: 600, food_mass: 60, calm_on_ms: 300, duty_cap: 0.6, duty_release: 0.5, duty_window_ms: 30000 };
  const ESCAPE_DEFAULTS = { min_len: 500, on600: 0.6, on1200: 0.85, on_gap: 0.15, off600: 0.4, off1200: 0.7, max_ms: 6000,
    refractory_ms: 2000, first_r: 1200, wall_occ: 1, head_r: 400, head_span: 2, min_run: 1, boost_shrink: 2, boost_window_ms: 1000,
    boost_cov600: 0.75, boost_min_len: 300, boost_latch_ms: 500 };
  const FAST_DEFAULTS = { tick_ms: 25, anchor_ms: 0 };
  const FAST_MIN_MS = 1, FAST_SEED_XOR = 0x2545f491; // shortest FAST clock (browsers floor repeating timers at ~4 ms); FAST stream seed = seed ^ FAST_SEED_XOR
  const FAST_GAP_MS = 5; // tickFast skips a call this close (ms) to the previous decision (see tickFast)
  const FAR_SC = OBS_V1 + 6 * FAR_K; // far-block scalars: +0/1/2 cov600/1200/2400, +3/4 gap1200/2400 (= sim.py layout)
  const B_HEAD = 2 * K, B_FN = 5 * K, B_WALL = 7 * K; // v1 blocks used here (buildObs HEAD / FN / WALL)
  const EP_MAX = 200; // episodes kept per life: the most recent ones (older ones only counted: lifeReport escape.dropped*)
  const DT_BINS = 1000, MS_BINS = 1000; // tick interval histogram: 1 ms bins; tick cost: 0.1 ms bins (last = overflow)

  function mulberry32(a) {
    return () => {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // policy.json cfg -> factor config, or null when cfg has none of factorial / decode / edge / escape / fast
  function factorConfig(cfg) {
    if (!cfg) return null;
    const fac = cfg.factorial && typeof cfg.factorial === 'object' ? cfg.factorial : null;
    if (!fac && !cfg.decode && !cfg.edge && !cfg.escape && !cfg.fast) return null;
    const prob = (k, block) => {
      const v = fac ? fac[k] : undefined;
      return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : block ? 1 : 0;
    };
    const params = (block, defs) => {
      const c = block && typeof block === 'object' ? block : {}, o = {};
      for (const k in defs) o[k] = Number.isFinite(c[k]) ? c[k] : defs[k];
      return o;
    };
    const edge = params(cfg.edge, EDGE_DEFAULTS);
    if (!Number.isFinite(edge.wall_min_len)) edge.wall_min_len = edge.min_len;
    const escOn = !!(fac && Number.isFinite(fac.escape_act)) || !!cfg.escape;
    const fastIn = !!(fac && Number.isFinite(fac.fast)) || !!cfg.fast; // FAST part of the design (else pFast null)
    const fast = params(cfg.fast, FAST_DEFAULTS);
    fast.tick_ms = Math.min(TICK_MS, Math.max(FAST_MIN_MS, fast.tick_ms));
    fast.anchor_ms = Math.min(1000, Math.max(0, fast.anchor_ms));
    return { pDecode: prob('decode', cfg.decode), pEdge: prob('edge', cfg.edge), pEscAct: escOn ? prob('escape_act', cfg.escape) : null,
      pFast: fastIn ? prob('fast', cfg.fast) : null, seed: fac && Number.isFinite(fac.seed) ? fac.seed : null,
      decode: params(cfg.decode, DECODE_DEFAULTS), edge, escape: params(cfg.escape, ESCAPE_DEFAULTS), fast };
  }

  // FAST draw of a life (0/1): from fastRand, nothing drawn when FAST is not in the design or p is 0 or 1
  function drawFast(fx) {
    const p = fx.pFast;
    if (p === null || !(p > 0)) return 0;
    return p >= 1 || fastRand() < p ? 1 : 0;
  }

  // the FAST clock: a tickFast timer at the loaded policy's fast.tick_ms while it can draw FAST, else none
  function syncFastClock() {
    const fx = policy ? policy.fx : null;
    const ms = fx && fx.pFast > 0 ? fx.fast.tick_ms : 0;
    if (ms === fastTimerMs) return;
    if (fastTimer) clearInterval(fastTimer);
    fastTimer = ms ? setInterval(tickFast, ms) : 0;
    fastTimerMs = ms;
  }

  // per-life state (also the tick-interval stats, kept for every life); created at life start. fast / tickMs: the
  // life's decision clock (TICK_MS unless FAST); recT: time of the last decision kept in history (FAST lives)
  function newLife(now) {
    const fx = policy ? policy.fx : null;
    const L = { t0: now, end: 0, fx, decode: 0, edge: 0, fast: 0, tickMs: TICK_MS, anchorMs: 0, anc: null, recT: -Infinity, escOn: false, pAct: null, n: 0, lastT: 0,
      dtHist: new Uint32Array(DT_BINS + 1), msHist: new Uint32Array(MS_BINS + 1),
      decPrev: -1, decSince: now, boostOn: false, boostSince: 0,
      ep: null, eps: [], epDropped: 0, dropT0: [[], []], escEnd: -Infinity, gapT: [], gapV: [], escBoostUntil: 0,
      escPress: false, escPressAct: 0, escAbs: 0,
      dq: null, dutyCapped: false, dutyMax: 0, calmSince: -1,
      c: { dec: 0, band: 0, bandChg: 0, capped: 0, elig: 0, calm: 0, big: 0, zIn: 0, zBand: 0, zOut: 0, wall: 0, escAct: 0, escNoDir: 0, escShadow: 0, escTail: 0 } };
    if (fx) {
      L.decode = fxRand() < fx.pDecode && settings.greedy ? 1 : 0;
      L.edge = fxRand() < fx.pEdge ? 1 : 0;
      L.escOn = fx.pEscAct !== null;
      L.pAct = fx.pEscAct;
      L.fast = drawFast(fx);
      if (L.fast) { L.tickMs = fx.fast.tick_ms; L.anchorMs = fx.fast.anchor_ms; }
      if (L.edge) { // band duty window entries: one per decision (2048 = 102 s at 50 ms; a FAST life sizes it by its clock)
        const cap = L.fast ? Math.min(1 << 16, Math.max(2048, Math.ceil((1.5 * fx.edge.duty_window_ms) / L.tickMs))) : 2048;
        L.dq = { t: new Float64Array(cap), w: new Float64Array(cap), on: new Uint8Array(cap), h: 0, n: 0, sumOn: 0 };
      }
    }
    return L;
  }

  // rolling override-time window (EDGE band duty): push this tick (weight w ms, on = override in force), drop entries
  // older than win ms; duty = override time in the window / win
  function dutyPush(q, t, w, on, win) {
    const cap = q.t.length;
    while (q.n > 0 && (q.t[q.h] < t - win || q.n === cap)) {
      if (q.on[q.h]) q.sumOn -= q.w[q.h];
      q.h = (q.h + 1) % cap; q.n--;
    }
    if (q.n === 0) q.sumOn = 0; // no float drift once the window empties
    const i = (q.h + q.n) % cap;
    q.t[i] = t; q.w[i] = w; q.on[i] = on ? 1 : 0; q.n++;
    if (on) q.sumOn += w;
  }
  function dutyOf(q, t, win) { // share of the last win ms with the override in force (entries older than win dropped)
    const cap = q.t.length;
    while (q.n > 0 && q.t[q.h] < t - win) {
      if (q.on[q.h]) q.sumOn -= q.w[q.h];
      q.h = (q.h + 1) % cap; q.n--;
    }
    return q.n ? Math.max(0, q.sumOn) / win : 0;
  }

  function nearestFixed(rel) { // index of the fixed offset closest to heading offset rel
    let best = 0, bd = Infinity;
    for (let a = 0; a < policy.offsets.length; a++) {
      const d = Math.abs(wrapA(policy.offsets[a] - rel));
      if (d < bd) { bd = d; best = a; }
    }
    return best;
  }

  function borderGeom(me) { // = buildObs wall geometry
    const R = typeof flux_grd === 'number' && flux_grd > 0 ? flux_grd : grd * 0.98;
    const px = me.xx - grd, py = me.yy - grd, r = Math.sqrt(px * px + py * py);
    return { R, px, py, r, dW: R - r };
  }
  function turnRadius(me) { // px, at the current size and speed (sim.step kinematics)
    const sc = me.sc, sp = Number.isFinite(me.sp) && me.sp > 0 ? me.sp : 5.39 + 0.4 * sc;
    const scang = 0.13 + 0.87 * Math.pow((7 - sc) / 6, 2);
    return (sp * SPEED_MUL) / (TURN_MUL * scang * Math.min(sp / 4.8, 1));
  }
  const outward = (g, ang, off) => g.r > 0 && Math.cos(ang + off) * g.px + Math.sin(ang + off) * g.py > 0;

  function bandIdx(me, g, P) { // EDGE band: fixed offset closest to tangential travel tilted toward dW = target
    if (!(g.r > 1)) return 0;
    const ux = g.px / g.r, uy = g.py / g.r; // outward radial unit
    const sense = ux * Math.sin(me.ang) - uy * Math.cos(me.ang) >= 0 ? 1 : -1; // current rotation sense
    const c = Math.max(-P.max_tilt, Math.min(P.max_tilt, (g.dW - P.target) / P.gain));
    const dx = -uy * sense + c * ux, dy = ux * sense + c * uy;
    return nearestFixed(wrapA(Math.atan2(dy, dx) - me.ang));
  }

  // ESCAPE direction (see RUNTIME FACTORS): { rel (heading offset of the run centre), r, len } or null
  function escapeDir(f, ring, P) {
    const headThr = 1 - P.head_r / R_FAR, span = Math.max(0, Math.round(P.head_span));
    const free = new Uint8Array(K);
    for (const ri of P.first_r === 600 ? [0, 1] : [1, 0]) {
      const occ = ri === 0 ? ring.occ600 : ring.occ1200;
      if (!occ) continue;
      const wallThr = 1 - RING_R[ri] / R_FAR; // WALL block = clamp(1 - t / R_FAR): border ray t < r
      let first = -1;
      for (let s = 0; s < K; s++) {
        free[s] = occ[s] || (P.wall_occ && f[B_WALL + s] > wallThr) ? 0 : 1;
        if (!free[s] && first < 0) first = s;
      }
      if (first < 0) return { rel: 0, r: RING_R[ri], len: K };
      let best = null, run = 0;
      for (let i = 1; i <= K; i++) { // once round from the first occupied sector: every free run ends at an occupied one
        const s = (first + i) % K;
        if (free[s]) { run++; continue; }
        if (run >= P.min_run) {
          const c = first + i - run + (run - 1) / 2; // run centre (sector units, may be x.5)
          const rel = wrapA((c * TAU) / K);
          let blocked = false; // heads in sectors floor(c) - span .. ceil(c) + span (symmetric for an even-width run)
          for (let j = Math.floor(c) - span, j1 = Math.ceil(c) + span; j <= j1 && !blocked; j++) blocked = f[B_HEAD + (((j % K) + K) % K)] > headThr;
          if (!blocked && (!best || run > best.len || (run === best.len && Math.abs(rel) < Math.abs(best.rel)))) best = { rel, r: RING_R[ri], len: run };
        }
        run = 0;
      }
      if (best) return best;
    }
    return null;
  }

  function endEpisode(L, now, why) {
    const e = L.ep;
    e.tEnd = now; e.why = why;
    L.eps.push(e);
    if (L.eps.length > EP_MAX) { // keep the most recent EP_MAX (those near the death); the oldest is only counted, by arm
      const o = L.eps.shift();
      L.epDropped++;
      L.dropT0[o.act ? 1 : 0].push(o.t0);
    }
    L.ep = null;
    L.escEnd = now;
  }

  // One tick of the factors: (steer, boost) = the policy's greedy / sampled choice -> the choice to apply (before the
  // shield) and per-tick flags dec (0/1), edge (0 / 1 band / 2 wall margin), esc (0 none / 1 shadow / 2 act, escape
  // steering applied: toward a free run, or a press's latch held toward the last one / 3 act, no free run and no press:
  // policy kept), escOff (the escape steering offset, for the agreement log) or null.
  function factorStep(L, me, f, S, logits, pBoost, steer, boost, now, dt) {
    const fx = L.fx, out = { steer, boost, dec: 0, edge: 0, esc: 0, escOff: null };
    if (L.decode && settings.greedy) {
      const P = fx.decode, p = L.decPrev;
      let s = steer;
      if (p >= 0 && p < logits.length && p !== steer && !(logits[steer] - logits[p] > P.margin) && !(P.max_hold_ms > 0 && now - L.decSince >= P.max_hold_ms)) s = p;
      if (s !== p) L.decSince = now;
      if (L.boostOn) { if (now - L.boostSince >= P.latch_ms && pBoost < P.off_thr) L.boostOn = false; }
      else if (pBoost > P.on_thr) { L.boostOn = true; L.boostSince = now; }
      out.dec = s !== steer || L.boostOn !== boost ? 1 : 0;
      out.steer = s; out.boost = L.boostOn;
      L.decPrev = s;
    }
    let escSteer = -1, escBoost = false;
    if (L.escOn) {
      const P = fx.escape, cov600 = f[FAR_SC], cov1200 = f[FAR_SC + 1], gap = f[FAR_SC + 3], gs = Math.round(gap * K);
      L.gapT.push(now); L.gapV.push(gs);
      while (L.gapT[0] < now - P.boost_window_ms) { L.gapT.shift(); L.gapV.shift(); }
      if (L.ep) {
        const clear = cov600 < P.off600 && cov1200 < P.off1200;
        if (clear || now - L.ep.t0 >= P.max_ms) endEpisode(L, now, clear ? 'clear' : 'timeout');
      }
      if (!L.ep && S >= P.min_len && now - L.escEnd >= P.refractory_ms && (cov600 >= P.on600 || (cov1200 >= P.on1200 && gap <= P.on_gap))) {
        L.ep = { t0: now, act: fxRand() < L.pAct ? 1 : 0, trig: cov600 >= P.on600 ? 600 : 1200, S0: S, minGap: gap, max600: cov600,
          max1200: cov1200, n: 0, nDir: 0, nBoost: 0, nHold: 0, nAgree: 0, tEnd: 0, why: '' };
        L.escBoostUntil = 0; L.escPress = false;
      }
      const e = L.ep;
      if (e) {
        e.n++;
        if (gap < e.minGap) e.minGap = gap;
        if (cov600 > e.max600) e.max600 = cov600;
        if (cov1200 > e.max1200) e.max1200 = cov1200;
        const d = escapeDir(f, ringOut, P);
        let gmax = gs;
        for (const v of L.gapV) if (v > gmax) gmax = v;
        // a (would-be, in shadow) press starts / is extended only with a free run to steer to; once on it lasts until
        // escBoostUntil even when the free run drops out for a while (or the episode ends: the tail below)
        if (d && S > P.boost_min_len && (gmax - gs >= P.boost_shrink || cov600 >= P.boost_cov600)) L.escBoostUntil = now + P.boost_latch_ms;
        escBoost = L.escPress = S > P.boost_min_len && now < L.escBoostUntil;
        L.escPressAct = e.act;
        if (d) { e.nDir++; escSteer = nearestFixed(d.rel); L.escAbs = me.ang + d.rel; }
        else if (escBoost) { e.nHold++; escSteer = nearestFixed(wrapA(L.escAbs - me.ang)); } // press on, no free run: hold its direction
        if (escSteer >= 0) out.escOff = policy.offsets[escSteer];
        if (escBoost) e.nBoost++;
        out.esc = e.act ? (escSteer >= 0 ? 2 : 3) : 1;
      } else if (L.escPress) { // the episode ended during a press: an act press runs out its latch toward the last free run
        L.escPress = S > P.boost_min_len && now < L.escBoostUntil;
        if (L.escPress && L.escPressAct) { escSteer = nearestFixed(wrapA(L.escAbs - me.ang)); escBoost = true; out.esc = 2; L.c.escTail++; }
      }
    }
    // EDGE zone / eligibility / calm shares in every factor life (EDGE-off lives give the control arm's baseline: time
    // near the wall, in the band, inside); the overrides need L.edge. Calm also needs no ESCAPE episode or press tail.
    let g = null, calmNow = false;
    if (S >= fx.edge.min_len) {
      const P = fx.edge;
      g = borderGeom(me);
      L.c.big++;
      if (g.dW < P.band_in) L.c.zIn++; else if (g.dW > P.band_out) L.c.zOut++; else L.c.zBand++;
      if (g.dW > P.band_out || g.dW < P.band_in) {
        L.c.elig++;
        let food = 0, head = 0;
        for (let s = 0; s < K; s++) { food += 5 * Math.expm1(f[B_FN + s]); if (f[B_HEAD + s] > head) head = f[B_HEAD + s]; }
        if (!L.ep && out.esc !== 2 && head <= 1 - P.head_r / R_FAR && food <= P.food_mass) { L.c.calm++; calmNow = true; }
      }
    }
    if (!calmNow) L.calmSince = -1;
    else if (L.calmSince < 0) L.calmSince = now;
    if (L.edge) {
      const P = fx.edge;
      let inForce = false;
      if (calmNow && now - L.calmSince >= P.calm_on_ms) {
        const duty = dutyOf(L.dq, now, P.duty_window_ms);
        if (L.dutyCapped ? duty > P.duty_release : duty >= P.duty_cap) { L.dutyCapped = true; L.c.capped++; }
        else {
          L.dutyCapped = false;
          const b = bandIdx(me, g, P);
          if (b !== out.steer) L.c.bandChg++;
          out.steer = b; out.edge = 1; inForce = true; L.c.band++;
        }
      }
      dutyPush(L.dq, now, dt, inForce, P.duty_window_ms);
      const duty = L.dq.sumOn / P.duty_window_ms;
      if (duty > L.dutyMax) L.dutyMax = duty;
      if (out.esc !== 2 && S >= P.wall_min_len) {
        if (!g) g = borderGeom(me);
        if (g.dW < Math.max(P.wall_px, P.wall_turns * turnRadius(me)) && outward(g, me.ang, steerOffset(out.steer, me).off)) {
          let best = -1;
          for (let a = 0; a < policy.offsets.length; a++) if (!outward(g, me.ang, policy.offsets[a]) && (best < 0 || logits[a] > logits[best])) best = a;
          out.steer = best < 0 ? 0 : best; out.edge = 2; L.c.wall++;
        }
      }
    }
    if (out.esc === 2) { out.steer = escSteer; if (escBoost) out.boost = true; L.c.escAct++; }
    else if (out.esc === 3) L.c.escNoDir++;
    else if (out.esc === 1) L.c.escShadow++;
    if (out.dec) L.c.dec++;
    return out;
  }

  // HUD line: the life's factors joined by '+' ("fx D+E+F", "fx D", "fx F", ...; "fx -" when none: D = DECODE, E = EDGE,
  // F = FAST), then the ESCAPE state (episode in progress: act / shadow and its age, else the number of episodes so far)
  // and the EDGE band's override share over the last duty window
  function factorHud(L) {
    let s = `fx ${[L.decode ? 'D' : '', L.edge ? 'E' : '', L.fast ? 'F' : ''].filter(Boolean).join('+') || '-'}`;
    if (L.escOn) {
      const now = performance.now();
      s += L.ep ? `  ESC ${L.ep.act ? 'act' : 'shadow'} ${((now - L.ep.t0) / 1000).toFixed(1)}s` : `  esc ${L.eps.length + L.epDropped}`;
    }
    if (L.edge && L.dq) s += `  band ${Math.round((100 * L.dq.sumOn) / L.fx.edge.duty_window_ms)}%${L.dutyCapped ? ' cap' : ''}`;
    return s;
  }

  // percentile of a histogram (bin width w), null when empty
  function histPct(h, q, w) {
    let n = 0;
    for (let i = 0; i < h.length; i++) n += h[i];
    if (!n) return null;
    const k = q * (n - 1);
    for (let i = 0, c = 0; i < h.length; i++) { c += h[i]; if (c > k) return +(i * w).toFixed(3); }
    return +((h.length - 1) * w).toFixed(3);
  }

  function episodeOut(L, e, now) {
    const end = e.tEnd || now;
    const died = L.end ? L.end - e.t0 <= 60000 : now - e.t0 > 60000 ? false : null; // null: alive, < 60 s ago
    const r = (v, d) => +v.toFixed(d);
    return { age: r((e.t0 - L.t0) / 1000, 2), act: e.act, trig: e.trig, S: Math.round(e.S0), dur: r((end - e.t0) / 1000, 2),
      end: e.why || 'open', min_gap: r(e.minGap, 4), max_cov600: r(e.max600, 4), max_cov1200: r(e.max1200, 4), n: e.n,
      dir: r(e.nDir / Math.max(1, e.n), 3), boost: r(e.nBoost / Math.max(1, e.n), 3), hold: r(e.nHold / Math.max(1, e.n), 3),
      agree: r(e.nAgree / Math.max(1, e.n), 3), died_within_60s: died };
  }

  // the factor part of history() (life = the current life, or the one that just ended until the next one starts)
  function lifeReport() {
    const L = life;
    if (!L) return { factors: null, escape: null, episodes: [], duty: null, tick_dt: null, tick_cost_ms: null, life_t0: null, life_end: null };
    const now = L.end || performance.now(), n = Math.max(1, L.n), c = L.c, r = (v) => +v.toFixed(4);
    const tick_dt = { p50: histPct(L.dtHist, 0.5, 1), p90: histPct(L.dtHist, 0.9, 1), n: L.n };
    const tick_cost_ms = { p50: histPct(L.msHist, 0.5, 0.1), p90: histPct(L.msHist, 0.9, 0.1) };
    const base = { tick_dt, tick_cost_ms, life_t0: L.t0, life_end: L.end || null };
    if (!L.fx) return { factors: null, escape: null, episodes: [], duty: null, ...base };
    const eps = L.eps.map((e) => episodeOut(L, e, now));
    if (L.ep) eps.push(episodeOut(L, L.ep, now));
    const big = Math.max(1, c.big);
    const factors = { decode: L.decode, edge: L.edge };
    if (L.fx.pFast !== null) factors.fast = L.fast; // only when FAST is part of the policy's design
    // dropped (oldest) episodes by arm, and how many of them the life ended within 60 s of (null while alive)
    const d60 = (ts) => (L.end ? ts.filter((t) => L.end - t <= 60000).length : null);
    return {
      factors,
      // episodes / act: every episode of the life (kept + dropped); dropped_act: dropped act episodes (the rest shadow);
      // dropped_d60(_act): dropped ones the life ended within 60 s of (0 unless > EP_MAX episodes within 60 s)
      escape: L.escOn ? { p_act: L.pAct, episodes: eps.length + L.epDropped, act: eps.filter((e) => e.act).length + L.dropT0[1].length,
        dropped: L.epDropped, dropped_act: L.dropT0[1].length, dropped_d60: L.end ? d60(L.dropT0[0]) + d60(L.dropT0[1]) : null,
        dropped_d60_act: d60(L.dropT0[1]) } : null,
      episodes: eps,
      // shares of this life's ticks (n = decisions: tick_ms apart in a FAST life) with each override in force (esc_act
      // includes esc_tail: an escape press running out its latch after its episode ended); the edge_* zone / elig / calm
      // shares are of the ticks at S >= min_len (edge_ticks) and are counted in every factor life, EDGE on or off
      duty: { n: L.n, dec: r(c.dec / n), edge_band: r(c.band / n), edge_band_changed: r(c.bandChg / n), edge_capped: r(c.capped / n),
        edge_wall: r(c.wall / n), esc_act: r(c.escAct / n), esc_tail: r(c.escTail / n), esc_nodir: r(c.escNoDir / n), esc_shadow: r(c.escShadow / n),
        edge_band_max30: L.edge ? r(L.dutyMax) : null, edge_ticks: c.big,
        edge_zone: c.big ? { near_wall: r(c.zIn / big), band: r(c.zBand / big), interior: r(c.zOut / big) } : null,
        edge_elig: r(c.elig / big), edge_calm: r(c.calm / big) },
      ...base };
  }

  // ---------- control loop ----------
  function botActive() {
    return policy && typeof playing !== 'undefined' && playing && window.slither && !slither.dead;
  }

  // One decision of the current life L at time t0: observation, policy, action choice, runtime factors, shield; steers,
  // boosts, records (history) and updates the HUD state. The 50 ms clock (tick) calls it, in a FAST life tickFast.
  function decide(L, t0) {
    const dt = L.lastT ? t0 - L.lastT : L.tickMs; // interval since the previous decision of this life
    if (L.lastT) L.dtHist[Math.min(DT_BINS, Math.max(0, Math.round(dt)))]++;
    L.lastT = t0;
    L.n++;
    const { f, S } = buildObs(slither, undefined, undefined, L.escOn ? ringOut : undefined); // full v2 observation (recorded in hist)
    const out = forward(policy.obsDim < f.length ? f.subarray(0, policy.obsDim) : f); // the policy reads obs[0:obs_dim]
    const steerLogits = Array.from(out.subarray(0, policy.nSteer));
    const boostLogits = [out[policy.nSteer], out[policy.nSteer + 1]];
    let steer = settings.greedy ? steerLogits.indexOf(Math.max(...steerLogits)) : sample(steerLogits);
    const pBoost = 1 / (1 + Math.exp(boostLogits[0] - boostLogits[1]));
    let boost = settings.greedy ? pBoost > boostThreshold() : sample(boostLogits) === 1;
    let fl = null; // runtime factors (null without a factor cfg: then the choice below is exactly the policy's)
    if (L.fx) {
      fl = factorStep(L, slither, f, S, steerLogits, pBoost, steer, boost, t0, Math.min(Math.max(dt, 0), 250));
      steer = fl.steer; boost = fl.boost;
    }
    const shield = activeShield();
    let off, macro, sh = 0;
    if (shield) { // may veto the policy's choice; the applied (steer, boost) is what gets steered and recorded
      const r = shieldEval(slither, softmax(steerLogits), steer, boost ? 1 : 0, shield);
      ({ steer, off, macro } = r);
      boost = r.boost === 1;
      sh = r.overridden ? 1 : 0;
    } else {
      ({ off, macro } = steerOffset(steer, slither));
    }
    if (fl) {
      if (sh && L.decode && !fl.edge && fl.esc !== 2) L.decPrev = steer; // DECODE: an unsafe kept index is dropped
      if (L.ep && fl.escOff !== null && Math.abs(wrapA(off - fl.escOff)) < 0.35) L.ep.nAgree++; // applied ~ escape heading
    }
    let tgt = slither.ang + off;
    if (L.anchorMs > 0) { // FAST anchor: the same fixed index within anchor_ms keeps its absolute target (50 ms turn semantics)
      if (macro === null && L.anc && L.anc.steer === steer && t0 - L.anc.t < L.anchorMs) tgt = L.anc.tgt;
      else L.anc = macro === null ? { steer, t: t0, tgt } : null;
    }
    xm = Math.cos(tgt) * 300;
    ym = Math.sin(tgt) * 300;
    setAcceleration(boost ? 1 : 0);
    prevOff = off; // the realized offset (macro or fixed), like the sim's prev_off
    best = Math.max(best, S);
    lifeBest = Math.max(lifeBest, S);
    if (!L.fast || t0 - L.recT >= TICK_MS - L.tickMs / 2) { // a FAST life keeps one decision per ~TICK_MS (see HIST)
      L.recT = t0;
      hist.push({ f, steer, off, boost: boost ? 1 : 0, S, t: performance.now(), sh, dec: fl ? fl.dec : 0, edge: fl ? fl.edge : 0, esc: fl ? fl.esc : 0 });
      if (!L.fast) { if (hist.length > HIST) hist.shift(); }
      else while (hist.length > 2 * HIST || (hist.length > 1 && hist[hist.length - 1].t - hist[0].t > HIST_SPAN_MS)) hist.shift();
    }
    const ms = performance.now() - t0;
    L.msHist[Math.min(MS_BINS, Math.max(0, Math.round(ms * 10)))]++;
    last = { steer: off, macro, boost, pBoost, ms, S };
    // death-scene recorder (testers only, see DEATH-SCENE RECORDER): after the decision and outside its timing
    if (window.__slitherRL_rec) {
      if (t0 >= sceneNext) { try { sceneRecord(t0, off, boost); } catch (e) { sceneNext = t0 + SCENE_DT; } }
      else if (t0 >= sceneTailNext) { try { sceneTailRecord(t0, off, boost); } catch (e) { sceneTailNext = t0 + SCENE_TAIL_MS; } }
    }
  }

  function tick() { // the 50 ms clock: life start / end, and the decisions of a life that is not FAST
    try {
      if (botActive()) {
        const t0 = performance.now();
        if (!wasActive) { hist = []; lifeBest = 0; life = newLife(t0); sceneStart(t0); }
        wasActive = true;
        deadSince = 0;
        // a FAST life's decisions after its first one come from the FAST clock (if it is gone - a policy without FAST
        // was loaded mid-life - this clock decides again)
        if (life.fast && life.n > 0 && fastTimer) return;
        decide(life, t0);
      } else {
        if (wasActive) { // the life just ended: count it in the run stats
          recordRun(Math.floor(lifeBest));
          lifeBest = 0;
          if (life) { // close the factor log of the life (history() reports it until the next life starts)
            life.end = performance.now();
            if (life.ep) endEpisode(life, life.end, 'death');
          }
          sceneEnd(life ? life.end : performance.now()); // the death scene (if recorded) waits for takeScene()
        }
        wasActive = false;
        if (settings.autoRespawn && policy && typeof playing !== 'undefined' && !playing) {
          if (!deadSince) deadSince = performance.now();
          if (performance.now() - deadSince > 2500 && window.play_btn && !play_btn.disabled && typeof want_play !== 'undefined' && !want_play) {
            deadSince = 0;
            prevOff = 0;
            play_btn.elem.onclick();
          }
        }
      }
    } catch (e) {
      console.warn('[slither-rl] tick error', e);
    }
  }
  setInterval(tick, TICK_MS);

  // The FAST clock (a timer at tick_ms, only while the loaded policy can draw FAST: syncFastClock): the decisions of a
  // FAST life after its first. A call < min(0.6 tick_ms, FAST_GAP_MS) after the previous decision is skipped: the
  // worker's tickFast right after its tick() (same message, ~0 ms), or the timer firing within 5 ms of the 50 ms
  // clock's first decision. The gap is small on purpose: Chrome keeps setInterval on its grid, so a late callback is
  // followed by an early one (< 15 ms at tick_ms 25), which must still decide. In a hidden tab the 1 Hz throttled timer
  // may land > 5 ms from a worker decision: at most ~1 extra decision per second.
  function tickFast() {
    try {
      const L = life;
      if (!L || !L.fast || !wasActive || !botActive()) return;
      const t0 = performance.now();
      if (L.lastT && t0 - L.lastT < Math.min(0.6 * L.tickMs, FAST_GAP_MS)) return;
      decide(L, t0);
    } catch (e) {
      console.warn('[slither-rl] tick error', e);
    }
  }

  // Background tabs: Chrome pauses requestAnimationFrame (slither's whole game loop, which also sends our
  // steering to the server) and throttles timers to ~1/s. While the tab is hidden, a worker clock (not
  // throttled the same way) drives the game loop and the bot instead.
  (() => {
    const realRaf = window.requestAnimationFrame.bind(window);
    let rafPending = 0;
    // de-duplicate the game's raf(oef) scheduling so manual oef() calls can't stack extra loops
    window.raf = (cb) => {
      if (rafPending) return;
      rafPending = realRaf((t) => { rafPending = 0; cb(t); });
    };
    try {
      const src = 'setInterval(() => postMessage(0), 20);';
      const w = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
      let n = 0, lastTick = 0;
      w.onmessage = () => {
        if (!document.hidden) return;
        try { if (typeof oef === 'function') oef(); } catch (e) {}
        const now = performance.now();
        if (now - lastTick >= TICK_MS) { lastTick = now; tick(); }
        if (fastTimer) tickFast(); // a FAST life: at most one decision per worker message
        n++;
      };
    } catch (e) {
      console.warn('[slither-rl] background driver unavailable', e);
    }
  })();

  // While the bot drives, keep the mouse from fighting it.
  for (const type of ['mousemove', 'mousedown', 'mouseup', 'touchmove', 'touchstart']) {
    window.addEventListener(type, (e) => { if (botActive()) e.stopImmediatePropagation(); }, true);
  }

  // ---------- HUD ----------
  const hud = document.createElement('div');
  hud.style.cssText = 'position:fixed;left:12px;top:12px;z-index:2147483647;font:12px/1.4 ui-monospace,Menlo,monospace;' +
    'color:#d8ffe0;background:rgba(10,14,22,.72);padding:6px 9px;border-radius:8px;pointer-events:none;white-space:pre';
  document.documentElement.appendChild(hud);
  setInterval(() => {
    hud.style.display = settings.hud ? 'block' : 'none';
    if (!settings.hud) return;
    const st = !policy ? 'loading policy…' : 'ON';
    let s = `RL bot: ${st}`;
    if (policy) s += `  ${policy.name || 'ckpt ' + policy.update}${policy.ext ? '  ext ' + policy.ext : ''}`;
    if (policy && policy.nSteer > policy.offsets.length) s += '  +encircle';
    if (policy && policy.obsDim > OBS_V1) s += '  +far';
    const shield = activeShield();
    if (shield) s += `  +shield ${shield.horizon}s`;
    let shPct = '';
    if (shield && hist.length) { // share of this life's recorded ticks (last <= 15 s) the shield overrode
      let n = 0;
      for (const h of hist) n += h.sh;
      shPct = `  shield ${Math.round((100 * n) / hist.length)}%`;
    }
    if (botActive()) s += `\nlen ${Math.floor(last.S || 0)}  best ${Math.floor(best)}${shPct}\nsteer ${last.steer >= 0 ? '+' : ''}${last.steer.toFixed(2)}${last.macro === 'encircle' ? ' ENC' : ''}  ${last.boost ? 'BOOST' : 'boost'} ${((last.pBoost || 0) * 100).toFixed(0)}%  ${last.ms.toFixed(1)}ms`;
    if (botActive() && life && life.fx) s += '\n' + factorHud(life); // this life's factor combo (D = DECODE, E = EDGE) and ESCAPE state
    if (policy) {
      const r = loadStats()[modelKey()];
      if (r && r.n) s += `\nruns ${r.n}  avg ${Math.round(r.sum / r.n)}  top ${Math.floor(r.top)}`;
    }
    hud.textContent = s;
  }, 200);

  // ---------- messages from loader.js (isolated world) ----------
  window.addEventListener('message', (e) => {
    if (e.source !== window || !e.data || e.data.source !== 'slither-rl-ext') return;
    if (e.data.type === 'policy') loadPolicy(e.data.policy);
    if (e.data.type === 'settings') {
      settings = { ...settings, ...e.data.settings };
      maybeResetStats(settings.statsReset);
    }
  });
  const EXT_VERSION = '0.1.17';

  // ---------- opponent recorder ----------
  // Testers only: off unless window.__slitherRL_rec is set (real_eval.py sets it). Memory only; the tester drains it with
  // takeOpp() and saves runs/opp_rec/*.npz, used to behaviour-clone real players as human-like simulator opponents.
  // Every tick (50 ms = one sim step) it tracks each live snake's steering offset and boost state; every 2nd tick, for
  // the 4 nearest real players within 700 px of our head, it stores the observation from THEIR point of view, built the
  // way sim.py builds it for that snake, plus what they chose:
  //  - action: o.wang is the server's wanted heading for every snake (the player's mouse direction), i.e. the sim's
  //    ang + ACT_OFFSETS[steer]; o.ang is only the turn-rate-limited current heading. Steer label = wrap(wang - ang).
  //  - obs SC+4 (last boost command): o.md is only set for OUR snake, so for opponents it is inferred from o.sp
  //    (server speed in 1/18 steps: rises / stays above normal 5.39 + 0.4*sc while boosting, falls when released).
  //  - obs SC+8/9 (previous steering): the snake's wrap(wang - ang) one tick earlier, snapped to the nearest
  //    ACT_OFFSETS bin, like the sim's prev_off. A snake is only recorded once it has a fresh previous tick.
  //  - state is kept per snake OBJECT: the client makes a new object when a snake (re)enters view or an id is reused
  //    after a death, so nothing carries over between lives; aux uid tells lives apart (unique within session).
  //  - obs rows are the full v2 observation (dim OBS_V2 = 401: v1 + far block, its window around THEIR head); the client
  //    only knows our own 7x7-sector window, so the part of their window beyond ours (they are < 700 px away) is empty.
  //    aux win_off = max(|their map-sector column - ours|, |row - ours|): 0 = their window is exactly what we know.
  const REC_FMT = 'opp-v2';
  const REC_OFFSETS = SIM_OFFSETS; // = sim.py ACT_OFFSETS
  const REC_R = 700, REC_N = 4, REC_CAP = 4000, REC_MAX_GAP = 150; // px, snakes per sample, rows kept, max ms between ticks
  const REC_AUX = ['uid', 'boost', 'prev_off_raw', 'prev_off_bin', 'prev_dt_ms', 'dist', 'sp_prev', 'fsp', 'off', 'known_r', 'win_off'];
  const REC_SESSION = Math.floor(Math.random() * 2147483647);
  function snapOff(off) {
    let best = 0, bd = Infinity;
    for (const a of REC_OFFSETS) { const d = Math.abs(wrapA(off - a)); if (d < bd) { bd = d; best = a; } }
    return best;
  }
  let rec = [], recTick = 0, recUid = 0, recDropped = 0, recLive = false;
  let recState = new WeakMap();
  function recordOpponents() {
    if (!window.__slitherRL_rec) return;
    const me = window.slither;
    if (!me || me.dead || typeof playing === 'undefined' || !playing || (typeof lagging !== 'undefined' && lagging)) {
      if (recLive) { recState = new WeakMap(); recLive = false; } // no fresh server data: never bridge the gap
      return;
    }
    recLive = true;
    const now = performance.now(), doRec = ++recTick % 2 === 0, near = [];
    for (const o of slithers) {
      if (o === me || o.dead || !Number.isFinite(o.ang) || !Number.isFinite(o.wang) || !Number.isFinite(o.sp)) continue;
      const fsp = 5.39 + 0.4 * o.sc;
      const off = wrapA(o.wang - o.ang);
      let st = recState.get(o);
      if (!st) { st = { uid: ++recUid, t: 0, off: 0, sp: o.sp, trend: 0 }; recState.set(o, st); }
      if (Math.abs(o.sp - st.sp) > 0.04) st.trend = Math.sign(o.sp - st.sp); // last speed change, kept between packets
      const boost = o.sp > fsp + 1 && (o.sp >= BOOST_SP - 0.5 || st.trend > 0) ? 1 : 0;
      if (doRec && st.t > 0 && now - st.t <= REC_MAX_GAP) {
        const d = Math.hypot(o.xx - me.xx, o.yy - me.yy);
        if (d < REC_R) near.push({ d, o, uid: st.uid, prevOff: st.off, prevDt: now - st.t, spPrev: st.sp, off, boost, fsp });
      }
      st.t = now; st.off = off; st.sp = o.sp;
    }
    if (!near.length) return;
    near.sort((a, b) => a.d - b.d);
    let knownR = 0; // farthest food the client knows about (from our head): how much of their 1500 px view we can see
    for (let i = 0; i < foods.length; i++) {
      const fo = foods[i];
      if (fo && !fo.eaten) knownR = Math.max(knownR, Math.hypot(fo.xx - me.xx, fo.yy - me.yy));
    }
    const cell = (v) => Math.floor((v - grd) / VIS_SECTOR); // map sector (far-block window rule)
    const mcx = cell(me.xx), mcy = cell(me.yy);
    for (const c of near.slice(0, REC_N)) {
      const o = c.o, pb = snapOff(c.prevOff);
      const winOff = Math.max(Math.abs(cell(o.xx) - mcx), Math.abs(cell(o.yy) - mcy));
      const { f } = buildObs(o, pb);
      f[9 * K + 4] = c.boost; // buildObs reads o.md, which the client only sets for our own snake
      rec.push({ t: now, id: o.id, f, ang: o.ang, wang: o.wang, sp: o.sp, sct: o.sct, fam: o.fam,
        aux: [c.uid, c.boost, c.prevOff, pb, c.prevDt, c.d, c.spPrev, c.fsp, c.off, knownR, winOff] });
    }
    if (rec.length > REC_CAP) { recDropped += rec.length - REC_CAP; rec.splice(0, rec.length - REC_CAP); }
  }
  setInterval(() => { try { recordOpponents(); } catch (e) {} }, TICK_MS);
  // Drains the buffer. obs: base64 of little-endian float32 [n, dim] (dim = OBS_V2: v1 in [0, 298), far block after);
  // meta rows [t_ms, id, ang, wang, sp, sct, fam]; aux rows as named by auxCols.
  function takeOpp() {
    const n = rec.length, D = OBS_V2, all = new Float32Array(n * D);
    rec.forEach((r, i) => all.set(r.f, i * D));
    const u8 = new Uint8Array(all.buffer);
    let bin = '';
    for (let i = 0; i < u8.length; i += 8192) bin += String.fromCharCode.apply(null, u8.subarray(i, i + 8192));
    const meta = rec.map((r) => [r.t, r.id, r.ang, r.wang, r.sp, r.sct, r.fam]);
    const aux = rec.map((r) => r.aux);
    const dropped = recDropped;
    rec = [];
    recDropped = 0;
    return { n, dim: D, obs: btoa(bin), meta, aux, auxCols: REC_AUX, fmt: REC_FMT, session: REC_SESSION, ver: EXT_VERSION, dropped };
  }

  // ---------- DEATH-SCENE RECORDER ----------
  // Testers only: off unless window.__slitherRL_rec is set (real_eval.py sets it); memory only. Without the flag the
  // bot does nothing more than one flag test per decision (and an empty-array reset per life): it steers, boosts and
  // records history() exactly as without the recorder.
  // With the flag, every SCENE_DT ms of a life (on the decision clock, right after a decision, on a 500 ms grid from the
  // life's first decision; one frame per decision at most) it stores one frame of the world around our head; the last
  // SCENE_N frames (20 s) of the life are kept. takeScene() hands them to the tester (runs/death_scenes/*.json.gz), whose
  // sim replays the scene with a candidate policy in control of our snake (paired survival benchmark).
  // Scene (format v1; the tester adds label / censored / game fields):
  //   {v: 1, label: null, policy, ext, t_end_ms, grd, flux_grd, me_id, dt_ms: 500, frames: [frame, ...] oldest first,
  //    + death: true (a kill: our snake object's .dead is set, which only the server's remove-snake message for our
  //      snake with the kill flag does) | false (the life ended without it: socket closed / kicked / quit; the client
  //      stamps dead_mtm and writes "Your final length was" on a disconnect too, so neither tells a death) | null (the
  //      life is still running), ended (the life is over), t_end_src 'dead_mtm' (deaths only: the client's death stamp
  //      dead_mtm, set by its 'v' message; timeObj.now() = performance.now() in Chrome, the frames' clock; used when it
  //      falls inside the life and <= 10 s before the end was noticed, e.g. a throttled timer) | 'tick' (when the 50 ms
  //      clock noticed the end; <= ~50 ms late, also when the kill arrived before the 'v' stamp) | 'now' (life still
  //      running: the time of the call), life_t0_ms (performance.now() ms of the life's first decision)}
  //   frame {t: performance.now() ms, me_id, snakes: [snake, ...] (ours first), foods: flat [x, y, sz, ...] of the
  //     non-eaten food within SCENE_FOOD_R px of our head, act: {steer_off, boost (0/1)} = the decision just applied
  //     (after the runtime factors and the shield), + lag: true only while the client reported lagging}
  //   snake {id, x, y (logical head xx / yy), ang, wang, sp, sc, sct, S (bot.js scoreOf; ours with rsc), boost (ours:
  //     the client's md; others inferred from the speed like the opponent recorder, null when undecidable), pts: flat
  //     [x0, y0, x1, y1, ...] of its non-dying body points from head to tail}; only snakes with their head or any of
  //     those points within SCENE_R px of our head (dying snakes left out). Coordinates rounded to 0.1 px, angles to
  //     1e-4 rad, sp / sc to 1e-3 / 1e-4, S to 0.1, sz to 0.01.
  // Between grid frames the latest world is also kept every SCENE_TAIL_MS ms (one decision at most; only the newest kept:
  // the tail frame, tail: true); the scene ends with it when it is newer than the last grid frame, so the replay starts
  // its last stretch <= ~50 ms (+ one decision interval) before the end instead of up to 500 ms.
  // Frames after the death time (t > t_end_ms) are dropped. A scene waits in sceneDone from the end of its life until
  // takeScene() takes it or the next life ends (so a tester that reads it after the respawn still gets the death).
  const SCENE_V = 1, SCENE_DT = 500, SCENE_N = 40, SCENE_R = 3500, SCENE_FOOD_R = 3000, SCENE_DM_MAX = 10000, SCENE_TAIL_MS = 50;
  let sceneF = [], sceneNext = 0, sceneT0 = 0, sceneDm0 = null, scenePol = null, sceneGeo = null;
  let sceneTail = null, sceneTailNext = 0;
  let sceneDone = null, sceneMe = null; // sceneMe: our snake object of the life (the client nulls slither on a socket close)
  const mRound = Math.round; // the hot loops below round ~10^4 numbers per frame: no global lookups in them
  const r1 = (v) => { const r = mRound(v * 10) / 10; return r - r === 0 ? r : null; }; // 0.1 px; null if not finite
  const rq = (v, q) => { const r = mRound(v * q) / q; return r - r === 0 ? r : null; };
  const deadMtm = () => (typeof dead_mtm !== 'undefined' && Number.isFinite(dead_mtm) ? dead_mtm : null);
  function sceneStart(t0) { // life start: an empty buffer (the previous life's scene, if any, is in sceneDone)
    sceneF = []; sceneNext = t0; sceneT0 = t0; sceneDm0 = deadMtm(); scenePol = null; sceneGeo = null; sceneMe = null;
    sceneTail = null; sceneTailNext = t0;
  }
  function sceneBoost(o) { // another snake's boost state from its speed (= the opponent recorder's rule), null if unsure
    const fsp = 5.39 + 0.4 * o.sc, sp = o.sp;
    if (!Number.isFinite(sp) || !(sp > fsp + 1)) return Number.isFinite(sp) ? 0 : null;
    if (sp >= BOOST_SP - 0.5) return 1;
    const st = recState.get(o);
    return st ? (st.trend > 0 ? 1 : 0) : null;
  }
  function sceneSnake(o, me, hx, hy, R2) { // the frame entry of snake o, or null when no point is within SCENE_R
    const pts = o.pts, flat = [];
    let dx = o.xx - hx, dy = o.yy - hy, near = o === me || dx * dx + dy * dy <= R2;
    if (pts) {
      for (let i = pts.length - 1; i >= 0; i--) { // newest (head end) first
        const p = pts[i];
        if (!p || p.dying) continue;
        if (!near) { dx = p.xx - hx; dy = p.yy - hy; near = dx * dx + dy * dy <= R2; }
        flat.push(r1(p.xx), r1(p.yy));
      }
    }
    if (!near) return null;
    return { id: o.id, x: r1(o.xx), y: r1(o.yy), ang: rq(o.ang, 1e4), wang: rq(o.wang, 1e4), sp: rq(o.sp, 1e3), sc: rq(o.sc, 1e4),
      sct: o.sct, S: r1(o === me ? scoreOf(o, o.rsc || 0) : scoreOf(o)), boost: o === me ? (o.md ? 1 : 0) : sceneBoost(o), pts: flat };
  }
  function sceneRecord(t0, off, boost) { // one grid frame (after the decision at t0)
    sceneNext = sceneNext + SCENE_DT > t0 ? sceneNext + SCENE_DT : t0 + SCENE_DT; // 500 ms grid; restart it after a stall
    sceneTailNext = t0 + SCENE_TAIL_MS;
    const fr = sceneFrame(t0, off, boost);
    sceneTail = null;
    if (sceneF.length >= SCENE_N) sceneF.shift();
    sceneF.push(fr);
  }
  function sceneTailRecord(t0, off, boost) { // the tail frame (replaces the previous one)
    sceneTailNext = t0 + SCENE_TAIL_MS;
    const fr = sceneFrame(t0, off, boost);
    fr.tail = true;
    sceneTail = fr;
  }
  function sceneFrame(t0, off, boost) { // the world after the decision at t0
    const me = slither, hx = me.xx, hy = me.yy, R2 = SCENE_R * SCENE_R, F2 = SCENE_FOOD_R * SCENE_FOOD_R;
    sceneMe = me;
    const snakes = [sceneSnake(me, me, hx, hy, R2)];
    for (const o of slithers) {
      if (!o || o === me || o.dead || !Number.isFinite(o.xx) || !Number.isFinite(o.yy)) continue;
      const s = sceneSnake(o, me, hx, hy, R2);
      if (s) snakes.push(s);
    }
    const fd = [], fa = foods;
    for (let i = 0, n = fa.length; i < n; i++) {
      const fo = fa[i];
      if (!fo || fo.eaten) continue;
      const dx = fo.xx - hx, dy = fo.yy - hy;
      if (dx * dx + dy * dy <= F2) fd.push(r1(fo.xx), r1(fo.yy), rq(fo.sz, 100));
    }
    const fr = { t: t0, me_id: me.id, snakes, foods: fd, act: { steer_off: rq(off, 1e4), boost: boost ? 1 : 0 } };
    if (typeof lagging !== 'undefined' && lagging) fr.lag = true;
    if (!scenePol) scenePol = { policy: modelKey() || null, ext: EXT_VERSION, me_id: me.id };
    sceneGeo = { grd, flux_grd: typeof flux_grd === 'number' ? flux_grd : null };
    return fr;
  }
  // the scene of the current buffer, its life ended at tEnd (performance.now ms; ended false: still running)
  function sceneOut(tEnd, ended) {
    let death = null, src = ended ? 'tick' : 'now';
    if (ended && sceneMe) {
      // a kill: the server's remove-snake message for OUR snake with the kill flag sets .dead on it. dead_mtm cannot tell
      // a death: a socket close stamps it too (ws.onclose -> gameOver, resetGame: slither = null, .dead never set), and
      // the tick can see .dead before the separate 'v' message stamps it
      death = sceneMe.dead === true;
      const dm = deadMtm(); // timeObj.now() = performance.now() in Chrome: the frames' clock (Date.now() based -> > tEnd)
      if (death && dm !== null && dm !== sceneDm0 && dm >= sceneT0 && dm <= tEnd && tEnd - dm <= SCENE_DM_MAX) { tEnd = dm; src = 'dead_mtm'; }
    }
    const frames = sceneF.filter((f) => f.t <= tEnd);
    if (sceneTail && sceneTail.t <= tEnd && (!frames.length || sceneTail.t > frames[frames.length - 1].t)) frames.push(sceneTail);
    const p = scenePol || { policy: modelKey() || null, ext: EXT_VERSION, me_id: null }, g = sceneGeo || {};
    return { v: SCENE_V, label: null, policy: p.policy, ext: p.ext, t_end_ms: tEnd, grd: g.grd ?? null, flux_grd: g.flux_grd ?? null,
      me_id: p.me_id, dt_ms: SCENE_DT, death, ended, t_end_src: src, life_t0_ms: sceneT0, frames };
  }
  function sceneEnd(tEnd) { // life end (tick): keep the recorded scene for takeScene()
    if (sceneF.length) sceneDone = sceneOut(tEnd, true);
    sceneF = []; sceneMe = null; sceneTail = null;
  }
  // The scene of the life that ended last (taken: returned once), else the current life's frames so far (ended false,
  // the buffer kept), else null (nothing recorded: the recorder is off, or no decision yet). A life that is over but
  // not yet noticed by the 50 ms clock (it runs < 50 ms later) is closed here, as the clock would.
  function takeScene() {
    let s = sceneDone;
    if (s) { sceneDone = null; return s; }
    if (!sceneF.length) return null;
    if (wasActive && !botActive()) { s = sceneOut(performance.now(), true); sceneF = []; sceneMe = null; sceneTail = null; return s; }
    return sceneOut(performance.now(), false); // frames: a copy (sceneOut filters into a new array)
  }

  // obs: base64 of little-endian float32 [n, dim], dim = OBS_V2 (the full v2 observation, whatever the policy reads)
  function history() {
    const n = hist.length, D = OBS_V2, all = new Float32Array(n * D);
    hist.forEach((h, i) => all.set(h.f, i * D));
    const u8 = new Uint8Array(all.buffer);
    let bin = '';
    for (let i = 0; i < u8.length; i += 8192) bin += String.fromCharCode.apply(null, u8.subarray(i, i + 8192));
    // steer: policy index (== offsets.length for the ENCIRCLE macro); off: the heading offset actually applied;
    // steer / off / boost are what was applied, after the safety shield; sh: 1 where the shield overrode the policy's
    // choice (always 0 while it is off); shield: the shield config in force now ({horizon, margin}) or null if off.
    // Runtime factors (RUNTIME FACTORS; for the current life, or the one that just ended until the next one starts):
    //   dec_override / edge_override / esc_state per recorded step: DECODE changed steer or boost (0/1); EDGE override
    //     (0 none, 1 band, 2 wall margin); ESCAPE (0 none, 1 shadow episode, 2 act: escape steering / boost applied,
    //     including a press's latch ticks without a free run or after the episode, 3 act, no free run: policy kept)
    //   factors {decode, edge (, fast when FAST is part of the policy's design)} (0/1) or null without a factor cfg;
    //     escape {p_act, episodes, act, dropped, dropped_act,
    //     dropped_d60, dropped_d60_act} or null (counts of all the life's episodes; the oldest beyond EP_MAX are dropped);
    //   episodes [{age: s into the life, act 0/1, trig 600|1200, S, dur s, end clear|timeout|death|open, min_gap (1200 px),
    //     max_cov600, max_cov1200, n ticks, dir / boost / hold / agree: shares of its ticks with a free run / escape boost /
    //     a press held without a free run / applied heading within 0.35 rad of the escape heading, died_within_60s:
    //     true|false|null (alive, < 60 s ago)}] (the most recent EP_MAX, oldest first);
    //   duty: shares of the life's ticks with each override in force (+ EDGE zone / elig / calm shares at S >= min_len,
    //     in every factor life, and the largest rolling band duty); tick_dt {p50, p90, n}: ms between ticks; tick_cost_ms {p50, p90}: ms of work per
    //     tick; life_t0 / life_end: performance.now() ms of the life's first tick / its end (null while alive)
    //   A tick is a decision: tick_ms apart in a FAST life, whose recorded steps above are one per >= TICK_MS - tick_ms / 2 ms
    //   (about 50 ms apart at tick_ms 25) over the last 15 s, so n can differ from 300 (see HIST).
    const sc = activeShield();
    return { n, dim: D, obs: btoa(bin), steer: hist.map((h) => h.steer), off: hist.map((h) => h.off), boost: hist.map((h) => h.boost), S: hist.map((h) => h.S), t: hist.map((h) => h.t),
      sh: hist.map((h) => h.sh || 0), shield: sc ? { horizon: sc.horizon, margin: sc.margin } : null, ver: EXT_VERSION,
      dec_override: hist.map((h) => h.dec || 0), edge_override: hist.map((h) => h.edge || 0), esc_state: hist.map((h) => h.esc || 0),
      ...lifeReport() };
  }

  // shield(me, steerProbs, aStar, bStar, cfg) -> { steer, boost (0/1), overridden, t: [[t(a, 0), t(a, 1)] per a], off,
  // macro, H }: the safety shield on a client-shaped snake, for parity tests (cfg: {horizon, margin}, defaults if omitted)
  const shieldApi = (me, steerProbs, aStar, bStar, cfg) => shieldEval(me, Array.from(steerProbs), aStar, bStar ? 1 : 0, cfg);
  window.__slitherRL = { buildObs, forward, loadPolicy, history, takeOpp, takeScene, encircle, steerOffset, shield: shieldApi, activeShield, boostThreshold, setPrevOff: (v) => { prevOff = v; }, get policy() { return policy; }, get settings() { return settings; },
    // runtime factors: this life's assignment ({decode, edge, escape: P(act) or null (, fast when FAST is part of the
    // design)} or null without a factor cfg)
    get factors() {
      if (!life || !life.fx) return null;
      const o = { decode: life.decode, edge: life.edge, escape: life.escOn ? life.pAct : null };
      if (life.fx.pFast !== null) o.fast = life.fast;
      return o;
    },
    factorConfig, escapeDir: (f, ring, P) => escapeDir(f, ring, { ...ESCAPE_DEFAULTS, ...(P || {}) }),
    dims: { v1: OBS_V1, v2: OBS_V2, far: FAR_DIM, farK: FAR_K } }; // debugging / parity tests
  window.postMessage({ source: 'slither-rl-page', type: 'ready' }, '*');
})();
