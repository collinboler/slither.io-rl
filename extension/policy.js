// The trained network: reads policy.json, runs it, and turns its steering output into a heading.
(() => {
  const bot = window.__slitherRL;
  const { TAU, PX_PER_SPEED, MAX_SEGMENTS, TICK_MS, NEAR_DIM, OBS_DIM, wrapAngle, ownLength, otherLength } = bot;

  // Settings of the two decision rules in bot.js. policy.json turns a rule on by having its key in cfg; the fields
  // it leaves out take these values.
  const DECODE_DEFAULTS = { on_thr: 0.55, off_thr: 0.45, latch_ms: 500, margin: 0.25 };
  const FAST_DEFAULTS = { tick_ms: 25 };

  function withDefaults(given, defaults) {
    if (!given) return null;
    const out = {};
    for (const k in defaults) out[k] = Number.isFinite(given[k]) ? given[k] : defaults[k];
    return out;
  }

  function decodeFloats(base64) {
    return new Float32Array(Uint8Array.from(atob(base64), (c) => c.charCodeAt(0)).buffer);
  }

  // policy.json -> policy object, or null (with a console warning) when this extension cannot run it.
  //   act_offsets  heading changes the network can choose from, in radians
  //   n_steer      number of steering outputs: one per offset, plus optionally one for "encircle" (see below)
  //   layers       fully connected layers with ReLU between them; the last one gives n_steer + 2 values
  //                (steering, then boost off / on)
  //   cfg          optional play settings: decode, fast (above), shield (shield.js), boostThreshold
  function parsePolicy(json) {
    const reject = (why) => { console.warn(`[slither-rl] policy.json rejected: ${why}`); return null; };
    const layers = Array.isArray(json.layers) ? json.layers : [];
    if (!layers.length || (json.obs_dim !== NEAR_DIM && json.obs_dim !== OBS_DIM) || layers[0].in !== json.obs_dim) {
      return reject(`it must read ${NEAR_DIM} or ${OBS_DIM} inputs`);
    }
    const nFixed = json.act_offsets.length, nSteer = json.n_steer || nFixed;
    if (layers[layers.length - 1].out !== nSteer + 2) return reject(`it must have ${nSteer + 2} outputs`);
    const macro = json.macro ? json.macro[nFixed] : undefined;
    if (nSteer !== nFixed && (nSteer !== nFixed + 1 || (macro || 'encircle') !== 'encircle')) return reject('unknown steering outputs');

    const cfg = json.cfg && typeof json.cfg === 'object' ? json.cfg : null;
    const fast = withDefaults(cfg && cfg.fast, FAST_DEFAULTS);
    if (fast) fast.tick_ms = Math.min(TICK_MS, Math.max(1, fast.tick_ms));
    return {
      obsDim: json.obs_dim,
      offsets: json.act_offsets,
      nSteer,
      layers: layers.map((l) => ({ nIn: l.in, nOut: l.out, weights: decodeFloats(l.w), bias: decodeFloats(l.b) })),
      update: json.update,
      name: json.name,
      ext: json.ext,
      cfg,
      decode: withDefaults(cfg && cfg.decode, DECODE_DEFAULTS),
      fast,
    };
  }

  function forward(x) {
    const { layers } = bot.policy;
    let h = x;
    layers.forEach(({ nIn, nOut, weights, bias }, li) => {
      const isLast = li === layers.length - 1;
      const y = new Float32Array(nOut);
      for (let o = 0; o < nOut; o++) {
        let sum = bias[o];
        const row = o * nIn;
        for (let i = 0; i < nIn; i++) sum += weights[row + i] * h[i];
        y[o] = sum < 0 && !isLast ? 0 : sum;
      }
      h = y;
    });
    return h;
  }

  function softmax(logits) {
    const max = Math.max(...logits);
    const p = logits.map((v) => Math.exp(v - max));
    const total = p.reduce((a, b) => a + b, 0);
    return p.map((v) => v / total);
  }

  function sample(logits) { // random index, drawn with the network's probabilities
    const max = Math.max(...logits);
    const p = logits.map((v) => Math.exp(v - max));
    let r = Math.random() * p.reduce((a, b) => a + b, 0);
    for (let i = 0; i < p.length; i++) if ((r -= p[i]) <= 0) return i;
    return p.length - 1;
  }

  // ---------- encircle: the one steering output that is a small controller instead of a fixed offset ----------
  // Circles the nearest snake shorter than twice our length: aim at a point on a ring around where its head will be
  // shortly, a bit further round than we are now. The ring tightens as we get closer, but never so far out that our
  // body could not close it. Same as encircle_offsets() in train/sim.py.
  const MAX_LENGTH_RATIO = 2, MAX_TARGET_DISTANCE = 1500, LEAD_S = 0.8, ANGLE_AHEAD = 1.4;
  const RING_SHRINK = 0.6, RING_MIN = 130, RING_MAX = 400, RING_MAX_FLOOR = 78, BODY_SHARE = 0.85;
  const SEGMENT_PX = 42 * (1 - 0.43); // spacing of body points

  // -> { off: heading offset, 0 (straight on) without a target; the rest is for the tests }
  function encircle(me) {
    const hx = me.xx, hy = me.yy, S = ownLength(me);
    let tgt = null, dist = Infinity;
    for (const o of slithers) {
      if (o === me || o.dead || !Number.isFinite(o.xx) || !Number.isFinite(o.yy)) continue;
      if (!(otherLength(o) < MAX_LENGTH_RATIO * S)) continue;
      const dx = o.xx - hx, dy = o.yy - hy, d = Math.sqrt(dx * dx + dy * dy);
      if (d < dist) { dist = d; tgt = o; }
    }
    if (!tgt || !(dist < MAX_TARGET_DISTANCE)) return { off: 0, tgt: null, dist, sign: 0, rr: 0 };

    const lead = (Number.isFinite(tgt.sp) ? tgt.sp : 0) * PX_PER_SPEED * LEAD_S;
    const targetHeading = Number.isFinite(tgt.ang) ? tgt.ang : 0;
    const cx = tgt.xx + Math.cos(targetHeading) * lead, cy = tgt.yy + Math.sin(targetHeading) * lead; // ring centre
    const rx = hx - cx, ry = hy - cy;
    const sign = Math.cos(me.ang) * -ry - Math.sin(me.ang) * -rx >= 0 ? 1 : -1; // go round the way we already face
    const segments = Math.max(1, Math.min(me.sct + (me.rsc || 0), MAX_SEGMENTS));
    const largest = Math.max(Math.min(RING_MAX, (BODY_SHARE * segments * SEGMENT_PX) / TAU), RING_MAX_FLOOR);
    const rr = Math.min(Math.max(dist * RING_SHRINK, RING_MIN), largest);
    const a = Math.atan2(ry, rx) + sign * ANGLE_AHEAD;
    const ax = cx + Math.cos(a) * rr, ay = cy + Math.sin(a) * rr;
    const off = wrapAngle(Math.atan2(ay - hy, ax - hx) - me.ang);
    return { off: Number.isFinite(off) ? off : 0, tgt, dist, sign, rr };
  }

  // Heading offset (radians) of steering output number `steer`
  function steerOffset(steer, me) {
    const { offsets } = bot.policy;
    return steer < offsets.length ? offsets[steer] : encircle(me).off;
  }

  const policyName = () => (bot.policy ? bot.policy.name || `ckpt ${bot.policy.update}` : '');

  Object.assign(bot, { policy: null, parsePolicy, forward, softmax, sample, encircle, steerOffset, policyName });
})();
