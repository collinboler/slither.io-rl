// Check the extension's page scripts against the Python sim dump written by tests/dump_state.py:
//  1. observation: buildObs() vs sim.obs() on env 0 and dump.far_scenes. The extension always builds observation v2 (401 =
//     v1 298 + far block 103). The v1 block must match to OBS_TOL everywhere. With a v2 dump (sim obs_v2=True) the
//     known snake / food sets must equal the sim's, the far block must equal the dump's float64 mirror (far_ref) to
//     OBS_TOL, and it is compared to the sim to the same tolerance: a far feature off by more counts as a BOUNDARY
//     FLIP when JS reproduces the sim's value with one entity that sits within OBS_EPS_PX / OBS_EPS_ANG of a far-block
//     decision (a window edge, a ring / food radius, a sector edge: float32 in the sim vs float64 here) nudged across
//     it (see farVariants); flips are reported and must stay <= FLIP_FRAC of the far features, anything else fails.
//     A v1 dump (298 wide) checks the v1 block only.
//  2. MLP: forward(obs[0:policy obs_dim]) vs the Python actor's logits (when a policy.json is given and the dump has
//     logits)
//  3. ENCIRCLE macro: encircle() vs sim.encircle_offsets() on every dumped scene (env 0, other envs, synthetic crowds)
//  4. steering dispatch through the real tick(): fixed offsets for indices < 16, the ENCIRCLE offset for index 16 of a
//     17-steer policy, prevOff = the realized offset (synthetic 16- and 17-steer policies, plus policy.json if given)
//     A synthetic 401-input (obs v2) policy must steer by the argmax over the whole v2 observation; malformed obs_dim /
//     first-layer widths must be rejected.
//  5. safety shield: shield(me, steerProbs, aStar, bStar, cfg) vs the torch shield (train/shield.py) and its float64
//     mirror (dump_state.py shield_ref) on the dumped shield scenes: t tables, chosen actions, and tick() applying
//     exactly shield()'s choice for a policy.json with cfg.shield
//  6. records: history() and the opponent recorder (takeOpp) store the full v2 observation (dim 401), bit-exactly the
//     buildObs() rows the bot / the recorder used
// usage: node tests/parity.mjs parity.json [policy.json]     (exit code 1 if a check fails)
import fs from 'node:fs';
import vm from 'node:vm';
const [dumpPath, policyPath] = process.argv.slice(2);
if (!dumpPath) { console.error('usage: node tests/parity.mjs parity.json [policy.json]'); process.exit(2); }
const dump = JSON.parse(fs.readFileSync(dumpPath, 'utf8'));
const OBS_TOL = 1e-4, LOGIT_TOL = 1e-3, ENC_TOL = 1e-3;
const OBS_EPS_PX = 0.05, OBS_EPS_ANG = 1e-5, FLIP_FRAC = 0.01; // far-block boundary-flip nudges and allowance
let failed = false;
const verdict = (ok) => { if (!ok) failed = true; return ok ? 'OK' : 'FAIL'; };

// ---------- load the extension in a fake page ----------
const el = { style: {}, appendChild() {} };
const intervals = [];
const ctx = {
  console: { ...console, log() {} }, // bot.js's "policy loaded" lines; warnings still show
  Math, Float32Array, Uint8Array, Array, Object, JSON, Number, performance,
  atob: (s) => Buffer.from(s, 'base64').toString('binary'),
  btoa: (s) => Buffer.from(s, 'binary').toString('base64'),
  clearInterval() {}, setInterval: (fn, ms) => { intervals.push({ fn, ms }); return intervals.length; },
  requestAnimationFrame: () => 0, // the background-tab driver wraps it at load
  Blob: class {}, URL: { createObjectURL: () => 'blob:stub' }, Worker: class { constructor() { this.onmessage = null; } },
  HTMLInputElement: class {},
  document: { createElement: () => ({ style: {} }), documentElement: el, hidden: false },
  addEventListener() {}, postMessage() {},
};
ctx.window = ctx;
vm.createContext(ctx);
const extension = new URL('../extension/', import.meta.url);
const manifest = JSON.parse(fs.readFileSync(new URL('manifest.json', extension), 'utf8'));
for (const file of manifest.content_scripts.find((c) => c.world === 'MAIN').js) { // in Chrome's loading order
  vm.runInContext(fs.readFileSync(new URL(file, extension), 'utf8'), ctx, { filename: file });
}
const api = ctx.__slitherRL;
const tick = (intervals.find((i) => i.fn.name === 'tick') || intervals[0]).fn; // bot.js's control loop
Object.assign(ctx, { grd: dump.grd, flux_grd: dump.flux_grd, fpsls: dump.fpsls, fmlts: dump.fmlts, foods: dump.foods, slithers: dump.snakes });
const policyJson = policyPath ? JSON.parse(fs.readFileSync(policyPath, 'utf8')) : null;
const TAU = Math.PI * 2;
const adiff = (a, b) => { const d = (((a - b + Math.PI) % TAU) + TAU) % TAU - Math.PI; return Math.abs(d); };
const SC = 9 * 32; // first scalar of the observation (observation.js SCALARS); SC + 8/9 = sin/cos(prevOff)

// ---------- 1 + 2: observation and MLP ----------
const DIMS = api.dims;
const V1 = DIMS.v1, V2 = DIMS.v2;
const FAR_BLOCKS = ['vbody', 'vhead', 'vbig', 'vmass', 'vfood', 'vwall'];
const FAR_SCALARS = ['cov600', 'cov1200', 'cov2400', 'gap1200', 'gap2400', 'crowd_n', 'crowd_S'];
const farName = (i) => { const j = i - V1; return j < 6 * 16 ? `${FAR_BLOCKS[Math.floor(j / 16)]}[${j % 16}]` : FAR_SCALARS[j - 6 * 16]; };
const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };
const env0 = { grd: dump.grd, flux_grd: dump.flux_grd, slithers: dump.snakes, foods: dump.foods };
// scenes: env 0 (every snake is `me`) + dump.far_scenes ({name, grd, flux_grd, snakes, foods, prev_off [per snake],
// me [snake indices], obs / known / known_food / far_ref [per me]}); known* = the sim's own known sets, far_ref = the
// far block of dump_state.py's float64 mirror of the contract
const obsScenes = [{ name: 'sim env 0', snakes: dump.snakes, foods: dump.foods, grd: dump.grd, flux_grd: dump.flux_grd,
  prev_off: dump.prev_off, obs: dump.obs, logits: dump.logits, known: dump.known, known_food: dump.known_food, far_ref: dump.far_ref },
  ...(dump.far_scenes || [])];
const dumpDim = dump.obs[0].length;
const farCheck = V2 > V1 && dumpDim === V2;
// Boundary cases of `me`'s far block: every entity (our head, enemy heads / body points, food) within OBS_EPS_PX of a
// decision the far block makes (a window edge, a ring / R_FAR / R_VIS radius, or a 16- / 32-sector edge: tangentially
// OBS_EPS_PX or OBS_EPS_ANG) -> JS observations with ONE such entity moved by that much (in x, y, radially and
// tangentially, both ways; our own head: x, y and our heading). A far feature that differs from the dump counts as a
// boundary flip only if one of these single-entity nudges reproduces the dump's value.
function farVariants(me) {
  const E = OBS_EPS_PX, EA = OBS_EPS_ANG, G = ctx.grd, VS = 480, hx = me.xx, hy = me.yy;
  const wx = Math.floor((hx - G) / VS), wy = Math.floor((hy - G) / VS);
  const inW = (x, y) => Math.abs(Math.floor((x - G) / VS) - wx) <= 3 && Math.abs(Math.floor((y - G) / VS) - wy) <= 3;
  const nearR = (v) => [600, 1200, 1500, 2400, 3000].some((t) => Math.abs(v - t) < E);
  const nearSector = (dx, dy, d) => [16, 32].some((n) => {
    const w = TAU / n, r = ((((Math.atan2(dy, dx) - me.ang + Math.PI / n) % w) + w) % w), m = Math.min(r, w - r);
    return m < EA || m * d < E;
  });
  const cand = []; // objects with xx / yy to nudge
  const consider = (o, rj) => {
    const dx = o.xx - hx, dy = o.yy - hy, d = Math.hypot(dx, dy);
    if (d >= 3000 + rj + E) return; // beyond R_VIS whatever the radius: no far-block decision depends on it
    if (inW(o.xx + E, o.yy) !== inW(o.xx - E, o.yy) || inW(o.xx, o.yy + E) !== inW(o.xx, o.yy - E) || nearR(d) || nearR(d - rj) || nearSector(dx, dy, d)) cand.push(o);
  };
  for (const o of ctx.slithers) {
    if (o === me || o.dead) continue;
    const rj = 14.5 * o.sc;
    consider(o, rj);
    for (const p of o.pts || []) if (!p.dying) consider(p, rj);
  }
  for (const fo of ctx.foods) if (fo && !fo.eaten) consider(fo, 0);
  const out = [];
  const tryObs = (label, fn, undo) => { fn(); out.push({ label, f: api.buildObs(me).f }); undo(); };
  for (const o of cand) {
    const x0 = o.xx, y0 = o.yy, dx = x0 - hx, dy = y0 - hy, d = Math.hypot(dx, dy) || 1, t = Math.max(E, EA * d);
    for (const [mx, my, what] of [[E, 0, 'x'], [-E, 0, 'x'], [0, E, 'y'], [0, -E, 'y'], [E * dx / d, E * dy / d, 'r'], [-E * dx / d, -E * dy / d, 'r'],
      [-t * dy / d, t * dx / d, 't'], [t * dy / d, -t * dx / d, 't']]) {
      tryObs(`entity at (${(x0 - G).toFixed(3)}, ${(y0 - G).toFixed(3)}) ${what}${mx + my >= 0 ? '+' : '-'}`, () => { o.xx = x0 + mx; o.yy = y0 + my; }, () => { o.xx = x0; o.yy = y0; });
    }
  }
  const a0 = me.ang;
  for (const [k, dv] of [['xx', E], ['xx', -E], ['yy', E], ['yy', -E], ['ang', EA], ['ang', -EA]]) {
    const v0 = me[k];
    tryObs(`our head ${k}${dv > 0 ? '+' : '-'}`, () => { me[k] = v0 + dv; }, () => { me[k] = v0; });
  }
  me.ang = a0;
  return out;
}
const ob = { rows: 0, worst: 0, idx: -1, scene: '', bad: 0, badLen: 0, farWorst: 0, farIdx: -1, farCells: 0, farNonzero: 0,
  flips: 0, unexpl: 0, known: 0, others: 0, kRows: 0, kBad: 0, kfRows: 0, kfBad: 0, knownFood: 0, refRows: 0, refWorst: 0,
  refBad: 0, logitRows: 0, logitSkip: 0 };
const flipGroups = new Map();
const obsShown = [];
const showObs = (s) => { if (obsShown.length < 10) obsShown.push(s); };
let worstLogit = 0, argmaxAgree = 0;
if (policyJson) api.loadPolicy(policyJson);
const pDim = api.policy ? api.policy.obsDim || V1 : V1; // what the policy reads: obs[0:pDim]
const nSteerPy = dump.n_steer || (dump.logits ? dump.logits[0].length - 2 : 16);
if (policyJson && api.policy && dump.logits && api.policy.nSteer !== nSteerPy) {
  console.log(`WARN policy.json has ${api.policy.nSteer} steering logits, the dump's actor ${nSteerPy}: use the same checkpoint`);
}
for (const sc of obsScenes) {
  Object.assign(ctx, { slithers: sc.snakes, foods: sc.foods || dump.foods, grd: sc.grd ?? dump.grd, flux_grd: sc.flux_grd ?? dump.flux_grd });
  (sc.me || sc.snakes.map((_, n) => n)).forEach((n, row) => {
    const me = sc.snakes[n];
    api.setPrevOff(sc.prev_off[n]);
    const dbg = {};
    const { f } = api.buildObs(me, undefined, dbg);
    const py = sc.obs[row];
    ob.rows++;
    if (f.length !== V2 || py.length !== dumpDim) ob.badLen++;
    for (let i = 0; i < V1; i++) { // v1 block: strict
      const d = Math.abs(f[i] - py[i]);
      if (!(d <= OBS_TOL)) { ob.bad++; showObs(`  ${sc.name} snake ${n} v1 feature ${i}: js ${f[i]} dump ${py[i]}`); }
      if (d > ob.worst) { ob.worst = d; ob.idx = i; ob.scene = sc.name; }
    }
    if (farCheck) {
      // known sets: the window rule is exact in both (float32 positions, exact sector floor), so they must be equal
      if (sc.known && dbg.known) {
        const js = sc.snakes.map((o) => (dbg.known.includes(o) ? 1 : 0));
        const bad = js.filter((v, j) => v !== (sc.known[row][j] ? 1 : 0)).length;
        ob.kRows++; ob.kBad += bad > 0;
        if (bad) showObs(`  ${sc.name} snake ${n}: known snakes js [${js.map((v, j) => (v ? j : '')).filter(String)}] sim [${sc.known[row].map((v, j) => (v ? j : '')).filter(String)}]`);
      }
      if (sc.known_food && dbg.knownFood) {
        const js = new Uint8Array(sc.foods.length);
        for (const i of dbg.knownFood) js[i] = 1;
        let bad = 0;
        js.forEach((v, j) => { if (v !== (sc.known_food[row][j] ? 1 : 0)) bad++; });
        ob.kfRows++; ob.kfBad += bad > 0; ob.knownFood += dbg.knownFood.length;
        if (bad) showObs(`  ${sc.name} snake ${n}: ${bad} foods known to only one of js / sim`);
      }
      // the float64 mirror makes the same float64 decisions as bot.js: equal up to float32 storage
      if (sc.far_ref) {
        ob.refRows++;
        sc.far_ref[row].forEach((v, j) => {
          const d = Math.abs(f[V1 + j] - v);
          if (d > ob.refWorst) ob.refWorst = d;
          if (!(d <= OBS_TOL)) { ob.refBad++; showObs(`  ${sc.name} snake ${n} ${farName(V1 + j)}: js ${f[V1 + j].toFixed(6)} float64 mirror ${v.toFixed(6)}`); }
        });
      }
      // vs the sim (float32): differences must be single boundary flips
      let vs = null;
      for (let i = V1; i < V2; i++) {
        ob.farCells++;
        if (py[i] !== 0) ob.farNonzero++;
        const d = Math.abs(f[i] - py[i]);
        if (d <= OBS_TOL) { if (d > ob.farWorst) { ob.farWorst = d; ob.farIdx = i; } continue; }
        if (!vs) vs = farVariants(me);
        const hit = vs.find((v) => Math.abs(v.f[i] - py[i]) <= OBS_TOL);
        const msg = `${sc.name} snake ${n} ${farName(i)}: js ${f[i].toFixed(6)} sim ${py[i].toFixed(6)}`;
        if (hit) {
          ob.flips++;
          const g = farName(i).replace(/\[\d+\]$/, '');
          flipGroups.set(g, (flipGroups.get(g) || 0) + 1);
          showObs(`  boundary flip: ${msg} (= js with the ${hit.label} by ${OBS_EPS_PX} px / ${OBS_EPS_ANG} rad)`);
        } else {
          ob.unexpl++;
          showObs(`  far block mismatch: ${msg} (${(vs.length - 6) / 8} entities near a boundary, no single nudge explains it)`);
        }
      }
      ob.known += dbg.known ? dbg.known.length : 0;
      ob.others += sc.snakes.filter((o) => o !== me && !o.dead).length;
    }
    if (policyJson && api.policy && sc.logits) {
      if (py.length < pDim) { ob.logitSkip++; return; }
      const out = api.forward(Float32Array.from(py).subarray(0, pDim));
      out.forEach((v, i) => { worstLogit = Math.max(worstLogit, Math.abs(v - sc.logits[row][i])); });
      const js = api.forward(f.subarray(0, pDim)), pl = sc.logits[row], ns = api.policy.nSteer;
      if (argmax(Array.from(js).slice(0, ns)) === argmax(pl.slice(0, ns))) argmaxAgree++;
      ob.logitRows++;
    }
  });
}
Object.assign(ctx, env0);
obsShown.forEach((s) => console.log(s));
const where = obsScenes.length > 1 ? `, ${ob.scene}; ${ob.rows} snakes in ${obsScenes.length} scenes` : '';
console.log(`obs max |diff| = ${ob.worst.toExponential(2)} (feature ${ob.idx}, block ${Math.floor(ob.idx / 32)}${where}; v1 block, ${ob.bad} off by > ${OBS_TOL}) ` +
  `${ob.badLen ? `${ob.badLen} rows with JS obs length != ${V2} or ragged dump rows ` : ''}${verdict(ob.bad === 0 && ob.badLen === 0)}`);
if (farCheck) {
  const groups = [...flipGroups].map(([g, c]) => `${g} ${c}`).join(', ');
  console.log(`obs far block (${V2 - V1} features) vs sim: max |diff| = ${ob.farWorst.toExponential(2)}${ob.farIdx >= 0 ? ` (${farName(ob.farIdx)})` : ''} where it agrees; ` +
    `${ob.flips}/${ob.farCells} boundary flips${groups ? ` (${groups})` : ''}, ${ob.unexpl} unexplained; sim non-zero ${ob.farNonzero}/${ob.farCells} ` +
    `${verdict(ob.unexpl === 0 && ob.flips <= FLIP_FRAC * ob.farCells && ob.farNonzero > 0)}`);
  const kOk = ob.kBad === 0 && ob.kfBad === 0 && ob.refBad === 0;
  console.log(`far known sets vs sim: ${ob.kRows ? `${ob.kBad}/${ob.kRows} snakes with a different known-snake set (${ob.known}/${ob.others} known)` : 'not in dump'}, ` +
    `${ob.kfRows ? `${ob.kfBad}/${ob.kfRows} with a different known-food set (${ob.knownFood} known)` : 'food not in dump'}; ` +
    `vs float64 mirror: ${ob.refRows ? `max |diff| ${ob.refWorst.toExponential(2)}, ${ob.refBad} features > ${OBS_TOL}` : 'not in dump'} ${verdict(kOk)}`);
} else if (V2 > V1 && dumpDim === V1) {
  console.log(`obs far block: not checked (the dump is observation v1, ${V1} wide: dump an obs_v2 sim for the full ${V2})`);
} else if (V2 > V1) {
  console.log(`obs far block: the dump is ${dumpDim} wide, bot.js builds ${V1} (v1) + ${V2 - V1} (far) ${verdict(false)}`);
}
if (policyJson && dump.logits && api.policy) {
  console.log(`logits max |diff| = ${worstLogit.toExponential(2)}, steer argmax agree ${argmaxAgree}/${ob.logitRows} (n_steer ${api.policy.nSteer}, obs_dim ${pDim})` +
    `${ob.logitSkip ? `, ${ob.logitSkip} rows skipped (dump obs narrower than the policy)` : ''} ${verdict(worstLogit < LOGIT_TOL && ob.logitSkip === 0)}`);
} else if (policyJson) {
  console.log('logits: skipped (dump has no logits: run dump_state.py with the checkpoint)');
}

// ---------- 3: ENCIRCLE controller ----------
if (!dump.enc_off) {
  console.log('encircle: skipped (dump has no enc_off: re-run tests/dump_state.py)');
} else {
  const scenes = [{ name: 'sim env 0', snakes: dump.snakes, enc_off: dump.enc_off }, ...(dump.enc_scenes || [])];
  let worst = 0, bad = 0, total = 0, withTgt = 0, ccw = 0, rrMin = Infinity, rrMax = 0;
  const shown = [];
  for (const sc of scenes) {
    ctx.slithers = sc.snakes;
    sc.snakes.forEach((me, n) => {
      const r = api.encircle(me);
      const d = adiff(r.off, sc.enc_off[n]);
      total++;
      if (r.tgt) { withTgt++; if (r.sign > 0) ccw++; rrMin = Math.min(rrMin, r.rr); rrMax = Math.max(rrMax, r.rr); }
      worst = Math.max(worst, d);
      if (d > ENC_TOL) {
        bad++;
        if (shown.length < 8) {
          const ti = r.tgt ? sc.snakes.indexOf(r.tgt) : -1;
          shown.push(`  ${sc.name} snake ${n}: js ${r.off.toFixed(5)} (target ${ti}, dist ${r.dist.toFixed(1)}, sign ${r.sign}, rr ${r.rr.toFixed(1)}) sim ${sc.enc_off[n].toFixed(5)}`);
        }
      }
    });
  }
  ctx.slithers = dump.snakes;
  shown.forEach((s) => console.log(s));
  console.log(`encircle max |diff| = ${worst.toExponential(2)} rad over ${scenes.length} scenes, ${bad}/${total} snakes off by > ${ENC_TOL} ` +
    `(${withTgt} with a target: ${ccw} ccw / ${withTgt - ccw} cw, ring ${rrMin.toFixed(0)}..${rrMax.toFixed(0)} px) ${verdict(bad === 0 && withTgt > 0)}`);
}

// ---------- 4: steering dispatch through tick() ----------
// One-layer policies whose bias picks steering index `pick`; tick() must steer (xm, ym) by the matching offset and the
// next observation must carry sin/cos of that offset.
const f32b64 = (arr) => Buffer.from(new Float32Array(arr).buffer).toString('base64');
function fakePolicy(nSteer, pick) {
  const out = nSteer + 2, inp = 32 * 9 + 10;
  const b = new Array(out).fill(0); b[pick] = 10; b[nSteer] = 10; // no boost
  const json = { obs_dim: inp, act_offsets: [0.0, 0.05, -0.05, 0.15, -0.15, 0.3, -0.3, 0.6, -0.6, 1.0, -1.0, 1.6, -1.6, 2.3, -2.3, Math.PI],
    n_steer: nSteer, layers: [{ in: inp, out, w: f32b64(new Array(out * inp).fill(0)), b: f32b64(b) }], name: `fake${nSteer}` };
  if (nSteer > 16) json.macro = { 16: 'encircle' };
  return json;
}
function runTick(me) {
  Object.assign(ctx, { playing: true, slither: me, xm: 0, ym: 0, setAcceleration() {} });
  tick();
  ctx.playing = false;
  const h = api.history();
  const wrapped = (((Math.atan2(ctx.ym, ctx.xm) - me.ang + Math.PI) % TAU) + TAU) % TAU - Math.PI;
  return { off: wrapped, steer: h.steer[h.n - 1], histOff: h.off[h.n - 1], obs: api.buildObs(me).f };
}
let dispWorst = 0, dispN = 0, policyMacroPicks = -1;
const dispFail = [];
function checkTick(label, me, wantSteer, wantOff, prev = 0) {
  api.setPrevOff(prev);
  const r = runTick(me);
  const d = Math.max(adiff(r.off, wantOff), adiff(r.histOff, wantOff), Math.abs(r.obs[SC + 8] - Math.sin(wantOff)), Math.abs(r.obs[SC + 9] - Math.cos(wantOff)));
  dispWorst = Math.max(dispWorst, d); dispN++;
  if (r.steer !== wantSteer || !(d < (wantSteer >= 16 ? 1e-3 : 1e-6))) dispFail.push(`  ${label}: steer ${r.steer} (want ${wantSteer}), off ${r.off.toFixed(5)} (want ${wantOff.toFixed(5)})`);
}
const OFFS = fakePolicy(16, 0).act_offsets;
for (const pick of [0, 3, 12, 15]) { // 16-steer policy: fixed offsets only
  api.loadPolicy(fakePolicy(16, pick));
  dump.snakes.slice(0, 4).forEach((me, n) => checkTick(`16-steer pick ${pick} snake ${n}`, me, pick, OFFS[pick]));
}
api.loadPolicy(fakePolicy(17, 5)); // 17-steer policy choosing a fixed offset
dump.snakes.slice(0, 4).forEach((me, n) => checkTick(`17-steer pick 5 snake ${n}`, me, 5, OFFS[5]));
api.loadPolicy(fakePolicy(17, 16)); // 17-steer policy choosing ENCIRCLE: every snake of env 0
dump.snakes.forEach((me, n) => checkTick(`17-steer ENCIRCLE snake ${n}`, me, 16, dump.enc_off ? dump.enc_off[n] : api.encircle(me).off));
if (policyJson) { // the real policy: whatever it picks, the applied offset must follow the dispatch rule
  // (with its cfg.shield, if any, left out: the shield may re-steer; it is checked in 5)
  api.loadPolicy(policyJson.cfg ? { ...policyJson, cfg: { ...policyJson.cfg, shield: undefined } } : policyJson);
  if (api.policy) {
    const nFixed = api.policy.offsets.length;
    policyMacroPicks = 0;
    dump.snakes.forEach((me, n) => {
      api.setPrevOff(dump.prev_off[n]);
      const logits = Array.from(api.forward(api.buildObs(me).f)).slice(0, api.policy.nSteer);
      const pick = logits.indexOf(Math.max(...logits));
      const want = pick < nFixed ? api.policy.offsets[pick] : api.encircle(me).off;
      if (pick >= nFixed) policyMacroPicks++;
      checkTick(`policy.json snake ${n} (pick ${pick})`, me, pick, want, dump.prev_off[n]);
    });
  }
}
// observation v2 policy: one layer reading all V2 inputs (the far block weighted up so it decides); tick() must steer by
// the argmax over the whole observation. Malformed widths must be rejected (the loaded policy stays).
let v2Note = '', v2Ok = true;
if (V2 > V1) {
  let seed = 12345;
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5;
  const out = 18, w = Array.from({ length: out * V2 }, (_, j) => rnd() * (j % V2 >= V1 ? 40 : 1));
  const b = new Array(out).fill(0); b[16] = 10; // no boost
  const v2json = { obs_dim: V2, act_offsets: OFFS, n_steer: 16, layers: [{ in: V2, out, w: f32b64(w), b: f32b64(b) }], name: 'fakeV2' };
  api.loadPolicy(v2json);
  const loaded = !!api.policy && api.policy.name === 'fakeV2' && api.policy.obsDim === V2;
  let farDecides = 0;
  if (loaded) {
    dump.snakes.forEach((me, n) => {
      api.setPrevOff(dump.prev_off[n]);
      const f = api.buildObs(me).f;
      const pick = argmax(Array.from(api.forward(f)).slice(0, 16));
      const f1 = f.slice(); f1.fill(0, V1);
      if (argmax(Array.from(api.forward(f1)).slice(0, 16)) !== pick) farDecides++;
      checkTick(`obs-v2 policy snake ${n} (pick ${pick})`, me, pick, OFFS[pick], dump.prev_off[n]);
    });
  }
  const warn = ctx.console.warn;
  ctx.console.warn = () => {}; // the rejections below warn by design
  const bad = [{ ...v2json, obs_dim: 300, name: 'bad1' }, { ...v2json, obs_dim: V1, name: 'bad2' }, { ...fakePolicy(16, 0), obs_dim: V2, name: 'bad3' }];
  const rejected = bad.filter((j) => { api.loadPolicy(j); return api.policy && api.policy.name === 'fakeV2'; }).length;
  ctx.console.warn = warn;
  v2Ok = loaded && farDecides > 0 && rejected === bad.length;
  v2Note = `; obs-v2 policy ${loaded ? 'loaded' : 'NOT loaded'}, far block decided ${farDecides}/${dump.snakes.length} picks, ${rejected}/${bad.length} malformed widths rejected`;
}
dispFail.slice(0, 8).forEach((s) => console.log(s));
const picks = policyMacroPicks >= 0 ? `; policy.json picked ENCIRCLE for ${policyMacroPicks}/${dump.snakes.length} snakes` : '';
console.log(`steering dispatch via tick(): ${dispN - dispFail.length}/${dispN} ticks applied the expected offset and prevOff (max |diff| ${dispWorst.toExponential(2)}${picks}${v2Note}) ${verdict(dispFail.length === 0 && v2Ok)}`);

// ---------- 5: safety shield ----------
// Every snake of every dumped shield scene is `me`, for 3 cfgs and 16- / 17-steer logits:
//  - t tables, JS vs torch: equal except float boundary cases. A differing cell must be bracketed by JS's own t with the
//    margin nudged by -+eps (t only falls as the margin grows), and those must stay <= 1% of the cells. Candidates on
//    the +-pi seam (offset pi: which way the first step turns depends on how ang + pi - ang rounds, float32 in the sim
//    and torch, float64 here) are not compared with torch but counted apart.
//  - t tables, JS vs the float64 mirror (same rounding as JS, seam included): the same bracket rule on every cell.
//  - choices: (steer, boost, overridden) must equal torch's wherever the two t tables are equal, and the mirror's
//    wherever JS's table equals the mirror's; JS's own greedy pick from the logits must be the dumped (a*, b*). Rows
//    with greedy: false carry a sampled (a*, b*) (not always the argmax: exercises rule 2 on its own).
//  - tick(): a one-layer policy.json whose output is the dumped logits, with cfg.shield, must steer / boost / record
//    exactly what shield() returns for the same snake.
if (!dump.shield) {
  console.log('shield: skipped (dump has no shield scenes: re-run tests/dump_state.py)');
} else if (typeof api.shield !== 'function') {
  console.log(`shield: bot.js exposes no __slitherRL.shield ${verdict(false)}`);
} else {
  const EPS = dump.shield.eps || 0.05, SEAM = dump.shield.ambig || 1e-5;
  const softmaxJS = (xs) => { const m = Math.max(...xs); const p = xs.map((v) => Math.exp(v - m)); const z = p.reduce((a, b) => a + b, 0); return p.map((v) => v / z); };
  const wrapPi = (a) => (((a + Math.PI) % TAU) + TAU) % TAU - Math.PI;
  const norm = (r) => { // { steer, boost 0/1, overridden, t [[t(a, 0), t(a, 1)] per a] }
    let t = r.t;
    if (t && t.length && !Array.isArray(t[0])) t = Array.from({ length: t.length / 2 }, (_, a) => [t[2 * a], t[2 * a + 1]]);
    return { steer: r.steer, boost: r.boost === true || r.boost === 1 ? 1 : 0, overridden: !!r.overridden, t };
  };
  const st = { rows: 0, cells: 0, d1: 0, dn: 0, unexpl: 0, seam: 0, seamDiff: 0, refDiff: 0, refUnexpl: 0, choiceBad: 0,
    choiceBoundary: 0, refChoiceBad: 0, starBad: 0, over: 0, tickN: 0, tickBad: 0 };
  const shown = [];
  const show = (s) => { if (shown.length < 10) shown.push(s); };
  const biasPolicy = (nSteer, bias, cfg) => { // one layer, zero weights: forward() returns exactly `bias` (float32)
    const out = nSteer + 2, inp = 32 * 9 + 10;
    const json = { obs_dim: inp, act_offsets: OFFS, n_steer: nSteer, name: 'shieldtest', cfg: { shield: cfg },
      layers: [{ in: inp, out, w: f32b64(new Array(out * inp).fill(0)), b: f32b64(bias) }] };
    if (nSteer > 16) json.macro = { 16: 'encircle' };
    return json;
  };
  for (const sc of dump.shield.scenes) {
    Object.assign(ctx, { slithers: sc.snakes, grd: sc.grd, flux_grd: sc.flux_grd });
    for (const r of sc.results) {
      const cfg = dump.shield.cfgs[r.cfg];
      api.loadPolicy(fakePolicy(r.n_steer, 0)); // candidate offsets: ACT_OFFSETS, index 16 = ENCIRCLE
      const nudged = [];
      sc.snakes.forEach((me, n) => {
        const logits = sc.steer_logits[n].slice(0, r.n_steer), lb = sc.boost_logits[n];
        const aStar = r.a_star[n], bStar = r.b_star[n];
        const jsA = logits.indexOf(Math.max(...logits)), jsB = 1 / (1 + Math.exp(lb[0] - lb[1])) > 0.5 ? 1 : 0; // = tick()
        if (r.greedy !== false && (jsA !== aStar || jsB !== bStar)) { st.starBad++; show(`  ${sc.name} snake ${n}: JS greedy pick (${jsA}, ${jsB}) vs dumped (${aStar}, ${bStar})`); }
        const probs = softmaxJS(logits);
        const res = norm(api.shield(me, probs, aStar, bStar, cfg));
        const offs = logits.map((_, a) => (a < 16 ? OFFS[a] : api.encircle(me).off));
        const seam = offs.map((o) => Math.abs(Math.abs(wrapPi(o)) - Math.PI) < SEAM);
        let lo = null, hi = null;
        const bracket = (a, b, other) => {
          if (!lo) {
            lo = norm(api.shield(me, probs, aStar, bStar, { ...cfg, margin: cfg.margin + EPS })).t;
            hi = norm(api.shield(me, probs, aStar, bStar, { ...cfg, margin: cfg.margin - EPS })).t;
          }
          return lo[a][b] <= other && other <= hi[a][b];
        };
        let sameTorch = true, sameRef = true;
        for (let a = 0; a < r.n_steer; a++) {
          for (let b = 0; b < 2; b++) {
            const tj = res.t[a][b], tt = r.t[n][a][b], tr = r.t_ref[n][a][b];
            st.cells++;
            if (tj !== tr) {
              sameRef = false; st.refDiff++;
              if (!bracket(a, b, tr)) { st.refUnexpl++; show(`  ${sc.name} cfg ${r.cfg} snake ${n} (a ${a}, b ${b}): js t ${tj}, float64 mirror ${tr}`); }
            }
            if (seam[a]) { st.seam++; if (tj !== tt) { st.seamDiff++; sameTorch = false; } continue; }
            if (tj !== tt) {
              sameTorch = false;
              if (Math.abs(tj - tt) === 1) st.d1++; else st.dn++;
              if (!bracket(a, b, tt)) { st.unexpl++; show(`  ${sc.name} cfg ${r.cfg} n_steer ${r.n_steer} snake ${n} (a ${a}, b ${b}): js t ${tj}, torch ${tt}`); }
            }
          }
        }
        const same = (s, b, o) => res.steer === s && res.boost === b && (o === undefined || res.overridden === o);
        if (!same(r.steer[n], r.boost[n], r.overridden[n])) {
          if (sameTorch) { st.choiceBad++; show(`  ${sc.name} cfg ${r.cfg} n_steer ${r.n_steer} snake ${n}: js (${res.steer}, ${res.boost}, ${res.overridden}) torch (${r.steer[n]}, ${r.boost[n]}, ${r.overridden[n]})`); }
          else st.choiceBoundary++;
        }
        if (sameRef && !same(r.ref_steer[n], r.ref_boost[n])) { st.refChoiceBad++; show(`  ${sc.name} cfg ${r.cfg} n_steer ${r.n_steer} snake ${n}: js (${res.steer}, ${res.boost}) float64 mirror (${r.ref_steer[n]}, ${r.ref_boost[n]})`); }
        st.rows++;
        if (res.overridden) st.over++;
        nudged.push({ me, n, res, offs });
      });
      // tick() with cfg.shield: applies shield()'s choice (offset, boost) and records it (greedy rows: tick() is greedy)
      for (const { me, n, res, offs } of r.greedy === false ? [] : nudged) {
        api.loadPolicy(biasPolicy(r.n_steer, sc.steer_logits[n].slice(0, r.n_steer).concat(sc.boost_logits[n]), cfg));
        let acc = -1;
        Object.assign(ctx, { playing: true, slither: me, xm: 0, ym: 0, setAcceleration: (v) => { acc = v; } });
        tick();
        ctx.playing = false;
        const h = api.history();
        const applied = (((Math.atan2(ctx.ym, ctx.xm) - me.ang + Math.PI) % TAU) + TAU) % TAU - Math.PI;
        const want = offs[res.steer];
        const sh = h.sh ? h.sh[h.n - 1] : undefined;
        st.tickN++;
        if (h.steer[h.n - 1] !== res.steer || acc !== res.boost || h.boost[h.n - 1] !== res.boost || !(adiff(applied, want) < 1e-6)
            || (sh !== undefined && sh !== (res.overridden ? 1 : 0))) {
          st.tickBad++;
          show(`  tick() ${sc.name} cfg ${r.cfg} n_steer ${r.n_steer} snake ${n}: steer ${h.steer[h.n - 1]} boost ${acc} off ${applied.toFixed(5)} sh ${sh}, shield() (${res.steer}, ${res.boost}, off ${want.toFixed(5)}, ${res.overridden})`);
        }
      }
    }
  }
  Object.assign(ctx, { slithers: dump.snakes, grd: dump.grd, flux_grd: dump.flux_grd });
  shown.forEach((s) => console.log(s));
  const cmp = st.cells - st.seam, boundary = st.d1 + st.dn;
  const ok = st.unexpl === 0 && st.refUnexpl === 0 && boundary <= 0.01 * cmp && st.choiceBad === 0 && st.refChoiceBad === 0 && st.starBad === 0 && st.tickBad === 0;
  console.log(`shield t tables vs torch: ${cmp - boundary}/${cmp} cells equal, ${st.d1} off by 1 + ${st.dn} off by more (boundary cases, ` +
    `${st.unexpl} not bracketed by margin -+${EPS} px); ${st.seam} +-pi seam cells not compared (${st.seamDiff} turned the other way); ` +
    `vs float64 mirror: ${st.refDiff} cells differ (${st.refUnexpl} not bracketed)`);
  console.log(`shield choices: ${st.choiceBad} mismatches vs torch where the tables agree (+${st.choiceBoundary} on boundary / seam rows), ` +
    `${st.refChoiceBad} vs the float64 mirror, ${st.starBad} greedy-pick mismatches; ${st.over}/${st.rows} rows overridden; ` +
    `tick() applied shield()'s choice ${st.tickN - st.tickBad}/${st.tickN} ${verdict(ok)}`);
}
// ---------- 6: recorded observations ----------
// history(): one tick of a v1 policy records the full V2-wide observation it built (dim field = V2). takeOpp(): the
// opponent recorder's rows are buildObs(o, snapped previous offset) with SC+4 = the inferred boost, V2 wide.
{
  Object.assign(ctx, env0);
  const dec = (b64, n, dim) => new Float32Array(new Uint8Array(Buffer.from(b64, 'base64')).buffer, 0, n * dim); // aligned copy
  const same = (a, b) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
  const notes = [];
  let ok = true;
  // history
  api.loadPolicy(fakePolicy(16, 3));
  const me0 = dump.snakes[0];
  api.setPrevOff(0.3);
  runTick(me0);
  const h = api.history();
  const hrow = dec(h.obs, h.n, h.dim).subarray((h.n - 1) * h.dim, h.n * h.dim);
  const hOk = h.dim === V2 && same(hrow, api.buildObs(me0, 0.3).f);
  ok = ok && hOk;
  notes.push(`history dim ${h.dim}, last row ${hOk ? '=' : '!='} buildObs`);
  // opponent recorder: `me` = the snake with the most others within 700 px (the recorder's radius) over every dumped
  // scene with bodies (env 0, obs scenes, shield scenes); its scene's snakes are cloned with an id and a wanted heading
  const recFn = (intervals.find((i) => i.ms === 50 && i.fn !== tick) || {}).fn;
  if (typeof recFn !== 'function' || typeof api.takeOpp !== 'function') {
    ok = false;
    notes.push('opponent recorder not found');
  } else {
    const nb = (snakes, me) => snakes.filter((o) => o !== me && Math.hypot(o.xx - me.xx, o.yy - me.yy) < 700).length;
    const cands = [env0, ...obsScenes.slice(1).map((s) => ({ ...env0, slithers: s.snakes, grd: s.grd ?? dump.grd, flux_grd: s.flux_grd ?? dump.flux_grd })),
      ...(dump.shield ? dump.shield.scenes.map((s) => ({ ...env0, slithers: s.snakes, grd: s.grd, flux_grd: s.flux_grd })) : [])];
    let bestSc = env0, bestI = 0, bestN = -1;
    for (const c of cands) c.slithers.forEach((o, i) => { const k = nb(c.slithers, o); if (k > bestN) { bestN = k; bestSc = c; bestI = i; } });
    const snakes = JSON.parse(JSON.stringify(bestSc.slithers)).map((o, i) => ({ ...o, id: i, wang: o.ang + (i % 5 - 2) * 0.2 }));
    const me = snakes[bestI];
    Object.assign(ctx, bestSc, { slithers: snakes, slither: me, playing: true, __slitherRL_rec: true });
    api.takeOpp(); // drain anything left over
    recFn(); recFn(); recFn(); // records on every 2nd tick, once it has seen each snake on the tick before
    const r = api.takeOpp();
    Object.assign(ctx, { playing: false, __slitherRL_rec: false });
    const obs = dec(r.obs, r.n, r.dim);
    const iPb = r.auxCols.indexOf('prev_off_bin'), iB = r.auxCols.indexOf('boost'), iW = r.auxCols.indexOf('win_off');
    const cell = (v) => Math.floor((v - ctx.grd) / 480);
    let rowsOk = 0, winOk = 0;
    for (let i = 0; i < r.n; i++) {
      const o = snakes[r.meta[i][1]];
      const want = api.buildObs(o, r.aux[i][iPb]).f;
      want[SC + 4] = r.aux[i][iB];
      if (same(obs.subarray(i * r.dim, (i + 1) * r.dim), want)) rowsOk++;
      if (iW >= 0 && r.aux[i][iW] === Math.max(Math.abs(cell(o.xx) - cell(me.xx)), Math.abs(cell(o.yy) - cell(me.yy)))) winOk++;
    }
    Object.assign(ctx, env0);
    const rOk = r.n > 0 && r.dim === V2 && rowsOk === r.n && winOk === r.n;
    ok = ok && rOk;
    notes.push(`opponent recorder ${r.n} rows (${bestN} snakes within 700 px), dim ${r.dim}, ${rowsOk}/${r.n} rows = buildObs, ` +
      `aux win_off right ${winOk}/${r.n}`);
  }
  console.log(`records: ${notes.join('; ')} ${verdict(ok)}`);
}
if (failed) process.exitCode = 1;
