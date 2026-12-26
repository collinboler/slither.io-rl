// Turns the game state into the 401 numbers the network reads. Must match SlitherSim.obs() in train/sim.py exactly
// (checked by tests/parity.mjs).
//
// Directions are relative to our heading and split into sectors, with sector 0 straight ahead.
//   Near block, 298 numbers: 9 features x 32 sectors, then 10 scalars. Looks out to 1500 px.
//   Far block, 103 numbers: 6 features x 16 sectors, then 7 scalars. Looks out to 3000 px.
// Most features are a closeness: 1 when touching, falling to 0 at the edge of their range.
(() => {
  const bot = window.__slitherRL;
  const { TAU, BODY_RADIUS, BOOST_SPEED, MAX_SEGMENTS, MIN_BOOST_LENGTH } = bot;
  const { clamp01, ownLength, otherLength, bodyPoints, arenaRadius, turnFactor } = bot;

  const SECTORS = 32, FAR_SECTORS = 16;
  const NEAR_RANGE = 400, RANGE = 1500, OWN_RANGE = 600, NEAR_FOOD_RANGE = 300, FAR_RANGE = 3000; // px
  const OWN_SKIP = 6; // our first body points are always right behind the head: not an obstacle
  const RING_RADII = [600, 1200, 2400]; // how surrounded are we, at three distances

  // The server only sends the 7 x 7 map cells around our head. The far block ignores anything outside them, because
  // whether the client still remembers it is a matter of chance.
  const CELL = 480, CELLS_AROUND = 3;

  // Where each feature starts
  const BODY_NEAR = 0, BODY = 32, HEAD = 64, THREAT = 96, BIGGER = 128, FOOD_NEAR = 160, FOOD = 192, WALL = 224, OWN = 256;
  const SCALARS = 288;
  const NEAR_DIM = SCALARS + 10; // 298
  const FAR_BODY = NEAR_DIM, FAR_HEAD = FAR_BODY + 16, FAR_BIGGER = FAR_BODY + 32, FAR_MASS = FAR_BODY + 48;
  const FAR_FOOD = FAR_BODY + 64, FAR_WALL = FAR_BODY + 80, FAR_SCALARS = FAR_BODY + 96;
  const OBS_DIM = FAR_SCALARS + 7; // 401
  const BOOST_INPUT = SCALARS + 4; // "is boosting" (the recorder fills it in for other snakes)

  // Sector (out of n) of the direction `angle` seen from a snake heading `heading`
  function sectorOf(angle, heading, n) {
    let rel = angle - heading + Math.PI / n;
    rel = ((rel % TAU) + TAU) % TAU;
    return Math.min(Math.floor(rel / (TAU / n)), n - 1);
  }

  const mapCell = (v) => Math.floor((v - grd) / CELL);

  function raise(f, i, v) { if (v > f[i]) f[i] = v; }

  // Longest run of empty sectors, going round the circle, as a share of the circle
  function widestGap(occupied) {
    let best = 0, run = 0;
    for (let i = 0; i < 2 * SECTORS && best < SECTORS; i++) {
      if (occupied[i % SECTORS]) run = 0;
      else if (++run > best) best = run;
    }
    return Math.min(best, SECTORS) / SECTORS;
  }

  // Observation of snake `me`: { f: Float32Array(401), S: its length }.
  // prevOff: the heading offset chosen at the previous decision (default: ours).
  // seen (tests only): receives the snakes and the food indices that lie inside the window.
  function buildObs(me, prevOff = bot.prevOff, seen) {
    const f = new Float32Array(OBS_DIM);
    const S = ownLength(me);
    const centre = grd; // looking up a page global is slow, and inWindow runs thousands of times
    const cx = mapCell(me.xx), cy = mapCell(me.yy);
    const view = {
      me, S, seen, hx: me.xx, hy: me.yy, heading: me.ang,
      inWindow: (x, y) => Math.abs(Math.floor((x - centre) / CELL) - cx) <= CELLS_AROUND
        && Math.abs(Math.floor((y - centre) / CELL) - cy) <= CELLS_AROUND,
    };
    if (seen) { seen.known = []; seen.knownFood = []; }
    addSnakes(f, view);
    addOwnBody(f, view);
    addFood(f, view);
    const toWall = addWall(f, view);
    addScalars(f, view, toWall, prevOff);
    return { f, S };
  }

  function addSnakes(f, { me, S, seen, hx, hy, heading, inWindow }) {
    const mass = new Float64Array(FAR_SECTORS); // body points per far sector
    const rings = RING_RADII.map(() => new Uint8Array(SECTORS)); // sectors holding a body point closer than the radius
    let count = 0, totalLength = 0;

    for (const o of slithers) {
      if (o === me || o.dead) continue;
      const points = bodyPoints(o);
      points.unshift(o); // the head counts as a body point too
      const known = points.some((p) => inWindow(p.xx, p.yy));
      const radius = BODY_RADIUS * o.sc;

      for (const p of points) {
        const dx = p.xx - hx, dy = p.yy - hy;
        const reach = Math.sqrt(dx * dx + dy * dy) - radius;
        const inFar = known && reach < FAR_RANGE, inNear = reach <= RANGE;
        if (!inFar && !inNear) continue;
        const d = Math.max(0, reach);
        const angle = Math.atan2(dy, dx), s = sectorOf(angle, heading, SECTORS);
        if (inNear) {
          raise(f, BODY_NEAR + s, clamp01(1 - d / NEAR_RANGE));
          raise(f, BODY + s, clamp01(1 - d / RANGE));
        }
        if (inFar) {
          const fs = sectorOf(angle, heading, FAR_SECTORS);
          raise(f, FAR_BODY + fs, 1 - d / FAR_RANGE);
          mass[fs]++;
          for (let i = 0; i < 3; i++) if (d < RING_RADII[i]) rings[i][s] = 1;
        }
      }

      const dx = o.xx - hx, dy = o.yy - hy;
      const d = Math.sqrt(dx * dx + dy * dy), angle = Math.atan2(dy, dx);
      const length = otherLength(o);
      const sizeDivisor = 1 + Math.exp(-Math.log(length / S)); // 1 for a giant, 2 for our size, large for a small snake
      const near = clamp01(1 - d / RANGE);
      if (near > 0) {
        const s = sectorOf(angle, heading, SECTORS);
        const facingUs = Math.max(0, Math.cos(o.ang - Math.atan2(-dy, -dx)));
        raise(f, HEAD + s, near);
        raise(f, THREAT + s, near * facingUs * (o.sp / BOOST_SPEED));
        raise(f, BIGGER + s, near / sizeDivisor);
      }
      if (known) {
        if (seen) seen.known.push(o);
        count++;
        totalLength += length;
        if (d < FAR_RANGE) {
          const fs = sectorOf(angle, heading, FAR_SECTORS), far = 1 - d / FAR_RANGE;
          raise(f, FAR_HEAD + fs, far);
          raise(f, FAR_BIGGER + fs, far / sizeDivisor);
        }
      }
    }

    mass.forEach((n, s) => { f[FAR_MASS + s] = Math.min(1, Math.log1p(n) / 6); });
    rings.forEach((ring, i) => { f[FAR_SCALARS + i] = ring.reduce((a, b) => a + b, 0) / SECTORS; });
    f[FAR_SCALARS + 3] = widestGap(rings[1]);
    f[FAR_SCALARS + 4] = widestGap(rings[2]);
    f[FAR_SCALARS + 5] = Math.min(1, count / 50);
    f[FAR_SCALARS + 6] = Math.min(1, Math.log1p(totalLength / S) / 5);
  }

  // Hitting our own body is harmless in this game, but it shows the network how it is curled up
  function addOwnBody(f, { me, hx, hy, heading }) {
    for (const p of bodyPoints(me).slice(OWN_SKIP - 1)) {
      const dx = p.xx - hx, dy = p.yy - hy;
      const d = Math.max(0, Math.sqrt(dx * dx + dy * dy) - BODY_RADIUS * me.sc);
      const v = clamp01(1 - d / OWN_RANGE);
      if (v > 0) raise(f, OWN + sectorOf(Math.atan2(dy, dx), heading, SECTORS), v);
    }
  }

  function addFood(f, { seen, hx, hy, heading, inWindow }) {
    const near = new Float32Array(SECTORS), mid = new Float32Array(SECTORS), far = new Float64Array(FAR_SECTORS);
    for (let i = 0; i < foods.length; i++) {
      const food = foods[i];
      if (!food || food.eaten) continue;
      if (seen && inWindow(food.xx, food.yy)) seen.knownFood.push(i);
      const dx = food.xx - hx, dy = food.yy - hy;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d >= FAR_RANGE) continue;
      const value = (food.sz * food.sz) / 10, angle = Math.atan2(dy, dx);
      if (d < NEAR_FOOD_RANGE) near[sectorOf(angle, heading, SECTORS)] += value;
      else if (d < RANGE) mid[sectorOf(angle, heading, SECTORS)] += value * (1 - d / RANGE);
      else if (inWindow(food.xx, food.yy)) far[sectorOf(angle, heading, FAR_SECTORS)] += value * (1 - d / FAR_RANGE);
    }
    near.forEach((v, s) => { f[FOOD_NEAR + s] = Math.log1p(v / 5); });
    mid.forEach((v, s) => { f[FOOD + s] = Math.log1p(v / 20); });
    far.forEach((v, s) => { f[FAR_FOOD + s] = Math.log1p(v / 20); });
  }

  // Closeness of the border along each sector's centre line. Returns our distance to the nearest border point.
  function addWall(f, { hx, hy, heading }) {
    const R = arenaRadius();
    const px = hx - grd, py = hy - grd, pp = px * px + py * py;
    const distanceAlong = (a) => {
      const pu = px * Math.cos(a) + py * Math.sin(a);
      return -pu + Math.sqrt(Math.max(0, pu * pu - (pp - R * R)));
    };
    for (let s = 0; s < SECTORS; s++) f[WALL + s] = clamp01(1 - distanceAlong(heading + (s * TAU) / SECTORS) / RANGE);
    for (let s = 0; s < FAR_SECTORS; s++) f[FAR_WALL + s] = clamp01(1 - distanceAlong(heading + (s * TAU) / FAR_SECTORS) / FAR_RANGE);
    return R - Math.sqrt(pp);
  }

  function addScalars(f, { me, S }, toWall, prevOff) {
    const segments = me.sct + (me.rsc || 0);
    f.set([
      Math.log(S) / 10,
      me.sc / 6,
      Math.min(segments, MAX_SEGMENTS) / MAX_SEGMENTS,
      me.sp / BOOST_SPEED,
      me.md ? 1 : 0, // BOOST_INPUT
      S > MIN_BOOST_LENGTH ? 1 : 0,
      turnFactor(me.sc),
      clamp01(1 - toWall / RANGE),
      Math.sin(prevOff),
      Math.cos(prevOff),
    ], SCALARS);
  }

  Object.assign(bot, {
    prevOff: 0, setPrevOff: (v) => { bot.prevOff = v; },
    buildObs, mapCell, OBS_DIM, NEAR_DIM, BOOST_INPUT,
    dims: { v1: NEAR_DIM, v2: OBS_DIM, far: OBS_DIM - NEAR_DIM, farK: FAR_SECTORS }, // read by the tests
  });
})();
