// Shared constants and small helpers that describe the slither.io client and its physics.
// Loaded first. All page scripts of the extension share one object, window.__slitherRL.
//
// The game keeps its state in page globals; the ones used here are
//   slither, slithers    our snake, and every snake the client knows about (ours included)
//   foods                food items, with holes and eaten ones
//   grd, flux_grd        the arena is a circle of radius flux_grd centred on (grd, grd)
//   fpsls, fmlts         the game's tables for turning body segments into length
// and on a snake: xx / yy head position, ang heading, wang wanted heading, sp speed, sc body scale, sct segments,
// rsc our segments that are still to be added, fam growth towards the next segment, md boosting (our snake only),
// pts body points from tail to head.
(() => {
  const bot = (window.__slitherRL = {});

  bot.EXT_VERSION = '0.1.17'; // = manifest.json version
  bot.TICK_MS = 50; // one step of the training simulator

  // Values below match train/sim.py
  const TAU = Math.PI * 2;
  const STEP_S = 0.05; // simulator step in seconds
  const PX_PER_SPEED = 31.25; // px per second for each unit of server speed
  const BOOST_SPEED = 14;
  const BODY_RADIUS = 14.5, HEAD_RADIUS = 8; // px at body scale 1
  const MAX_SEGMENTS = 430; // length still grows after this, the body does not
  const MAX_POINTS = 400; // body points read per snake
  const MIN_BOOST_LENGTH = 11; // the game refuses to boost below this

  const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

  function wrapAngle(a) { // into [-pi, pi)
    a = (a + Math.PI) % TAU;
    return (a < 0 ? a + TAU : a) - Math.PI;
  }

  // Length shown by the game. pending: segments the client has not added yet.
  function lengthOf(snake, pending = 0) {
    const sct = Math.min(snake.sct + pending, fpsls.length - 1);
    return 15 * (fpsls[sct] + snake.fam / fmlts[sct] - 1) - 5;
  }
  const ownLength = (me) => Math.max(lengthOf(me, me.rsc || 0), 10);
  const otherLength = (snake) => Math.max(lengthOf(snake), 10);

  // The body points that count, from head to tail. "dying" points are only an animation.
  function bodyPoints(snake) {
    const { pts } = snake, most = Math.min(snake.sct, MAX_POINTS), out = [];
    for (let i = pts.length - 1; i >= 0 && out.length < most; i--) if (!pts[i].dying) out.push(pts[i]);
    return out;
  }

  const arenaRadius = () => (typeof flux_grd === 'number' && flux_grd > 0 ? flux_grd : grd * 0.98);
  const cruiseSpeed = (scale) => 5.39 + 0.4 * scale;
  const turnFactor = (scale) => 0.13 + 0.87 * Math.pow((7 - scale) / 6, 2); // big snakes turn more slowly

  // Float32Arrays of equal length -> base64 of all of them in a row (little-endian)
  function packRows(rows, width) {
    const all = new Float32Array(rows.length * width);
    rows.forEach((row, i) => all.set(row, i * width));
    const bytes = new Uint8Array(all.buffer);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 8192) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
    return btoa(bin);
  }

  Object.assign(bot, {
    TAU, STEP_S, PX_PER_SPEED, BOOST_SPEED, BODY_RADIUS, HEAD_RADIUS, MAX_SEGMENTS, MIN_BOOST_LENGTH,
    clamp01, wrapAngle, lengthOf, ownLength, otherLength, bodyPoints, arenaRadius, cruiseSpeed, turnFactor, packRows,
  });
})();
