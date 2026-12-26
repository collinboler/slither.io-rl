// Optional safety shield: simulates every possible choice a fraction of a second ahead and replaces one that would
// crash. Off unless the popup or the policy's cfg.shield turns it on. Same rules as train/shield.py.
(() => {
  const bot = window.__slitherRL;
  const { STEP_S, PX_PER_SPEED, BOOST_SPEED, BODY_RADIUS, HEAD_RADIUS, MIN_BOOST_LENGTH } = bot;
  const { wrapAngle, ownLength, bodyPoints, arenaRadius, cruiseSpeed, turnFactor } = bot;

  const DEFAULTS = { horizon: 0.6, margin: 6 }; // seconds ahead, extra px around obstacles (also in popup.js)
  const MAX_STEPS = 100; // keeps a bad cfg from freezing the page
  const MAX_ACCEL = 17 * STEP_S; // speed units per step
  const TURN_RATE = 0.033 * 125; // radians per second for the smallest snake

  function roundHalfEven(x) { // Python's round(), so both sides look equally many steps ahead
    const low = Math.floor(x), rest = x - low;
    if (rest !== 0.5) return rest > 0.5 ? low + 1 : low;
    return low % 2 === 0 ? low : low + 1;
  }

  function shieldParams(cfg) {
    const c = cfg && typeof cfg === 'object' ? cfg : {};
    const horizon = Number.isFinite(c.horizon) && c.horizon >= 0 ? c.horizon : DEFAULTS.horizon;
    const margin = Number.isFinite(c.margin) ? c.margin : DEFAULTS.margin;
    return { horizon, margin, steps: Math.min(roundHalfEven(horizon / STEP_S), MAX_STEPS) };
  }

  // The settings in force, or null when the shield is off. Popup setting "auto" leaves it to the policy.
  function activeShield() {
    const mode = bot.settings.shield;
    if (!bot.policy || mode === 'off') return null;
    const own = bot.policy.cfg ? bot.policy.cfg.shield : null;
    const policyWantsIt = own === true || (!!own && typeof own === 'object');
    return mode === 'on' || policyWantsIt ? shieldParams(own) : null;
  }

  // Everything our head could hit within the horizon: body points stay put, heads move straight on.
  // Leaving out what is too far away changes no result, it only saves time.
  function findObstacles(me, margin, steps) {
    const ourReach = steps * Math.max(BOOST_SPEED, Number.isFinite(me.sp) ? me.sp : 0) * PX_PER_SPEED * STEP_S;
    const found = [];
    for (const o of slithers) {
      if (o === me || o.dead) continue;
      const hit = BODY_RADIUS * o.sc + HEAD_RADIUS * me.sc + margin;
      if (!(hit > 0)) continue;
      const hit2 = hit * hit;
      const add = (p, vx, vy, reach) => {
        const dx = p.xx - me.xx, dy = p.yy - me.yy;
        if (dx * dx + dy * dy <= reach * reach) found.push({ x: p.xx, y: p.yy, vx, vy, hit2 });
      };
      for (const p of [o, ...bodyPoints(o)]) add(p, 0, 0, ourReach + hit);
      const v = o.sp * PX_PER_SPEED * STEP_S; // px per step
      add(o, Math.cos(o.ang) * v, Math.sin(o.ang) * v, ourReach + hit + steps * Math.abs(v));
    }
    return found;
  }

  // Steers our head towards heading + off for `steps` steps, with the simulator's physics.
  // Returns the first step that hits something, or steps + 1 when none does.
  function firstHit(me, off, boost, obstacles, steps) {
    const targetHeading = me.ang + off, targetSpeed = boost ? BOOST_SPEED : cruiseSpeed(me.sc);
    const turn = turnFactor(me.sc), R = arenaRadius(), centre = grd;
    let x = me.xx, y = me.yy, heading = me.ang, speed = me.sp;
    for (let k = 1; k <= steps; k++) {
      const dv = targetSpeed - speed;
      speed += dv > MAX_ACCEL ? MAX_ACCEL : dv < -MAX_ACCEL ? -MAX_ACCEL : dv;
      const maxTurn = TURN_RATE * turn * Math.min(speed / 4.8, 1) * STEP_S;
      const da = wrapAngle(targetHeading - heading);
      heading += da > maxTurn ? maxTurn : da < -maxTurn ? -maxTurn : da;
      const v = speed * PX_PER_SPEED * STEP_S;
      x += Math.cos(heading) * v;
      y += Math.sin(heading) * v;
      const wx = x - centre, wy = y - centre;
      if (Math.sqrt(wx * wx + wy * wy) > R) return k;
      for (const o of obstacles) {
        const dx = o.x + o.vx * k - x, dy = o.y + o.vy * k - y;
        if (dx * dx + dy * dy < o.hit2) return k;
      }
    }
    return steps + 1;
  }

  // probs: the network's steering probabilities; wantSteer, wantBoost (0 / 1): its choice.
  // t[a][b] in the result: first step at which steering a with boost b hits something.
  function shield(me, probs, wantSteer, wantBoost, cfg) {
    const { margin, steps } = shieldParams(cfg);
    const obstacles = findObstacles(me, margin, steps);
    const canBoost = ownLength(me) > MIN_BOOST_LENGTH;
    const t = Array.from(probs, (_, a) => {
      const off = bot.steerOffset(a, me);
      const plain = firstHit(me, off, 0, obstacles, steps);
      return [plain, canBoost ? firstHit(me, off, 1, obstacles, steps) : plain];
    });
    const [steer, boost] = choose(t, probs, wantSteer, wantBoost, steps);
    return { steer, boost, overridden: steer !== wantSteer || boost !== wantBoost, t };
  }

  // Keep the network's choice if it is safe; else the same steering without boost; else the most likely safe steering,
  // preferably without boost; else whatever crashes last.
  function choose(t, probs, wantSteer, wantBoost, steps) {
    const safe = (a, b) => t[a][b] > steps;
    if (safe(wantSteer, wantBoost)) return [wantSteer, wantBoost];
    if (safe(wantSteer, 0)) return [wantSteer, 0];
    for (const b of [0, 1]) {
      let best = -1;
      for (let a = 0; a < t.length; a++) if (safe(a, b) && (best < 0 || probs[a] > probs[best])) best = a;
      if (best >= 0) return [best, b];
    }
    let steer = 0, boost = 0;
    for (const b of [0, 1]) {
      for (let a = 0; a < t.length; a++) {
        const later = t[a][b] - t[steer][boost];
        if (later > 0 || (later === 0 && probs[a] > probs[steer])) { steer = a; boost = b; }
      }
    }
    return [steer, boost];
  }

  Object.assign(bot, { shield, activeShield });
})();
