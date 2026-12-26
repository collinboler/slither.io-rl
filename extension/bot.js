// The control loop: look at the game, ask the network, steer. Loaded last; starts all timers.
(() => {
  const bot = window.__slitherRL;
  const { TICK_MS } = bot;
  const DEFAULT_BOOST_THRESHOLD = 0.5;
  const RESPAWN_DELAY_MS = 2500;

  // Popup settings, sent by loader.js. shield: 'auto' (up to the policy) | 'on' | 'off'
  bot.settings = { autoRespawn: true, hud: true, greedy: true, boostThreshold: DEFAULT_BOOST_THRESHOLD, boostThresholdSet: false, shield: 'auto', statsReset: 0 };
  bot.life = null; // the current life, or the last one until the next starts (see newLife in recorder.js)
  bot.last = { S: 0, best: 0, off: 0, encircle: false, boost: false, pBoost: 0, ms: 0 }; // latest decision, for the HUD
  let alive = false; // as of the last tick
  let lifeBest = 0; // longest length in this life
  let deadSince = 0;

  function loadPolicy(json) {
    const policy = bot.parsePolicy(json);
    if (!policy) return;
    bot.policy = policy;
    setFastClock(policy.fast ? policy.fast.tick_ms : 0);
    console.log('[slither-rl] policy loaded', bot.policyName());
  }

  const isPlaying = () => !!bot.policy && typeof playing !== 'undefined' && playing && !!window.slither && !slither.dead;

  // Only used by policies without the DECODE rule. The user's slider beats the policy's own threshold.
  function boostThreshold() {
    const { settings, policy } = bot;
    const userSet = settings.boostThresholdSet === true || settings.boostThreshold !== DEFAULT_BOOST_THRESHOLD;
    const own = policy && policy.cfg ? policy.cfg.boostThreshold : undefined;
    return !userSet && Number.isFinite(own) ? own : settings.boostThreshold;
  }

  // The DECODE rule keeps the bot from flickering between two almost equally good choices: it changes direction only
  // for a clearly better one, and once it boosts it does so for at least latch_ms.
  function decode(life, logits, best, pBoost, now) {
    const { on_thr, off_thr, latch_ms, margin } = life.decode;
    const keep = life.steer >= 0 && life.steer < logits.length && !(logits[best] - logits[life.steer] > margin);
    if (!keep) life.steer = best;
    if (!life.boostOn && pBoost > on_thr) {
      life.boostOn = true;
      life.boostSince = now;
    } else if (life.boostOn && now - life.boostSince >= latch_ms && pBoost < off_thr) {
      life.boostOn = false;
    }
    return { steer: life.steer, boost: life.boostOn };
  }

  function decide(life, now) {
    const { policy, settings } = bot, me = slither;
    if (life.lastDecision) bot.countInto(life.dtHist, now - life.lastDecision);
    life.lastDecision = now;
    life.decisions++;

    const { f, S } = bot.buildObs(me);
    const out = Array.from(bot.forward(f.subarray(0, policy.obsDim)));
    const steerLogits = out.slice(0, policy.nSteer), boostLogits = out.slice(policy.nSteer);
    const pBoost = 1 / (1 + Math.exp(boostLogits[0] - boostLogits[1]));

    let steer, boost, decodeChanged = false;
    if (settings.greedy) {
      steer = steerLogits.indexOf(Math.max(...steerLogits));
      boost = pBoost > boostThreshold();
      if (life.decode) {
        const kept = decode(life, steerLogits, steer, pBoost, now);
        decodeChanged = kept.steer !== steer || kept.boost !== boost;
        ({ steer, boost } = kept);
      }
    } else {
      steer = bot.sample(steerLogits);
      boost = bot.sample(boostLogits) === 1;
    }
    if (decodeChanged) life.decodeChanges++;

    const shield = bot.activeShield();
    let shielded = false;
    if (shield) {
      const r = bot.shield(me, bot.softmax(steerLogits), steer, boost ? 1 : 0, shield);
      steer = r.steer;
      boost = r.boost === 1;
      shielded = r.overridden;
      if (shielded) life.steer = steer; // DECODE must not go back to the unsafe choice
    }

    // The game reads the mouse position relative to the screen centre from xm / ym
    const off = bot.steerOffset(steer, me);
    xm = Math.cos(me.ang + off) * 300;
    ym = Math.sin(me.ang + off) * 300;
    setAcceleration(boost ? 1 : 0);
    bot.prevOff = off;

    lifeBest = Math.max(lifeBest, S);
    bot.recordDecision(life, now, { f, steer, off, boost: boost ? 1 : 0, S, t: performance.now(), sh: shielded ? 1 : 0, dec: decodeChanged ? 1 : 0 });
    const ms = performance.now() - now;
    bot.countInto(life.costHist, ms * 10);
    bot.last = { S, best: Math.max(bot.last.best, S), off, encircle: steer >= policy.offsets.length, boost, pBoost, ms };
    bot.recordScene(now, off, boost);
  }

  function startLife(now) {
    const { policy, settings } = bot;
    alive = true;
    lifeBest = 0;
    deadSince = 0;
    bot.life = bot.newLife(now, settings.greedy ? policy.decode : null, policy.fast);
    bot.startScene(now);
  }

  function endLife(now) {
    alive = false;
    bot.life.end = now;
    bot.recordRun(Math.floor(lifeBest));
    bot.endScene(now);
  }

  function respawnWhenReady(now) {
    if (!bot.settings.autoRespawn || !bot.policy || typeof playing === 'undefined' || playing) return;
    if (!deadSince) deadSince = now;
    const ready = window.play_btn && !play_btn.disabled && typeof want_play !== 'undefined' && !want_play;
    if (now - deadSince > RESPAWN_DELAY_MS && ready) {
      deadSince = 0;
      bot.prevOff = 0;
      play_btn.elem.onclick();
    }
  }

  function guarded(fn) { // an error in one tick must not stop the bot
    try { fn(); } catch (e) { console.warn('[slither-rl] tick error', e); }
  }

  // Every 50 ms: notices the start and end of a life, and makes the decisions unless the fast clock does.
  function tick() {
    guarded(() => {
      const now = performance.now();
      if (!isPlaying()) {
        if (alive) endLife(now);
        respawnWhenReady(now);
        return;
      }
      if (!alive) startLife(now);
      if (!(bot.life.fast && bot.life.decisions > 0 && fastTimer)) decide(bot.life, now);
    });
  }

  // Policies with cfg.fast decide more often than the 50 ms they were trained at, to react sooner.
  let fastTimer = 0, fastMs = 0;
  function setFastClock(ms) { // 0 = off
    if (ms === fastMs) return;
    if (fastTimer) clearInterval(fastTimer);
    fastTimer = ms ? setInterval(tickFast, ms) : 0;
    fastMs = ms;
  }
  function tickFast() {
    guarded(() => {
      const { life } = bot;
      if (!alive || !life.fast || !isPlaying()) return;
      const now = performance.now();
      if (life.lastDecision && now - life.lastDecision < Math.min(0.6 * life.tickMs, 5)) return; // tick() just decided
      decide(life, now);
    });
  }

  // Chrome pauses a hidden tab's animation frames, which run the whole game, and slows its timers to one per second.
  // Workers are not slowed, so while the tab is hidden a worker's messages drive both the game and the bot.
  function keepRunningWhenHidden() {
    const realRaf = window.requestAnimationFrame.bind(window);
    let pending = 0;
    window.raf = (cb) => { // the game schedules its loop (oef) with raf: calling oef ourselves must not start a second one
      if (!pending) pending = realRaf((t) => { pending = 0; cb(t); });
    };
    try {
      const src = 'setInterval(() => postMessage(0), 20);';
      const worker = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
      let lastTick = 0;
      worker.onmessage = () => {
        if (!document.hidden) return;
        try { if (typeof oef === 'function') oef(); } catch (e) { /* the game's own error */ }
        const now = performance.now();
        if (now - lastTick >= TICK_MS) { lastTick = now; tick(); }
        if (fastTimer) tickFast();
      };
    } catch (e) {
      console.warn('[slither-rl] the bot will pause while the tab is hidden', e);
    }
  }

  Object.assign(bot, { loadPolicy, isPlaying, boostThreshold });
  Object.defineProperty(bot, 'factors', { // which rules are on in this life; null when the policy uses neither
    get: () => (bot.life && (bot.life.decode || bot.life.fast) ? { decode: bot.life.decode ? 1 : 0, fast: bot.life.fast ? 1 : 0 } : null),
  });

  setInterval(tick, TICK_MS);
  setInterval(bot.updateHud, 200);
  setInterval(() => { try { bot.recordOpponents(); } catch (e) { /* try again next time */ } }, TICK_MS);
  keepRunningWhenHidden();

  // The real mouse must not steer while the bot does
  for (const type of ['mousemove', 'mousedown', 'mouseup', 'touchmove', 'touchstart']) {
    window.addEventListener(type, (e) => { if (isPlaying()) e.stopImmediatePropagation(); }, true);
  }

  window.addEventListener('message', (e) => { // from loader.js
    if (e.source !== window || !e.data || e.data.source !== 'slither-rl-ext') return;
    if (e.data.type === 'policy') loadPolicy(e.data.policy);
    if (e.data.type === 'settings') {
      bot.settings = { ...bot.settings, ...e.data.settings };
      bot.resetStats(bot.settings.statsReset);
    }
  });
  window.postMessage({ source: 'slither-rl-page', type: 'ready' }, '*');
})();
