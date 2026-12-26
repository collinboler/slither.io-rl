// The text overlay in the top left corner, and the run statistics it shows (kept in this browser only).
(() => {
  const bot = window.__slitherRL;
  const STATS_KEY = 'slitherRL_runStats_v1'; // localStorage: { policy name: { n, sum, top, last } }

  function loadStats() {
    try {
      const stats = JSON.parse(localStorage.getItem(STATS_KEY) || '{}');
      return stats && typeof stats === 'object' ? stats : {};
    } catch (e) { return {}; }
  }
  function saveStats(stats) { try { localStorage.setItem(STATS_KEY, JSON.stringify(stats)); } catch (e) { /* storage blocked */ } }

  function recordRun(length) { // length: the longest reached in the life that ended
    if (!bot.policy || !(length > 0)) return;
    const stats = loadStats(), r = stats[bot.policyName()] || { n: 0, sum: 0, top: 0 };
    stats[bot.policyName()] = { n: r.n + 1, sum: r.sum + length, top: Math.max(r.top, length), last: length };
    saveStats(stats);
  }

  // requestedAt: when the popup's reset button was last clicked. It arrives with every settings message, so
  // remember which click was already handled.
  function resetStats(requestedAt) {
    if (requestedAt > 0 && (loadStats()._resetAt || 0) < requestedAt) saveStats({ _resetAt: requestedAt });
  }

  const box = document.createElement('div');
  box.style.cssText = 'position:fixed;left:12px;top:12px;z-index:2147483647;font:12px/1.4 ui-monospace,Menlo,monospace;' +
    'color:#d8ffe0;background:rgba(10,14,22,.72);padding:6px 9px;border-radius:8px;pointer-events:none;white-space:pre';
  document.documentElement.appendChild(box);

  function hudText() {
    const { policy, last, life } = bot;
    if (!policy) return 'RL bot: loading policy…';
    const shield = bot.activeShield();
    let title = `RL bot: ON  ${bot.policyName()}`;
    if (policy.ext) title += `  ext ${policy.ext}`;
    if (policy.nSteer > policy.offsets.length) title += '  +encircle';
    if (policy.obsDim > bot.NEAR_DIM) title += '  +far';
    if (shield) title += `  +shield ${shield.horizon}s`;
    const lines = [title];

    if (bot.isPlaying()) {
      let length = `len ${Math.floor(last.S)}  best ${Math.floor(last.best)}`;
      if (shield && life && life.rows.length) {
        const changed = life.rows.filter((r) => r.sh).length;
        length += `  shield ${Math.round((100 * changed) / life.rows.length)}%`;
      }
      const steer = `steer ${last.off >= 0 ? '+' : ''}${last.off.toFixed(2)}${last.encircle ? ' ENC' : ''}`;
      const boost = `${last.boost ? 'BOOST' : 'boost'} ${(last.pBoost * 100).toFixed(0)}%`;
      lines.push(length, `${steer}  ${boost}  ${last.ms.toFixed(1)}ms`);
    }
    const r = loadStats()[bot.policyName()];
    if (r && r.n) lines.push(`runs ${r.n}  avg ${Math.round(r.sum / r.n)}  top ${Math.floor(r.top)}`);
    return lines.join('\n');
  }

  function updateHud() {
    box.style.display = bot.settings.hud ? 'block' : 'none';
    if (bot.settings.hud) box.textContent = hudText();
  }

  Object.assign(bot, { recordRun, resetStats, updateHud });
})();
