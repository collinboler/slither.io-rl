// = loader.js DEFAULTS. boostThresholdSet: the user moved the slider (it then beats the policy's cfg.boostThreshold);
// shield: 'auto' (on iff policy.json has cfg.shield) | 'on' | 'off'; statsReset: time of the last "Reset run stats" click
const DEFAULTS = { autoRespawn: true, hud: true, greedy: true, boostThreshold: 0.5, boostThresholdSet: false, shield: 'auto', statsReset: 0 };
const TOGGLES = ['autoRespawn', 'greedy', 'hud'];
const SHIELD_DEFAULTS = { horizon: 0.6, margin: 6 }; // = bot.js SHIELD_DEFAULTS

const pct = (v) => `${Math.round(Number(v) * 100)}%`;
const save = async (obj) => {
  try { await chrome.storage.sync.set(obj); } catch (err) { console.error(err); }
};

// deploy settings bundled with the policy: policy.json "cfg" = {shield: {horizon, margin}, boostThreshold}
async function policyCfg() {
  try {
    const res = await fetch(chrome.runtime.getURL('policy.json'));
    const cfg = (await res.json()).cfg;
    return cfg && typeof cfg === 'object' ? cfg : {};
  } catch (err) {
    return {};
  }
}

async function init() {
  try {
    const s = await chrome.storage.sync.get(DEFAULTS);
    for (const key of TOGGLES) {
      const box = document.getElementById(key);
      box.checked = s[key];
      box.addEventListener('change', () => save({ [key]: box.checked }));
    }
    const cfg = await policyCfg();

    // boost threshold: the policy's cfg.boostThreshold applies until the user moves the slider (same rule as bot.js)
    const slider = document.getElementById('boostThreshold');
    const out = document.getElementById('boostThresholdOut');
    const note = document.getElementById('boostNote');
    const noteText = document.getElementById('boostNoteText');
    const reset = document.getElementById('boostReset');
    const policyThr = Number.isFinite(cfg.boostThreshold) ? cfg.boostThreshold : null;
    let thr = s.boostThreshold;
    let userSet = s.boostThresholdSet === true || thr !== DEFAULTS.boostThreshold;
    const showBoost = () => {
      const fromPolicy = !userSet && policyThr !== null;
      const v = fromPolicy ? policyThr : thr;
      slider.value = v;
      out.textContent = pct(v);
      note.hidden = policyThr === null;
      reset.hidden = !userSet;
      if (policyThr !== null) noteText.textContent = fromPolicy ? 'Set by the loaded policy.' : `The loaded policy suggests ${pct(policyThr)}.`;
    };
    showBoost();
    slider.addEventListener('input', () => { out.textContent = pct(slider.value); });
    slider.addEventListener('change', () => {
      thr = Number(slider.value);
      userSet = true;
      showBoost();
      save({ boostThreshold: thr, boostThresholdSet: true });
    });
    reset.addEventListener('click', () => {
      thr = DEFAULTS.boostThreshold;
      userSet = false;
      showBoost();
      save({ boostThreshold: thr, boostThresholdSet: false });
    });

    // safety shield mode
    const pc = cfg.shield;
    let policyShield = null; // = bot.js activeShield() / shieldParams(): invalid or missing fields take the defaults
    if (pc === true || (!!pc && typeof pc === 'object')) {
      const c = typeof pc === 'object' ? pc : {};
      policyShield = {
        horizon: Number.isFinite(c.horizon) && c.horizon >= 0 ? c.horizon : SHIELD_DEFAULTS.horizon,
        margin: Number.isFinite(c.margin) ? c.margin : SHIELD_DEFAULTS.margin,
      };
    }
    const shieldNote = document.getElementById('shieldNote');
    const radios = [...document.querySelectorAll('input[name="shield"]')];
    const mode = ['auto', 'on', 'off'].includes(s.shield) ? s.shield : 'auto';
    const showShield = (m) => {
      const p = policyShield || SHIELD_DEFAULTS;
      const desc = `looks ${p.horizon} s ahead, ${p.margin} px margin`;
      shieldNote.textContent = m === 'off' ? 'Off: the AI\'s moves are never changed.'
        : m === 'on' ? `On: ${desc}.`
        : policyShield ? `Auto: the loaded policy turns it on (${desc}).` : 'Auto: the loaded policy does not use it, so it is off.';
    };
    for (const r of radios) {
      r.checked = r.value === mode;
      r.addEventListener('change', () => {
        if (!r.checked) return;
        showShield(r.value);
        save({ shield: r.value });
      });
    }
    showShield(mode);

    // run stats (HUD: runs / avg / top per model) live in the game page; this asks the page to clear them
    const resetStats = document.getElementById('resetStats');
    resetStats.addEventListener('click', async () => {
      await save({ statsReset: Date.now() });
      resetStats.textContent = 'Run stats cleared';
      resetStats.disabled = true;
    });
  } catch (err) {
    console.error('[slither-rl] popup init failed', err);
  }
}
init();
