// Isolated-world bridge: loads the policy + settings and relays them to bot.js in the page.
// = popup.js DEFAULTS (only these keys are relayed to bot.js); shield: 'auto' | 'on' | 'off'
const DEFAULTS = { autoRespawn: true, hud: true, greedy: true, boostThreshold: 0.5, boostThresholdSet: false, shield: 'auto', statsReset: 0 };
let policyPromise = null;

async function getPolicy() {
  policyPromise ??= (async () => {
    const res = await fetch(chrome.runtime.getURL('policy.json'));
    if (!res.ok) throw new Error(`policy.json: HTTP ${res.status}`);
    return { ...(await res.json()), ext: chrome.runtime.getManifest().version };
  })();
  return policyPromise;
}

async function sendAll() {
  try {
    const settings = await chrome.storage.sync.get(DEFAULTS);
    window.postMessage({ source: 'slither-rl-ext', type: 'settings', settings }, '*');
    const policy = await getPolicy();
    window.postMessage({ source: 'slither-rl-ext', type: 'policy', policy }, '*');
  } catch (err) {
    console.error('[slither-rl] failed to load policy/settings', err);
  }
}

window.addEventListener('message', async (e) => {
  if (e.source !== window || !e.data || e.data.source !== 'slither-rl-page') return;
  if (e.data.type === 'ready') await sendAll();
  if (e.data.type === 'set' && e.data.settings) {
    const allowed = Object.fromEntries(Object.entries(e.data.settings).filter(([k, v]) => k in DEFAULTS && typeof v === 'boolean'));
    try { await chrome.storage.sync.set(allowed); } catch (err) { console.error('[slither-rl]', err); }
  }
});

chrome.storage.onChanged.addListener(async (changes, area) => {
  if (area !== 'sync') return;
  const settings = await chrome.storage.sync.get(DEFAULTS);
  window.postMessage({ source: 'slither-rl-ext', type: 'settings', settings }, '*');
});

sendAll();
