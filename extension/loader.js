// Passes policy.json and the popup's settings on to bot.js. bot.js runs inside the page, to reach the game's variables,
// and has no access to the extension's own files and storage; this script has.
// DEFAULTS is the same as in popup.js.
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
