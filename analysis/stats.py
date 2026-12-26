"""Reproduces the statistics the paper computes itself. Run: python stats.py   (numpy, scipy)"""
import collections, json, os
import numpy as np
from scipy.stats import norm, spearmanr
from data import MODELS
here = os.path.dirname(os.path.abspath(__file__))
rec = json.load(open(os.path.join(here, "games.json")))
g = collections.defaultdict(list)
for r in rec: g[r["label"]].append(r)
rng = np.random.default_rng(0)
# 1. same policy before / after the tester rendering fix
FIX = "2026-10-15 23:00:00"
a = np.array([r["max_len"] for r in g["rel_v5_u600"] if r["t"] < FIX], float); b = np.array([r["max_len"] for r in g["rel_v5_u600"] if r["t"] >= FIX], float)
d = rng.choice(b, (20000, len(b))).mean(1) - rng.choice(a, (20000, len(a))).mean(1)
print(f"harness fix: {len(a)} games {a.mean():.0f} (median {np.median(a):.0f}) -> {len(b)} games {b.mean():.0f} (median {np.median(b):.0f}); diff 95% CI {np.percentile(d,[2.5,97.5]).round()}")
# 2. dispersion of the game score
x = np.array([r["max_len"] for u in ("u200", "u500", "u600") for r in g["rel_v11_" + u]], float); mu, cv = x.mean(), x.std(ddof=1) / x.mean()
print(f"reference games n={len(x)} mean={mu:.0f} cv={cv:.3f}")
# 4. shipped model against its predecessor (SDs from the reference CV)
def cmp(tag, m1, n1, m2, n2):
    se = np.hypot(cv * m1 / n1**.5, cv * m2 / n2**.5); print(f"{tag}: {m1:.0f} (n {n1}) vs {m2:.0f} (n {n2}): {m1-m2:+.0f} [{m1-m2-1.96*se:.0f}, {m1-m2+1.96*se:.0f}], P(better) {norm.cdf((m1-m2)/se):.2f}")
post = (283 * 7406 - 65 * 8502) / 218
cmp("at the decision", 8502, 65, 6860, 85); cmp("only games after it", post, 218, 6860, 85); cmp("all games", 7406, 283, 6860, 85)
# 5. simulator ranking
real = np.array([r[3] for r in MODELS])
for name, k in (("plain clones", 6), ("tilted clones", 7)): print(f"Spearman(-sim death rate, real mean), {name}: {spearmanr([-r[k] for r in MODELS], real)[0]:.2f}")
print(f"Spearman(-real death rate, real mean): {spearmanr([-r[5] for r in MODELS], real)[0]:.2f}")
# 6. shipped model against the hand-written bot run in the same harness (n 25, mean 903, sd 617)
for tag, m, n, sd in (("shipped, games after selection", post, 218, cv * post), ("shipped, all games", 7406, 283, cv * 7406), ("earlier policy, same day", 4960, 36, cv * 4960), ("earlier policy, same day", 4850, 52, 2723)):
    r, s = m / 903, np.hypot(sd / m / n**.5, 617 / 903 / 5); print(f"{tag} / hand-written bot: {r:.1f}x [{r*np.exp(-1.96*s):.1f}, {r*np.exp(1.96*s):.1f}]")
# 7. leaderboard rank among live players, same 155 reference games
q = [r for u in ("u200", "u500", "u600") for r in g["rel_v11_" + u]]; b, p = np.array([r["best_rank"] for r in q]), np.array([r["players"] for r in q])
print(f"best rank: top ten {(b <= 10).sum()}/{len(q)}, top 5% of server {(b <= .05 * p).mean():.0%}, first {(b == 1).sum()}; median players {np.median(p):.0f}; kills per game {np.mean([r['kills'] for r in q]):.1f}")
print("best rank within top 25/10/5% of server:", [f"{(b <= x * p).mean():.0%}" for x in (.25, .1, .05)], f"top three {(b <= 3).mean():.0%}, median best position top {np.median(b / p):.1%}")
