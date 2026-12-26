"""Figures of the paper. Run: python figures.py   [png preview folder]   (numpy, matplotlib)"""
import os, sys, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import EllipseCollection
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../figures/")
BLUE, ORANGE, AQUA, INK, MUTED, GRID, LIGHT = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6", "#b9bec6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": .6,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "legend.frameon": False, "legend.fontsize": 8, "axes.titlesize": 9, "axes.titlelocation": "left"})
CV = .562
save = lambda f, n: (f.savefig(OUT + n + ".pdf", bbox_inches="tight", pad_inches=.02), len(sys.argv) > 1 and f.savefig(os.path.join(sys.argv[1], n + ".png"), dpi=170, bbox_inches="tight"), plt.close(f))

def scene():
    s = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene.npz")); i = int(s["i"]); pts, val, sct = s["pts"], s["valid"], s["sct"]; c = pts[i, 0]; W = 900
    f, axs = plt.subplots(1, 3, figsize=(8.6, 2.75)); f.subplots_adjust(wspace=.08)
    ax = axs[0]; R = 14300; ax.add_patch(plt.Circle((0, 0), R, fc="#f7f8fa", ec=MUTED, lw=.8))
    ax.scatter(*s["fp"][s["fv"] > 0].T, s=.12, color="#d9b45b", lw=0, rasterized=True)
    for j in range(len(pts)):
        p = pts[j][val[j]]
        if len(p) and j != i: ax.plot(*p.T, color="#6d747d", lw=.35 + .12 * min(6, 1 + (sct[j] - 2) / 106), solid_capstyle="round")
    ax.plot(*pts[i][val[i]].T, color=BLUE, lw=1.4); ax.add_patch(plt.Rectangle(c - W, 2 * W, 2 * W, fc="none", ec=BLUE, lw=1))
    ax.set_xlim(-R * 1.02, R * 1.02); ax.set_ylim(-R * 1.02, R * 1.02); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("(a) whole simulated arena")
    ax = axs[1]; fp, fv = s["fp"] - c, s["fv"]; k = (fv > 0) & (np.abs(fp) < W).all(1); ax.scatter(*fp[k].T, s=fv[k] * 1.1, color="#d9b45b", lw=0, zorder=1)
    for j in range(len(pts)):
        p = pts[j][val[j]] - c; k = (np.abs(p) < W + 150).all(1)
        if k.any(): ax.add_collection(EllipseCollection(*[[29 * min(6, 1 + (sct[j] - 2) / 106)] * k.sum()] * 2, [0] * k.sum(), units="xy", offsets=p[k], transOffset=ax.transData, facecolors=BLUE if j == i else "#8b929c", edgecolors="none", zorder=4 if j == i else 3))
        if k[0]: ax.plot(*p[0], "o", ms=3, color="white", mec=INK, mew=.5, zorder=6)
    a0 = float(s["ang"])
    for q in range(32):
        t = a0 + (q + .5) * 2 * math.pi / 32; ax.plot([60 * math.cos(t), 1400 * math.cos(t)], [60 * math.sin(t), 1400 * math.sin(t)], color=INK, lw=.35, alpha=.25, zorder=2)
    ax.annotate("", (260 * math.cos(a0), 260 * math.sin(a0)), (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2), zorder=7)
    ax.set_xlim(-W, W); ax.set_ylim(-W, W); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(True) for sp in ax.spines.values()]; ax.set_title("(b) close-up, agent in blue")
    ax = axs[2]; o = s["obs"][:288].reshape(9, 32); o = np.roll(o / np.maximum(o.max(1, keepdims=True), 1e-6), 16, 1)
    from matplotlib.colors import LinearSegmentedColormap
    im = ax.imshow(o, aspect="auto", cmap=LinearSegmentedColormap.from_list("b", ["#f4f7fb", BLUE, "#0b3566"]), interpolation="nearest"); ax.set_yticks(range(9), ["body, near", "body, far", "heads", "head threat", "bigger snakes", "food, near", "food, far", "border", "own body"]); ax.yaxis.tick_right(); ax.tick_params(length=0)
    ax.set_xticks([0, 8, 16, 24, 31], ["−180°", "−90°", "ahead", "90°", "180°"]); ax.set_title("(c) what the agent sees"); [sp.set_visible(False) for sp in ax.spines.values()]; save(f, "scene")

def ranks():
    import json
    b, p = np.array(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ranks.json")))).T
    R = [("Top 25%", (b <= .25 * p).mean()), ("Top 10%", (b <= .10 * p).mean()), ("Top 5%", (b <= .05 * p).mean()), ("Top ten", (b <= 10).mean()), ("Top three", (b <= 3).mean())]
    f, ax = plt.subplots(figsize=(2.6, 1.6))
    for i, (l, v) in enumerate(R): ax.barh(i, 100 * v, .62, color=BLUE); ax.text(100 * v + 1.5, i, f"{100 * v:.0f}%", va="center", fontsize=8)
    ax.set_yticks(range(len(R)), [r[0] for r in R]); ax.invert_yaxis(); ax.tick_params(axis="y", length=0); ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("share of games in which the agent got there (%)"); save(f, "ranks")

def growth():
    import json
    G = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "growth.json"))); f, ax = plt.subplots(figsize=(2.9, 1.9))
    for cur, sec, mx, last in G:
        x = np.r_[np.arange(len(cur)) * 15, max(sec, 15 * (len(cur) - 1))] / 60; y = np.r_[cur, last] / 1000
        ax.plot(x, y, color=BLUE, lw=.6, alpha=.35); ax.plot(x[-1], y[-1], "o", ms=2, color=INK, mew=0, zorder=3)
    ax.set_xlabel("minutes since start of game"); ax.set_ylabel("length (thousands)"); ax.set_xlim(0); ax.set_ylim(0); ax.grid(axis="y", color=GRID, lw=.5); ax.set_axisbelow(True); save(f, "growth")

def comparison():
    R = [("Evolved network (NEAT)", 502, 0, "reported, 2019"), ("Hand-written bot, updated fork", 903, 242, "our test, $n=25$"), ("Hand-written bot, original", 4461, 0, "reported, 2019"), ("Ours", 7079, 528, "our test, $n=218$")]
    f, ax = plt.subplots(figsize=(2.3, 1.75))
    for i, (l, m, e, s) in enumerate(R):
        ax.barh(i, m, .6, color=BLUE if l == "Ours" else MUTED if e else LIGHT)
        if e: ax.errorbar(m, i, xerr=e, color=INK, lw=.8, capsize=2)
        ax.text(m + e + 150, i, f"{m:,}", va="center", fontsize=8, weight="bold" if l == "Ours" else "normal")
    ax.set_yticks(range(4), [f"{r[0]}\n({r[3]})" for r in R], fontsize=7.5); ax.invert_yaxis(); ax.tick_params(axis="y", length=0); ax.set_xlim(0, 9300); ax.set_xticks([0, 2000, 4000, 6000, 8000], ["0", "2k", "4k", "6k", "8k"]); ax.set_xlabel("mean length per game"); save(f, "comparison")

scene(); comparison(); growth(); ranks()
