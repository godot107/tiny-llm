"""Figures for blog.md, from results/*.jsonl (no GPU needed). Writes docs/figures/*.png.

  .venv/bin/python scripts/blog_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#1f2328", "#59636e", "#d1d9e0"
BLUE, ORANGE, GRAY = "#0969da", "#bc4c00", "#8c959f"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})

runs = {}
for line in open(ROOT / "results" / "runs.jsonl"):
    r = json.loads(line); runs[r["name"]] = r
ev = {}
for line in open(ROOT / "results" / "eval.jsonl"):
    e = json.loads(line); ev[(e["corpus"], e["model"])] = e["bpc"]

# 1. Overfitting: the first Shakespeare run (saved step-5,000 weights), train vs held-out loss
r = runs["l3-char-modern"]; h = [e for e in r["history"] if e["step"] > 0]
steps = [e["step"] for e in h]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(steps, [e["train"] for e in h], color=GRAY, lw=2, label="text it trains on")
ax.plot(steps, [e["val"] for e in h], color=BLUE, lw=2, label="held-out text")
b = min(h, key=lambda e: e["val"])
ax.scatter([b["step"]], [b["val"]], s=50, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5)
ax.annotate(f"best: step {b['step']:,}", (b["step"], b["val"]), xytext=(b["step"] + 300, b["val"] - 0.28),
            color=INK, arrowprops={"arrowstyle": "-", "color": MUTED})
ax.annotate("saved here", (5000, h[-1]["val"]), xytext=(3900, h[-1]["val"] + 0.12), color=INK,
            arrowprops={"arrowstyle": "-", "color": MUTED})
ax.set_xlabel("training step"); ax.set_ylabel("loss (lower is better)"); ax.set_ylim(0.4, 2.2)
ax.set_title("Shakespeare: after ~1,500 steps the model starts memorising", loc="left", color=INK, fontsize=11)
ax.legend(frameon=False, loc="center right")
fig.tight_layout(); fig.savefig(OUT / "overfitting.png", dpi=150); plt.close(fig)

# 2. Recipes: 3 seeds each (best-step weights), against the 4-gram
names = {"modern": "Modern (2020s)", "paper": "The 2017 paper", "sinusoid": "Modern + paper's positions",
         "learned": "Modern + learned positions", "postln": "Modern + paper's post-LN",
         "noam": "Modern + paper's LR schedule", "untied": "Modern + untied weights"}
bpc = {k: [ev[("shakespeare", f"sh-{k}-s{s}")] for s in (1, 2, 3)] for k in names}
order = sorted(names, key=lambda k: -np.mean(bpc[k]))
fig, ax = plt.subplots(figsize=(7, 3.8))
for i, k in enumerate(order):
    c = BLUE if k in ("modern", "paper") else GRAY
    ax.scatter(bpc[k], [i] * 3, s=36, color=c, alpha=0.55, edgecolor="white", linewidth=1)
    ax.scatter([np.mean(bpc[k])], [i], s=110, marker="|", color=INK, linewidth=2)
ngram = ev[("shakespeare", "4-gram")]
ax.axvline(ngram, color=ORANGE, lw=2)
ax.text(ngram - 0.01, len(order) - 0.6, "4-gram counting\nbaseline: 2.57", color=INK, ha="right", va="top")
ax.set_yticks(range(len(order)), [names[k] for k in order]); ax.grid(axis="y", visible=False)
ax.set_xlim(2.05, 2.62); ax.set_xlabel("bits per character on held-out Shakespeare (lower is better)")
ax.set_title("Seven recipes, three runs each: a tie", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "recipes.png", dpi=150); plt.close(fig)

# 3. Scaling on TinyStories: bits per character vs model size
sizes = [("l6-d128-L2", runs["l6-d128-L2"]["params"]), ("l6-d256-L4", runs["l6-d256-L4"]["params"]),
         ("l6-d384-L6", runs["l6-d384-L6"]["params"]),
         ("l6-d512-L8", runs["l6-d512-L8"]["params"]), ("l6-d768-L12", runs["l6-d768-L12"]["params"])]
x = [p / 1e6 for _, p in sizes]; y = [ev[("tinystories", n)] for n, _ in sizes]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(x, y, color=BLUE, lw=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5)
for xi, yi in zip(x, y):
    ax.annotate(f"{yi:.2f}", (xi, yi), xytext=(0, 9), textcoords="offset points", ha="center", color=INK)
for n, lab in (("3-gram", "3-gram counting: 1.23"), ("2-gram", "2-gram counting: 1.32")):
    ax.axhline(ev[("tinystories", n)], color=ORANGE if n == "3-gram" else GRAY, lw=1.5, ls="--")
    ax.text(90, ev[("tinystories", n)] + 0.02, lab, color=INK, ha="right")
ax.set_xscale("log"); ax.set_xticks(x, [f"{v:.1f}M" for v in x]); ax.minorticks_off()
ax.set_ylim(0.4, 1.45); ax.set_xlabel("model size (parameters, log scale)")
ax.set_ylabel("bits per character")
ax.set_title("TinyStories: bigger is better, by less each time", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "scaling.png", dpi=150); plt.close(fig)
print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
