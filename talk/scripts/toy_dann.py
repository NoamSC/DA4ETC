"""Illustrative toy figure: global shift vs. local jump (not real data)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

out = sys.argv[1]
rng = np.random.default_rng(7)

BLUE, ORANGE, GREEN, PURPLE, GRAY = "#2a7bd5", "#ee6a3a", "#1aa67a", "#8a5cc2", "#555555"
centers = {"A": (0.7, 3.3), "B": (3.5, 3.4), "zotero": (3.7, 0.9), "docker-registry": (0.7, 0.9)}
colors = {"A": BLUE, "B": PURPLE, "zotero": GREEN, "docker-registry": ORANGE}

def cloud(c, n=40, s=0.28):
    return rng.normal(c, s, size=(n, 2))

train = {k: cloud(c) for k, c in centers.items()}

plt.rcParams.update({"font.size": 14, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1))

def base(ax, title, sub):
    ax.set_xlim(-0.4, 5.6); ax.set_ylim(-0.4, 4.6)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#999999")
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left")

def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.8, color=GRAY))

# Panel 1: global shift -- every class moves the same way
ax = axes[0]
base(ax, "Global shift", "")
shift = np.array([0.95, 0.55])
for k, pts in train.items():
    ax.scatter(*pts.T, s=7, color=colors[k], alpha=0.85)
    ax.scatter(*(pts + shift).T, s=7, facecolors="none", edgecolors=colors[k], alpha=0.7)
arrow(ax, (0.75, 2.75), (1.55, 3.2))

# Panel 2: local jump -- one class moves next to another class
ax = axes[1]
base(ax, "Local jump", "")
for k, pts in train.items():
    ax.scatter(*pts.T, s=7, color=colors[k], alpha=0.85)
    if k == "docker-registry":
        new = pts - np.array(centers[k]) + np.array([2.9, 0.95])
        ax.scatter(*new.T, s=7, facecolors="none", edgecolors=colors[k], alpha=0.9)
    else:
        ax.scatter(*(pts + rng.normal(0, 0.03, pts.shape)).T, s=7, facecolors="none", edgecolors=colors[k], alpha=0.5)
arrow(ax, (1.2, 0.95), (2.25, 0.95))
ax.text(-0.25, -0.05, "docker-registry", ha="left", fontsize=12, color=ORANGE)
ax.text(4.3, -0.05, "zotero", ha="center", fontsize=12, color=GREEN)

from matplotlib.lines import Line2D
h=[Line2D([],[],marker="o",ls="",color=GRAY,label="training week"),
   Line2D([],[],marker="o",ls="",markerfacecolor="none",markeredgecolor=GRAY,label="this week")]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.1), fontsize=12, handletextpad=0.2, columnspacing=1.2)
fig.tight_layout()
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
