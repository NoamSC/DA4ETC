"""Figures for frames 18 and 20 (13 Dec update).
  fig_causes_2x2.png      the apps' own-flow loss, client x host (same / new), TLS and QUIC   <- data/causes_split.json
  fig_causes_self.png     own change vs. collateral                                         <- data/causes_split.json
  fig_docker_violins.png  docker-registry packet sizes, before vs. after its step            <- data/docker_sizes.npz
Shares are of the F1 lost in steps (TLS = without the artifact steps, 62 apps; QUIC = 28 apps), as on the slide.
Usage (repo root): python talk/scripts/slide_figs3.py
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = "/home/anatbr/students/noamshakedc/da4etc/talk"
MEDIA = f"{ROOT}/media"
BLUE, ORANGE, GRAY, INK, MUTED = "#2A78D6", "#EB6834", "#9AA0A6", "#1f2430", "#6b7280"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#999999", "hatch.color": "white",
                     "hatch.linewidth": 1.2})
R = json.load(open(f"{ROOT}/data/causes_split.json"))
ROWS = [("TLS_wo", "CESNET-TLS-Year22"), ("QUIC", "CESNET-QUICEXT-25")]
pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731

# ---------- frame 18, step 1: client x host grid of the own-flow loss ----------
cmap = LinearSegmentedColormap.from_list("seq", ["#f3f6fb", BLUE])
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.75))
for ax, (k, name) in zip(axes, ROWS):
    s = R[k]["share_of_all"]
    grid = np.array([[s["U"], s["E"]], [s["C"], s["B"]]])      # rows: client same / new; cols: host same / new
    for i in range(2):
        for j in range(2):
            v = grid[i, j]
            ax.add_patch(plt.Rectangle((j + 0.03, 1 - i + 0.03), 0.94, 0.94, color=cmap(v / 0.5), lw=0))
            ax.text(j + 0.5, 1 - i + 0.5, pct(v), ha="center", va="center", fontsize=15, fontweight="bold",
                    color="white" if v > 0.25 else INK)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_aspect("equal")
    ax.set_xticks([0.5, 1.5], ["same\nhost", "new\nhost"])
    ax.xaxis.tick_top()
    ax.set_yticks([1.5, 0.5], ["same\nclient", "new\nclient"] if ax is axes[0] else ["", ""])
    ax.tick_params(length=0, labelsize=11)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(f"{name}\n{R[k]['n_apps']} step apps", fontsize=11, color=INK, labelpad=6)
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{MEDIA}/fig_causes_2x2.png", dpi=300)
plt.close(fig)

# ---------- frame 18, step 2: own change vs. collateral ----------
parts = [("own_change", "the app changed (its own flows)", BLUE, ""), ("collateral", "collateral (others' flows land on it)", ORANGE, "////"),
         ("too_few_flows", "too few flows", GRAY, "")]
fig, ax = plt.subplots(figsize=(5.6, 1.9))
for i, (k, name) in enumerate(ROWS[::-1]):
    left = 0.0
    for key, lab, c, h in parts:
        v = R[k]["own_change"] if key == "own_change" else R[k]["share_of_all"][key]
        ax.barh(i, v, 0.6, left=left, color=c, hatch=h, edgecolor="white", lw=1.5, label=lab if i == 0 else None)
        if v >= 0.1:
            ax.text(left + v / 2, i, pct(v), ha="center", va="center", fontsize=12, color=INK, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        left += v
ax.set_yticks(range(len(ROWS)), [n for _, n in ROWS[::-1]])
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
ax.set_xlabel("share of the F1 lost in steps", color=INK)
ax.tick_params(length=0)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=10, handlelength=1.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.8))
fig.savefig(f"{MEDIA}/fig_causes_self.png", dpi=300)
plt.close(fig)
print("causes figures written")

# ---------- frame 20: docker-registry packet sizes, all flows (violins) ----------
# Violin = Gaussian kernel (sd 30 B) over each position's signed sizes, mirrored; width = density, one scale for all
# positions and both panels, so a wider shape = more flows. Blue above 0 (client -> server), orange below (server -> client).
D = np.load(f"{ROOT}/data/docker_sizes.npz")
S, wk = D["S"].astype(int), D["week"]
NPK, SD = 10, 30.0
CL, SV, HL = "#2a7bd5", "#ee6a3a", "#c0392b"                 # the deck's client -> server / server -> client colours
y = np.arange(-1560, 1561, 4.0)
panels = [("before (weeks 24–26)", wk < 27), ("after (weeks 27–29)", wk >= 27)]
dens = []
for _, m in panels:
    X = S[m][:, :NPK]
    row = []
    for j in range(NPK):
        v, c = np.unique(X[:, j][X[:, j] != 0], return_counts=True)
        w = c / len(X)
        row.append((w[:, None] * np.exp(-0.5 * ((y[None, :] - v[:, None]) / SD) ** 2)).sum(0))
    dens.append(row)
dmax = max(d.max() for row in dens for d in row)
fig, axes = plt.subplots(2, 1, figsize=(5.4, 4.67), sharex=True)
for ax, (name, m), row in zip(axes, panels, dens):
    X = S[m][:, :NPK]
    ax.axvspan(1.5, 2.5, color=HL, alpha=0.08, lw=0)
    for j, d in enumerate(row):
        half = 0.46 * d / dmax
        ax.fill_betweenx(y, j + 1 - half, j + 1 + half, where=y >= 0, color=CL, lw=0)
        ax.fill_betweenx(y, j + 1 - half, j + 1 + half, where=y <= 0, color=SV, lw=0)
    p2 = -X[:, 1]
    top = np.bincount(p2[p2 > 0]).argmax()
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_ylim(-1560, 1560)
    ax.set_yticks([-1000, 0, 1000], ["1000", "0", "1000"], fontsize=19)
    ax.set_title(name, loc="left", fontsize=19, color=INK, pad=4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ty = -720 if top > 700 else 760
    ax.annotate(f"{top:,} B in {100 * np.mean(p2 == top):.0f}%", xy=(2.25, -top), xytext=(2.65, ty), fontsize=18,
                color=HL, fontweight="bold", va="center", ha="left",
                arrowprops=dict(arrowstyle="-|>", color=HL, lw=1.6, relpos=(0, 0.5), shrinkA=4))
axes[1].set_xlim(0.4, NPK + 0.6)
axes[1].set_xticks(range(1, NPK + 1), [str(k) for k in range(1, NPK + 1)], fontsize=19)
axes[1].set_xlabel("packet  (width = share of flows)", color=MUTED, fontsize=18)
fig.supylabel("server  ←  bytes  →  client", color=MUTED, fontsize=16, x=0.02)
fig.tight_layout(h_pad=0.8)
fig.savefig(f"{MEDIA}/fig_docker_violins.png", dpi=300)
plt.close(fig)
print("docker figure written")
