"""Two talk figures: (1) intuition of what a flow looks like to the model, (2) the frozen model's macro-F1 decay.
Usage: python slide_figs.py <media_dir> <weekly_macro_f1_tls_static.csv>
"""
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

media, csv_path = sys.argv[1], sys.argv[2]
BLUE, ORANGE, INK, MUTED, THEME, RED = "#2a7bd5", "#ee6a3a", "#1f2430", "#6b7280", "#3333B3", "#c0392b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})

# ---------- (1) intuition: one flow as the model sees it (illustrative values) ----------
dirs = [+1, -1, -1, -1, +1, -1, +1, -1, -1, +1]
size = [300, 1400, 1250, 1350, 120, 650, 900, 1400, 1100, 90]
gaps = [0.0, 0.9, 0.35, 0.35, 1.6, 0.6, 1.2, 0.5, 0.35, 1.3]
t = np.cumsum(gaps)
fig, ax = plt.subplots(figsize=(6.6, 3.0))
for ti, d, s in zip(t, dirs, size):
    ax.bar(ti, d * s, width=0.22, color=BLUE if d > 0 else ORANGE)
ax.axhline(0, color=MUTED, lw=1.2)
ax.set_xlim(-0.5, t[-1] + 0.6)
ax.set_ylim(-1650, 1650)
for side in ("top", "right", "bottom"):
    ax.spines[side].set_visible(False)
ax.set_xticks([])
ax.set_xlabel("time", color=MUTED)
ax.set_yticks([-1000, 0, 1000])
ax.set_yticklabels(["1000", "0", "1000"])
ax.set_ylabel("bytes", color=MUTED)
ax.text(t[-1] + 0.55, 1450, "client → server", color=BLUE, ha="right", fontsize=12)
ax.text(t[-1] + 0.55, -1550, "server → client", color=ORANGE, ha="right", fontsize=12)
# annotations: size, direction, timing
ax.annotate("", xy=(t[1] - 0.3, -1400), xytext=(t[1] - 0.3, 0), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.3))
ax.text(t[1] - 0.4, -760, "size", fontsize=12, color=INK, va="center", ha="right")
ax.annotate("", xy=(t[4], 420), xytext=(t[3], 420), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.3))
ax.text((t[3] + t[4]) / 2, 520, "time gap", fontsize=12, color=INK, ha="center")
ax.annotate("direction", xy=(t[6], 900), xytext=(t[6] - 0.15, 1350), fontsize=12, color=INK, ha="center",
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
ax.text(-0.45, 1520, "one flow, first packets", fontsize=12, color=MUTED, va="top")
fig.tight_layout()
fig.savefig(f"{media}/fig_intuition_flow.png", dpi=300)
plt.close(fig)

# ---------- (2) frozen model's weekly macro-F1 (exact values, paper Fig. 8 static line) ----------
weeks, f1 = [], []
with open(csv_path) as fh:
    for row in csv.DictReader(fh):
        weeks.append(int(row["week"]))
        f1.append(float(row["macro_f1"]))
weeks, f1 = np.array(weeks), np.array(f1)
last12 = f1[-12:].mean()
fig, ax = plt.subplots(figsize=(7.0, 3.2))
ax.plot(weeks, f1, color="#3a3f4a", lw=2.6, marker="o", ms=3.2)
ax.axhline(f1[0], xmin=0.02, xmax=0.98, color=THEME, lw=1.2, ls="--")
ax.plot([41, 52.4], [last12, last12], color=RED, lw=2)
ax.annotate("", xy=(53.2, last12), xytext=(53.2, f1[0]), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.8))
ax.text(52.8, (f1[0] + last12) / 2, f"≈ −{f1[0] - last12:.1f}", color=RED, ha="right", va="center", fontsize=14,
        fontweight="bold")
ax.set_ylim(0.45, 1.0)
ax.set_xlim(16, 54)
ax.set_ylabel("macro-F1")
months = {18: "May", 27: "Jul", 36: "Sep", 44: "Nov", 52: "Dec"}
ax.set_xticks(list(months))
ax.set_xticklabels(list(months.values()))
ax.set_xlabel("2022 (CESNET-TLS-Year22)", color=MUTED)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(axis="y", color="#e5e7eb", lw=0.8)
fig.tight_layout()
fig.savefig(f"{media}/fig_static_decay.png", dpi=300)
plt.close(fig)
print("saved; last-12 mean", round(last12, 4), "first", f1[0])
