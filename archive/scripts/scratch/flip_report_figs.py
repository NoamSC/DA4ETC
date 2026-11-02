#!/usr/bin/env python
"""Four publication figures for the label-free flip controller report."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "results/critics_repro/flip"
FIGS = f"{BASE}/figs"
os.makedirs(FIGS, exist_ok=True)
DPI = 150
REC = "H_hybrid_h3_m0.5"

plt.rcParams.update({"font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})

def load_trace(s):
    return json.load(open(f"{BASE}/traces/w16__w16_{s}.json"))

matrix = json.load(open(f"{BASE}/results_matrix.json"))
mirror = json.load(open(f"{BASE}/mirror_validation.json"))

# ---------------------------------------------------------------- FIG 1
tr = load_trace("eager_K2")
meta = matrix["eager_K2"]["_meta"]
wks = sorted(tr["f1_static"], key=int)
x = [int(w) for w in wks]
f_static = [tr["f1_static"][w] for w in wks]
f_bg = [tr["f1_bg"][w] for w in wks]
dec = tr["decisions"][REC]
served = [tr["f1_static"][w] if dec[w] == "static" else tr["f1_bg"][w] for w in wks]
env = [max(a, b) for a, b in zip(f_static, f_bg)]
hyb_flip = matrix["eager_K2"]["controllers"][REC]["flip_week"]   # 29
durable = meta["oracle_commit_flip_week"]                         # 27

fig, ax = plt.subplots(figsize=(9, 5.2))
ax.plot(x, env, "--", color="0.55", lw=1.3, label="Oracle envelope max(static,MEDIC)")
ax.plot(x, f_static, color="#d62728", lw=1.8, marker="o", ms=3.5, label="Static model (frozen source)")
ax.plot(x, f_bg, color="#2ca02c", lw=1.8, marker="s", ms=3.5, label="Background = eager-MEDIC")
ax.plot(x, served, color="black", lw=3.0, alpha=0.9, label=f"Hybrid controller ({REC})")
ax.axvline(durable, color="#1f77b4", ls=":", lw=2)
ax.text(durable-0.2, 0.83, f" durable crossover\n w{durable}", color="#1f77b4",
        ha="right", va="top", fontsize=9)
ax.axvline(hyb_flip, color="black", ls="--", lw=1.5)
ax.text(hyb_flip+0.2, 0.50, f"hybrid flips\nw{hyb_flip}", color="black",
        ha="left", va="bottom", fontsize=9)
ax.set_xlabel("Test week")
ax.set_ylabel("Macro F1")
ax.set_title("Label-free hybrid rides the static model early, flips to MEDIC on the durable crossover\n(eager_K2 stream)")
ax.set_xlim(min(x)-0.5, max(x)+0.5)
ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig1_eager_hero.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- FIG 2
ctls = ["always_bg", "D_arb_margin_h2", "A_proxy_neg_bbse_h2",
        "A_proxy_neg_bbse_h3", "C_changepoint_lam5.0", "B_ab_sprt_K25", REC]
labels = ["always_bg\n(ref=0)", "D_arb_margin", "A_neg_bbse_h2",
          "A_neg_bbse_h3", "C_changept", "B_ab_sprt", "H_hybrid\n(recommended)"]
negs = ["droidevolver", "st", "tent", "cotta"]
data = np.full((len(negs), len(ctls)), np.nan)
for i, st in enumerate(negs):
    for j, c in enumerate(ctls):
        cc = matrix[st]["controllers"].get(c)
        if cc is not None:
            data[i, j] = cc["gain_vs_always_bg"]

fig, ax = plt.subplots(figsize=(11, 5.6))
xg = np.arange(len(ctls))
w = 0.2
colors = {"droidevolver": "#d62728", "st": "#ff7f0e", "tent": "#9467bd", "cotta": "#8c564b"}
for i, st in enumerate(negs):
    vals = np.nan_to_num(data[i], nan=0.0)
    bars = ax.bar(xg + (i - 1.5) * w, vals, w,
                  label=st + (" (BBSE N/A)" if st == "droidevolver" else ""),
                  color=colors[st], edgecolor="black", lw=0.4,
                  alpha=0.95 if st == "droidevolver" else 0.75)
    if st == "droidevolver":
        for b, v, c in zip(bars, data[i], ctls):
            if np.isnan(v):
                ax.text(b.get_x() + b.get_width()/2, 0.008, "N/A",
                        ha="center", va="bottom", fontsize=7.5, color="0.4", rotation=90)
            elif v > 0.05:
                ax.text(b.get_x() + b.get_width()/2, v + 0.006, f"+{v:.2f}",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#d62728")
ax.axhline(0, color="black", lw=0.8)
ax.axhline(-0.343, color="#d62728", ls="--", lw=1.0, alpha=0.6)
ax.text(len(ctls)-0.5, -0.343, " droidevolver's -0.34 disaster if you flip", color="#d62728",
        ha="right", va="bottom", fontsize=8.5)
ax.set_xticks(xg)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Gain vs always_bg  (F1-area,  >0 = better than always flipping)")
ax.set_title("Safety on negative-transfer streams: conservative controllers stay static and recover the +0.34 that\nalways-flipping throws away on droidevolver; margin-arbiter gets seduced into flipping")
ax.legend(loc="upper left", fontsize=9, ncol=2)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig2_safety_promptness.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- FIG 3
sigs = ["disagreement_rate", "neg_bbse", "neg_entropy", "conf", "margin", "neg_energy"]
msp, msa = {}, {}
for sig in sigs:
    sp = [mirror[s][sig]["spearman"] for s in mirror if sig in mirror[s]]
    sa = [mirror[s][sig]["sign_agree"] for s in mirror if sig in mirror[s]]
    msp[sig] = np.mean(sp); msa[sig] = np.mean(sa)
order = sorted(sigs, key=lambda s: msp[s], reverse=True)

fig, ax = plt.subplots(figsize=(10, 5.4))
xg = np.arange(len(order)); w = 0.38
sp_vals = [msp[s] for s in order]
sa_vals = [msa[s] for s in order]
b1 = ax.bar(xg - w/2, sp_vals, w, label="mean Spearman (signal vs true degradation)",
            color="#4c72b0", edgecolor="black", lw=0.4)
b2 = ax.bar(xg + w/2, sa_vals, w, label="mean sign-agreement",
            color="#55a868", edgecolor="black", lw=0.4)
# highlight winners / failure
for i, s in enumerate(order):
    if s in ("disagreement_rate", "neg_bbse"):
        b1[i].set_edgecolor("#c44e52"); b1[i].set_linewidth(2.2)
        b2[i].set_edgecolor("#c44e52"); b2[i].set_linewidth(2.2)
    if s == "neg_energy":
        b1[i].set_hatch("///"); b2[i].set_hatch("///")
ax.axhline(0.5, color="0.5", ls=":", lw=1.2)
ax.text(len(order)-0.5, 0.5, " chance (sign-agree)", color="0.4", ha="right", va="bottom", fontsize=8.5)
for i, v in enumerate(sp_vals):
    ax.text(xg[i]-w/2, v+0.015 if v >= 0 else v-0.04, f"{v:.2f}", ha="center",
            va="bottom" if v >= 0 else "top", fontsize=8.5)
ax.set_xticks(xg)
ax.set_xticklabels([s.replace("_", "\n") for s in order], fontsize=9.5)
ax.set_ylabel("mean across streams")
ax.set_title("Label-free signal ranking: disagreement_rate and neg_bbse track hidden degradation best;\nneg_energy is near-chance (fails as a flip trigger)")
ax.legend(loc="upper right", fontsize=9)
ax.set_ylim(min(0, min(sp_vals)-0.08), 1.0)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig3_mirror_signals.png", dpi=DPI)
plt.close(fig)

# ---------------------------------------------------------------- FIG 4
cross = ["eager_K1", "eager_K2", "eager_K3", "eager_K5",
         "splice30", "medic_narrow", "medic_wide", "dann", "unialign"]
negt = ["droidevolver", "st", "tent", "cotta"]
rows, group = [], []
for s in cross:
    rows.append(s); group.append("cross")
for s in negt:
    rows.append(s); group.append("neg")
ypos = np.arange(len(rows))[::-1]

fig, ax = plt.subplots(figsize=(9.5, 6.0))
XMAX = 53
for y, s, g in zip(ypos, rows, group):
    meta = matrix[s]["_meta"]
    tx = meta.get("true_crossover")
    ox = meta.get("oracle_commit_flip_week")
    hf = matrix[s]["controllers"].get(REC, {}).get("flip_week")
    if g == "cross":
        if tx is not None:
            ax.scatter(tx, y, marker="^", s=90, color="#1f77b4", zorder=3,
                       label="true crossover" if s == cross[0] else None)
        if ox is not None:
            ax.scatter(ox, y, marker="_", s=200, color="0.55", lw=2, zorder=2,
                       label="oracle commit-flip" if s == cross[0] else None)
        if hf is not None:
            ax.scatter(hf, y, marker="o", s=95, color="black", zorder=4,
                       label="hybrid flip" if s == cross[0] else None)
            if tx is not None:
                ax.plot([tx, hf], [y, y], color="0.7", lw=1.0, zorder=1)
        else:
            ax.scatter(XMAX-0.5, y, marker="X", s=110, color="green", zorder=4)
    else:  # negative transfer: hybrid should stay static (no flip)
        if hf is None:
            ax.scatter(XMAX-0.5, y, marker="X", s=130, color="green", zorder=4,
                       label="hybrid stays static (never flips)" if s == negt[0] else None)
        else:
            ax.scatter(hf, y, marker="o", s=95, color="red", zorder=4)

ax.axhspan(min(ypos[:len(cross)])-0.5, max(ypos[:len(cross)])+0.5,
           color="#1f77b4", alpha=0.05)
ax.axhspan(min(ypos[len(cross):])-0.5, max(ypos[len(cross):])+0.5,
           color="#d62728", alpha=0.05)
ax.text(1, ypos[0]+0.9, "crossover streams", color="#1f77b4", fontsize=9.5, fontweight="bold")
ax.text(1, ypos[len(cross)]+0.9, "negative-transfer streams", color="#d62728", fontsize=9.5, fontweight="bold")
ax.set_yticks(ypos)
ax.set_yticklabels(rows, fontsize=9.5)
ax.set_xlabel("Test week")
ax.set_xlim(15, XMAX+1)
ax.set_title(f"Recommended hybrid ({REC}) flip timing:\nprompt on real crossovers (near oracle), never flips on negative-transfer streams")
ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig4_flip_timing.png", dpi=DPI)
plt.close(fig)

print("DONE")
print("hybrid_flip_eager_K2", hyb_flip, "durable", durable, "true_x", matrix["eager_K2"]["_meta"]["true_crossover"])
print("signal_order", order)
print("msp", {s: round(msp[s], 3) for s in order})
