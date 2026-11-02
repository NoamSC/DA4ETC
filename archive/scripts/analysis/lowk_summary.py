#!/usr/bin/env python
"""Combine the K=1/2/10 maintenance runs into one smallest-bank comparison.
Reads results/critics/maintenance_ce_vs_arcface_proto_K{1,2,10}.json (each the
FINAL_JSON of fig_maintenance_ce_vs_arcface_proto.py at that K) and emits a
FQ-vs-K table + figure. Answers: at the smallest possible label bank (1-2 labels
per flagged app-week), how do CE+MEDIC / ArcFace+prototype / flat compare?"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CRIT = "results/critics"
KS = [1, 2, 10]
LINES = ["CE untouched", "CE + MEDIC (LR, cold)", "ArcFace untouched",
         "ArcFace + prototype (Maha)", "flat (CE, random)"]

data = {}
for K in KS:
    p = f"{CRIT}/maintenance_ce_vs_arcface_proto_K{K}.json"
    if os.path.exists(p):
        data[K] = json.load(open(p))

rows = []
for name in LINES:
    r = {"line": name}
    for K in KS:
        r[K] = data[K]["final_quarter"].get(name) if K in data else None
    rows.append(r)

# markdown
L = ["# Smallest-bank maintenance: FQ macro-F1 vs K (labels per flagged app-week)\n"]
L.append("Protocol P2 (all-180 macro-F1, wk-16 subsample, purchases excluded, FQ=41-52, "
         "cold per-week head, PANEL flags). Flat budget matched to the targeted total at each K.\n")
paid = {K: data[K].get("paid_labels_bought") for K in KS if K in data}
L.append("Paid labels bought: " + ", ".join(f"K={K}: {paid.get(K)}" for K in KS if K in paid) + "\n")
L.append("| line | K=1 | K=2 | K=10 |")
L.append("|---|---|---|---|")
for r in rows:
    cells = " | ".join(f"{r[K]:.4f}" if r.get(K) is not None else "--" for K in KS)
    L.append(f"| {r['line']} | {cells} |")
L.append("")
# verdict lines
def get(name, K):
    for r in rows:
        if r["line"] == name:
            return r.get(K)
    return None
for K in KS:
    flat = get("flat (CE, random)", K)
    medic = get("CE + MEDIC (LR, cold)", K)
    proto = get("ArcFace + prototype (Maha)", K)
    if flat is None:
        continue
    L.append(f"- **K={K}**: flat {flat:.3f} vs CE+MEDIC {medic:.3f} (delta {medic-flat:+.3f}) "
             f"vs ArcFace+proto {proto:.3f} (delta {proto-flat:+.3f}); flat still on top: "
             f"{flat >= max(medic, proto)}")
open(f"{CRIT}/maintenance_lowk_summary.md", "w").write("\n".join(L))
print("\n".join(L))

# figure: FQ vs K
fig, ax = plt.subplots(figsize=(8, 6))
styles = {"CE untouched": ("#2b6ca3", ":"), "CE + MEDIC (LR, cold)": ("#2b6ca3", "-"),
          "ArcFace untouched": ("#c0562b", ":"), "ArcFace + prototype (Maha)": ("#c0562b", "-"),
          "flat (CE, random)": ("green", "-")}
for r in rows:
    xs = [K for K in KS if r.get(K) is not None]
    ys = [r[K] for K in xs]
    if not xs:
        continue
    c, ls = styles.get(r["line"], ("gray", "-"))
    ax.plot(xs, ys, ls, marker="o", color=c, label=r["line"], lw=2)
ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
ax.set_xlabel("K = labels bought per flagged application-week (bank size)")
ax.set_ylabel("Final-quarter (wk 41-52) all-180 macro-F1")
ax.set_title("Smallest-bank maintenance: does the ordering hold at K=1-2?")
ax.grid(alpha=0.3); ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig("figs/critics/fig_maintenance_lowk.png", dpi=150)
print("wrote figs/critics/fig_maintenance_lowk.png")
