#!/usr/bin/env python
"""Wording-only regeneration of dann_vs_vanilla_acc_vs_week_future.png.

Identical data/colors/layout to plot_dann_vs_vanilla_future.py; only rendered
text changed to satisfy paper/main.tex terminology rules ("untouched model",
"reference week", no "target-week"/"frozen"/"vanilla"/"source" wording).
Writes to a NEW file figs/dann_vs_vanilla_acc_vs_week_future_v2.png.
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
EXP = os.path.join(ROOT, "exps/cesnet_tls_dann_fwd_w16_v01")
VANILLA_DIR = os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64")
OUT_DIR = os.path.join(ROOT, "figs")
SOURCE_WEEK = 16
WEEKS = [w for w in range(0, 53) if w >= SOURCE_WEEK]


def week_dir(w):
    return os.path.join(EXP, f"WEEK-2022-16_val_WEEK-2022-{w:02d}")


def dann_final_acc(w):
    p = os.path.join(week_dir(w), "plots", "training_history.pth")
    if not os.path.exists(p):
        return np.nan
    h = torch.load(p, map_location="cpu", weights_only=False)
    va = h.get("val_accuracies")
    return va[-1] / 100.0 if va else np.nan


def vanilla_acc(w):
    p = os.path.join(VANILLA_DIR, f"WEEK-2022-{w:02d}.npz")
    if not os.path.exists(p):
        return np.nan
    d = np.load(p)
    return float(np.mean(d["true_labels"] == d["pred_labels"]))


dann = [dann_final_acc(w) for w in WEEKS]
van = [vanilla_acc(w) for w in WEEKS]

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(WEEKS, dann, color="tab:purple", marker="o", ms=4, lw=1.4,
        label="DANN (per-week model)")
ax.plot(WEEKS, van, color="tab:gray", marker="s", ms=4, lw=1.4,
        label="Untouched model")
ax.axvline(SOURCE_WEEK, ls=":", color="green", lw=1.5, label="reference week")
ax.set_xlabel("Week of 2022")
ax.set_ylabel("Accuracy (fraction)")
ax.set_title("DANN vs. the untouched model, forward in time")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
out = os.path.join(OUT_DIR, "dann_vs_vanilla_acc_vs_week_future_v2.png")
fig.savefig(out, dpi=150)
plt.close(fig)
print("wrote", out)
