#!/usr/bin/env python
"""Paper-vocabulary regeneration of the WF maintenance figure (new _v2 files;
the original is untouched). Changes vs scripts/analysis/fig_wf_maintenance.py:
'Untouched model' / 'MEDIC (ours)' / 'Retrain every period' legend, TENT curve
added (results/inference/wf_day0_tent), no title (repo jargon removed)."""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM_CLASSES = 102
N_MIN = 30
FWD = ["day14", "day30", "day90", "day150", "day270"]
DAYS = {"valid": 0, "day14": 14, "day30": 30, "day90": 90, "day150": 150, "day270": 270}
INF = _root / "results" / "inference"


def per_class_f1(true, pred, n=NUM_CLASSES):
    f1 = np.full(n, np.nan)
    for c in range(n):
        tm = true == c
        if tm.sum() == 0:
            continue
        pm = pred == c
        tp = np.sum(tm & pm); fp = np.sum(~tm & pm); fn = np.sum(tm & ~pm)
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


def npz_present_f1(path, f1_ref):
    if not path.exists():
        return np.nan
    z = np.load(path)
    t, p = z["true_labels"], z["pred_labels"]
    Nt = np.array([np.sum(t == c) for c in range(NUM_CLASSES)])
    present = (Nt >= N_MIN) & np.isfinite(f1_ref) & (f1_ref > 0)
    return float(np.nanmean(per_class_f1(t, p)[present]))


def curve_from_dir(run, f1_ref):
    return {DAYS[s]: npz_present_f1(INF / run / f"{s}.npz", f1_ref) for s in FWD}


ztr = np.load(INF / "wf_day0_vanilla" / "train.npz")
f1_ref = per_class_f1(ztr["true_labels"], ztr["pred_labels"])

ours = json.load(open(_root / "figs/wf_temporal/wf_ours_curve.json"))["curve"]
deployed = {ours[s]["day"]: ours[s]["deployed"] for s in FWD}
ours_c = {ours[s]["day"]: ours[s]["ours"] for s in FWD}
v = npz_present_f1(INF / "wf_day0_vanilla" / "valid.npz", f1_ref)
deployed[0] = v; ours_c[0] = v

# MEDIC-wide: flat (uniform-over-present-classes) allocation, same per-period
# budget and same present-class eval mask as MEDIC-narrow (from the cost-matched
# flat-vs-targeted ablation). "flat.all102" == "ours" metric, comparable point-for-point.
flat = json.load(open(_root / "results/critics/wf_flat_vs_targeted.json"))["days"]
wide_c = {flat[s]["day"]: flat[s]["flat"]["all102"] for s in FWD}
wide_c[0] = v

retrain = curve_from_dir("wf_retrain_diagonal", f1_ref)
dann = curve_from_dir("wf_dann_diagonal", f1_ref)
cotta = curve_from_dir("wf_day0_cotta_episodic", f1_ref)
tent = curve_from_dir("wf_day0_tent", f1_ref)

fig, ax = plt.subplots(figsize=(6.4, 4.3))


def line(cur, *a, **kw):
    xs = sorted(k for k in cur if np.isfinite(cur[k]))
    if xs:
        ax.plot(xs, [cur[x] for x in xs], *a, **kw)


line(retrain, "--", color="#95a5a6", lw=1.6, marker="s", ms=4, label="Retrain every period")
line(dann, "-", color="#2980b9", lw=1.6, marker="^", ms=4, label="DANN")
line(tent, "-", color="#8e44ad", lw=1.5, marker="d", ms=4, label="TENT")
line(cotta, "-", color="#e67e22", lw=1.5, marker="v", ms=4, label="CoTTA")
line(deployed, "-", color="#c0392b", lw=1.9, marker="o", ms=4, label="Static model")
line(wide_c, "--", color="#27ae60", lw=2.0, marker="o", ms=4, label="MEDIC-wide (ours)")
line(ours_c, "-", color="#145a32", lw=2.3, marker="o", ms=5, label="MEDIC-narrow (ours)")

ax.set_xlabel("Days since training")
ax.set_ylabel("Macro-$F_1$ (websites present)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="best", framealpha=0.9)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(_root / f"figs/wf_temporal/fig_wf_maintenance_v2.{ext}", dpi=200 if ext == "png" else None)
print("saved fig_wf_maintenance_v2.png/.pdf")
for d in [0] + [DAYS[s] for s in FWD]:
    print(d, {n: round(c.get(d, float("nan")), 3) for n, c in
              [("rt", retrain), ("dann", dann), ("tent", tent), ("cotta", cotta), ("dep", deployed), ("wide", wide_c), ("narrow", ours_c)]})
