"""Maintenance-strategies figure for WF TemporalDrift (analog of
figs/repair/fig_maintenance_strategies.png).

x-axis = days since training (0,14,30,90,150,270); y = present-class macro-F1.
Curves:
  Deployed model  frozen day-0 source, evaluated forward (vanilla run)
  Retrain         model retrained on a labeled split of each day-N, eval held-out
  DANN            per-day domain-adversarial (day-0 labeled + day-N unlabeled)
  CoTTA           continual test-time adaptation across the day axis
  Ours            BBSE-corrected detector + paid-bank LR head (wf_ours_curve.json)

Present-class mask: classes with day-0 reference F1 > 0 and >= N_MIN true samples
at that day (mirrors the CESNET figure). Deployed & Ours are read from the Ours
json so they share the exact eval mask; the rest are computed from their npz.
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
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
    f1 = per_class_f1(t, p)
    return float(np.nanmean(f1[present]))


def curve_from_dir(run, f1_ref):
    return {DAYS[s]: npz_present_f1(INF / run / f"{s}.npz", f1_ref) for s in FWD}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vanilla", default="wf_day0_vanilla")
    ap.add_argument("--retrain", default="wf_retrain_diagonal")
    ap.add_argument("--dann", default="wf_dann_diagonal")
    ap.add_argument("--cotta", default="wf_day0_cotta_episodic")
    ap.add_argument("--ours_json", default="figs/wf_temporal/wf_ours_curve.json")
    ap.add_argument("--out", default="figs/wf_temporal/fig_wf_maintenance")
    args = ap.parse_args()

    # reference per-class F1 from day-0 (train) frozen inference
    ztr = np.load(INF / args.vanilla / "train.npz")
    f1_ref = per_class_f1(ztr["true_labels"], ztr["pred_labels"])

    ours = json.load(open(_root / args.ours_json))["curve"]
    deployed = {ours[s]["day"]: ours[s]["deployed"] for s in FWD}
    ours_c = {ours[s]["day"]: ours[s]["ours"] for s in FWD}
    # day-0 anchor (valid) for deployed
    v = npz_present_f1(INF / args.vanilla / "valid.npz", f1_ref)
    deployed[0] = v; ours_c[0] = v

    retrain = curve_from_dir(args.retrain, f1_ref)
    dann = curve_from_dir(args.dann, f1_ref)
    cotta = curve_from_dir(args.cotta, f1_ref)

    fig, ax = plt.subplots(figsize=(6.4, 4.3))

    def line(cur, *a, **kw):
        xs = sorted(k for k in cur if np.isfinite(cur[k]))
        if xs:
            ax.plot(xs, [cur[x] for x in xs], *a, **kw)

    line(retrain, "--", color="#95a5a6", lw=1.6, marker="s", ms=4, label="Retrain each period")
    line(dann, "-", color="#2980b9", lw=1.6, marker="^", ms=4, label="DANN")
    line(cotta, "-", color="#e67e22", lw=1.5, marker="v", ms=4, label="CoTTA")
    line(deployed, "-", color="#c0392b", lw=1.9, marker="o", ms=4, label="Deployed model")
    line(ours_c, "-", color="#145a32", lw=2.3, marker="o", ms=5, label="Ours")

    ax.set_title("WF TemporalDrift: maintenance strategies")
    ax.set_xlabel("Days since training")
    ax.set_ylabel("Present-class Macro-$F_1$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best", framealpha=0.9)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(_root / f"{args.out}.{ext}", dpi=200 if ext == "png" else None)
    print(f"saved {args.out}.png/.pdf")

    # text dump
    print("\nday   retrain  dann   cotta  deployed  ours")
    for d in [0] + [DAYS[s] for s in FWD]:
        def g(c):
            return f"{c.get(d, float('nan')):.3f}"
        print(f"{d:>4}  {g(retrain)}  {g(dann)}  {g(cotta)}  {g(deployed)}  {g(ours_c)}")


if __name__ == "__main__":
    main()
