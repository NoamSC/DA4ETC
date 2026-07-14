#!/usr/bin/env python
"""
Canonical eval + crossover for the sparse-drift experiment.

Recomputes all-180 macro-F1 (absent->0) EXACTLY as scripts/analysis/fig_maintenance_p2.p2,
from the saved per-week npz of each arm (pred_labels = head seed 1, purchases
excluded via labeled_mask), and verifies true_labels bit-consistency against the
synthetic UNTOUCHED stream (results/inference/synth_sparse_k{K}) for each week.

For each k in {5,15,30,60} reports:
  untouched FQ, targeted FQ, flat FQ (mean over 2 sel seeds), delta = targeted-flat,
  and gap-closed for targeted / flat vs untouched (per-k local retrain ceiling
  approximated by the k=0 healthy FQ is NOT used; we report raw FQ + gap over
  untouched using the shared retrain ceiling if available, else raw delta).

KEY OUTPUT: crossover k* where (targeted - flat) changes sign; figure
figs/repair/fig_sparse_crossover.png.

The in-script FQ of each runner (metrics.json p2_final_quarter, head-seed mean) is
the official number; this recompute is the fig_maintenance_p2 cross-check on the
seed-1 npz (must agree to ~0.002, the seed-mean-vs-seed1 band).

Run: python scripts/scratch/sparse_eval.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
N = 180
WEEKS = list(range(17, 53))
FQ = [w for w in WEEKS if w >= 41]
K_LEVELS = [5, 15, 30, 60]


def p2(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def synth_ref(k, w):
    """The synthetic untouched stream's subsample true_labels (the reference)."""
    d = np.load(os.path.join(ROOT, f"results/inference/synth_sparse_k{k}/WEEK-2022-{w:02d}.npz"))
    idx = d["embedding_indices"]
    return d["true_labels"][idx].astype(np.int64)


def curve(k, arm_dir):
    """P2 per week from an arm's saved npz, purchases excluded, seed-1 preds,
    true_labels asserted bit-identical to the synthetic reference stream."""
    out = {}
    for w in WEEKS:
        p = os.path.join(ROOT, arm_dir, f"WEEK-2022-{w:02d}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        idx = d["embedding_indices"]
        t = d["true_labels"][idx].astype(np.int64)
        ref = synth_ref(k, w)
        assert np.array_equal(t, ref), f"{arm_dir} wk{w}: true_labels differ from synth reference"
        pr = d["pred_labels"][idx].astype(np.int64) if "pred_labels" in d.files else None
        if "labeled_mask" in d.files:
            keep = ~d["labeled_mask"][idx].astype(bool) if len(d["labeled_mask"]) == len(d["true_labels"]) \
                else ~d["labeled_mask"].astype(bool)
            t, pr = t[keep], pr[keep]
        out[w] = p2(t, pr)
    return out


def fq_mean(cur):
    v = [cur[w] for w in FQ if w in cur]
    return float(np.mean(v)) if v else float("nan")


def whole_mean(cur):
    v = [cur[w] for w in WEEKS if w in cur]
    return float(np.mean(v)) if v else float("nan")


def main():
    rows = {}
    # sanity anchors
    sanity = {}
    for k in ["full", 0]:
        d = f"results/inference/sparse_k{k}_untouched"
        if os.path.isdir(os.path.join(ROOT, d)):
            c = curve(k, d)
            sanity[str(k)] = {"untouched_FQ": fq_mean(c), "untouched_whole": whole_mean(c)}

    per_k = {}
    for k in K_LEVELS:
        unt = curve(k, f"results/inference/sparse_k{k}_untouched")
        tgt = curve(k, f"results/inference/sparse_k{k}_targeted")
        flats = []
        for s in (42, 7):
            fd = f"results/inference/sparse_k{k}_flat_sel{s}"
            if os.path.isdir(os.path.join(ROOT, fd)):
                flats.append(curve(k, fd))
        unt_fq = fq_mean(unt)
        tgt_fq = fq_mean(tgt)
        flat_fq_seeds = [fq_mean(f) for f in flats]
        flat_fq = float(np.mean(flat_fq_seeds)) if flat_fq_seeds else float("nan")
        per_k[k] = {
            "untouched_FQ": unt_fq, "targeted_FQ": tgt_fq,
            "flat_FQ": flat_fq, "flat_FQ_seeds": flat_fq_seeds,
            "delta_targeted_minus_flat": tgt_fq - flat_fq,
            "untouched_whole": whole_mean(unt),
            "targeted_whole": whole_mean(tgt),
            "flat_whole": float(np.mean([whole_mean(f) for f in flats])) if flats else float("nan"),
        }
        print(f"k={k:>3} | untouched {unt_fq:.4f}  targeted {tgt_fq:.4f}  "
              f"flat {flat_fq:.4f}  (t-f {tgt_fq-flat_fq:+.4f})", flush=True)

    # crossover: k* where delta changes sign
    ks = K_LEVELS
    deltas = [per_k[k]["delta_targeted_minus_flat"] for k in ks]
    kstar = None
    for i in range(len(ks) - 1):
        if deltas[i] > 0 and deltas[i + 1] <= 0:
            # linear interp on the sign change
            x0, x1 = ks[i], ks[i + 1]; y0, y1 = deltas[i], deltas[i + 1]
            kstar = x0 + (x1 - x0) * y0 / (y0 - y1)
            break

    # gap-closed relative to untouched, denominator = healthy k=0 FQ (drift-free ceiling)
    ceil_fq = sanity.get("0", {}).get("untouched_FQ", None)
    gap = {}
    if ceil_fq:
        for k in K_LEVELS:
            u = per_k[k]["untouched_FQ"]
            denom = ceil_fq - u
            if denom > 1e-6:
                gap[k] = {"targeted": (per_k[k]["targeted_FQ"] - u) / denom,
                          "flat": (per_k[k]["flat_FQ"] - u) / denom}

    result = {"per_k": per_k, "sanity": sanity, "crossover_kstar": kstar,
              "gap_closed_vs_untouched_ceil_k0": gap, "ceiling_k0_FQ": ceil_fq}
    op = os.path.join(ROOT, "figs/isolation_w16/sparse_crossover_results.json")
    json.dump(result, open(op, "w"), indent=2)
    print(f"\ncrossover k* = {kstar}\nsanity: {sanity}\n-> {op}", flush=True)

    # ---- figure: FQ macro-F1 vs k for the three arms, + the targeted-flat gap ----
    ks = K_LEVELS
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.8))
    ax.plot(ks, [per_k[k]["targeted_FQ"] for k in ks], "-o", color="#145a32", lw=2,
            label="Targeted (flags $\\cap S_k$)")
    ax.plot(ks, [per_k[k]["flat_FQ"] for k in ks], "-s", color="#16a085", lw=2,
            label="Flat random ($B=10k$/wk)")
    ax.plot(ks, [per_k[k]["untouched_FQ"] for k in ks], "--^", color="#c0392b", lw=1.6,
            label="Untouched")
    ax.set_xlabel("Number of drifting applications $k$")
    ax.set_ylabel("Final-quarter macro-$F_1$ (180 apps)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    # right panel: the crossover, targeted - flat vs k
    dvals = [per_k[k]["delta_targeted_minus_flat"] for k in ks]
    ax2.axhline(0, color="#7f8c8d", lw=1)
    ax2.axhspan(-0.002, 0.002, color="#bdc3c7", alpha=0.4, label="flat-seed noise band")
    ax2.plot(ks, dvals, "-o", color="#2c3e50", lw=2)
    if kstar:
        ax2.axvline(kstar, ls=":", color="#c0392b", lw=1.3,
                    label=f"crossover $k^*\\approx{kstar:.0f}$")
    ax2.set_xlabel("Number of drifting applications $k$")
    ax2.set_ylabel("targeted $-$ flat FQ macro-$F_1$")
    ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(ROOT, "figs/repair/fig_sparse_crossover.png"), dpi=200)
    print("wrote figs/repair/fig_sparse_crossover.png", flush=True)


if __name__ == "__main__":
    main()
