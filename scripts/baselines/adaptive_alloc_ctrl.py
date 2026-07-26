#!/usr/bin/env python
"""
ADAPTIVE ALLOCATION purchase schedule + BANK-REFIT machinery.

The tau x K grid and the hybrid flags-first/spill cell all spend a UNIFORM K
per flagged application.  This cell instead spends the same weekly ~900-label
budget UNEVENLY across the flagged applications, in proportion to a
deployment-legal severity weight, then spills any remainder flat.  This is the
most plausible way targeted labeling could out-perform flat/uniform-K: pour the
labels where the detector says the damage is worst.

Two weight modes (--weight):
  * resid  : w_c = max(R_corr[week, c], 0), the BBSE-corrected entropy residual
             magnitude for the flagged class in the current week, read from
             figs/isolation_w16/isolation_scores_cache.npz (week_nums indexing).
             NaN residuals -> weight 0 (fall to the floor).  Only the POSITIVE
             part is used (negative residual = the class looks HEALTHIER than
             reference, no reason to spend more there).  This is exactly the
             signal the paper's detector emits, so "allocate proportional to
             R_corr" is the honest best-case for severity-driven targeting.
  * region : w_c = predicted-region volume = # flows the DEPLOYED frozen model
             predicts INTO class c this week (from the cached pred_labels).
             Deployment-legal (no ground truth), and directly proxies "how many
             live decisions this class governs", i.e. where mislabeling costs
             most throughput.

Allocation (per week, over the ELIGIBLE flagged apps, parent rule
flagged AND (lab==c).sum() >= 15):
  1. raw_c = FLOOR + round( (BUDGET - FLOOR*n_elig) * w_c / sum(w) )   (Hondt-free
     largest-remainder is overkill; simple proportional + floor + clip is used).
  2. clip each class to the flows actually available (<= n_c) and to a per-class
     CAP (default 60) so no single class devours the week; leftover from clipping
     is redistributed once more proportionally, then anything still unspent SPILLS
     FLAT (uniform random over the rest of the subsample), exactly like the hybrid
     cell -- so every week spends exactly BUDGET=900 labels -> 32,400 total.
  FLOOR guarantees every eligible flagged app gets >=FLOOR shots (default 5),
  matching the "everyone flagged gets a minimum look" intuition while letting the
  severity weight decide the rest.

Everything downstream of the buy (paid bank, source cap 150, warm-start
multinomial LR head, 2 head seeds, holdout, global replace, P2 macro_f1_all over
all 180 classes on the week_16_vanilla_bs64 subsample) is BYTE-IDENTICAL to
scripts/baselines/flat_bankrefit_ctrl.py (cell D) and
scripts/baselines/hybrid_flags_spill_ctrl.py.  The ONLY change is buy_adaptive().

Output: results/inference/baseline_adaptive_<weight>_w16_sel<SEL>/WEEK-2022-XX.npz
        + results/repair/adaptive_<weight>_week16_sel<SEL>_v01/metrics.json
        (per week: flagged, served, flag_labels, spill_labels, cumulative, p2).
Official number = in-script head-seed-mean p2_after (the cell-D / MEDIC convention;
the parent-style "globalF1 X -> Y" line is also printed for canonical log parsing).

Run:  python scripts/baselines/adaptive_alloc_ctrl.py --weight resid --sel_seed 42
CPU-only; via slurm_files/run_ctrl_adaptive.slurm (cpu-killable, NO --gres).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
import few_shot_repair_loop as F
import joint_repair_allflagged as jr
from sklearn.linear_model import LogisticRegression

BUDGET = 900
HEAD_CAP = 150
C_REG = 1.0
HEAD_SEEDS = jr.SEEDS[:2]     # [1, 2]
REF_WEEK = jr.REF_WEEK        # 16
FLAGS_NPZ = os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz")
ISO_CACHE = os.path.join(ROOT, "figs/isolation_w16/isolation_scores_cache.npz")
FLOOR = 5
PER_CLASS_CAP = 60

_HEAD = None


def fit_head(Xb, yb):
    """Parent --fast path verbatim semantics (= cell D)."""
    global _HEAD
    if _HEAD is None:
        _HEAD = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                   solver='lbfgs', n_jobs=-1, warm_start=True)
    try:
        _HEAD.fit(Xb, yb)
    except Exception:
        _HEAD = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                   solver='lbfgs', n_jobs=-1, warm_start=True)
        _HEAD.fit(Xb, yb)
    _HEAD.max_iter = 30
    return _HEAD


def _alloc_counts(weights, n_avail, budget):
    """Proportional-with-floor allocation of `budget` over classes with the given
    non-negative `weights`, each capped at min(n_avail_c, PER_CLASS_CAP).  Returns
    an int array of counts summing to <= budget (any shortfall spills flat)."""
    n = len(weights)
    caps = np.minimum(n_avail, PER_CLASS_CAP)
    if n == 0:
        return np.zeros(0, dtype=int)
    counts = np.minimum(FLOOR, caps).astype(int)   # floor, but never above availability
    remaining = budget - counts.sum()
    if remaining <= 0:
        return counts
    w = np.asarray(weights, dtype=float)
    # two redistribution passes: proportional to weight, honoring caps
    for _ in range(2):
        room = caps - counts
        active = room > 0
        wsum = w[active].sum()
        if remaining <= 0 or not active.any() or wsum <= 0:
            break
        share = np.zeros(n)
        share[active] = np.floor(remaining * w[active] / wsum).astype(int)
        share = np.minimum(share, room).astype(int)
        counts += share
        remaining = budget - counts.sum()
    # hand out any integer remainder to the highest-weight classes with room
    if remaining > 0:
        order = np.argsort(-w)
        for c in order:
            if remaining <= 0:
                break
            room_c = caps[c] - counts[c]
            take = min(room_c, remaining)
            if take > 0:
                counts[c] += take
                remaining -= take
    return counts


def buy_adaptive(lab, flagged, weight_c, sel_rng):
    """Allocate BUDGET across ELIGIBLE flagged classes proportional to weight_c,
    buy random flows of each class, then spill flat.  Returns (buy, n_flag, served)."""
    elig = []
    for c in sorted(flagged):
        ci = np.where(lab == c)[0]
        if len(ci) < 15:                 # parent line 238: repairable needs >= 15
            continue
        elig.append(c)
    if not elig:
        buy = sel_rng.choice(len(lab), BUDGET, replace=False)
        return buy, 0, 0
    n_avail = np.array([np.sum(lab == c) for c in elig])
    w = np.array([max(float(weight_c.get(c, 0.0)), 0.0) for c in elig])
    counts = _alloc_counts(w, n_avail, BUDGET)
    flag_idx = []
    served = 0
    for c, k in zip(elig, counts):
        if k <= 0:
            continue
        ci = np.where(lab == c)[0]
        flag_idx.append(sel_rng.choice(ci, int(k), replace=False))
        served += 1
    flag_buy = np.concatenate(flag_idx) if flag_idx else np.zeros(0, dtype=np.int64)
    n_flag = len(flag_buy)
    spill_n = BUDGET - n_flag
    if spill_n > 0:
        rest = np.setdiff1d(np.arange(len(lab)), flag_buy, assume_unique=False)
        spill = sel_rng.choice(rest, spill_n, replace=False)
        buy = np.concatenate([flag_buy, spill])
    else:
        buy = flag_buy
    return buy, n_flag, served


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", choices=["resid", "region"], required=True)
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    ap.add_argument("--sel_seed", type=int, default=42)
    ap.add_argument("--flags", default=FLAGS_NPZ)
    args = ap.parse_args()

    npz_dir = os.path.join(ROOT, f"results/inference/baseline_adaptive_{args.weight}_w16_sel{args.sel_seed}")
    os.makedirs(npz_dir, exist_ok=True)
    out = os.path.join(ROOT, f"results/repair/adaptive_{args.weight}_week16_sel{args.sel_seed}_v01/metrics.json")

    _f = np.load(args.flags)
    FV = {int(w): _f["flags"][i].astype(bool) for i, w in enumerate(_f["weeks"])}

    _iso = np.load(ISO_CACHE)
    iso_wn = _iso["week_nums"]
    iso_R = _iso["R_corr"]
    iso_idx = {int(w): i for i, w in enumerate(iso_wn)}

    names = sorted(json.load(open(F.LABEL_MAP)).keys())
    n_classes = len(names)
    all_classes = np.arange(n_classes)

    src_emb, src_lab = jr.load_week(REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}

    paid_X, paid_y = [], []
    per_week = {}
    cumulative = cum_flag = cum_spill = 0

    for w in range(args.weeks[0], args.weeks[1] + 1):
        t0 = time.time()
        emb_e, lab_e = jr.load_week(w)
        d = np.load(os.path.join(F.INF_DIR, f"WEEK-2022-{w:02d}.npz"))
        idx = d["embedding_indices"]
        pred_e = d["pred_labels"][idx].astype(int)
        assert np.array_equal(lab_e, d["true_labels"][idx].astype(np.int64)), \
            f"week {w}: subsample labels differ from the vanilla cache"

        flagged = np.where(FV.get(w, np.zeros(n_classes, bool)))[0]

        # --- deployment-legal per-class weight ---
        if args.weight == "resid":
            r = iso_R[iso_idx[w]]                     # (180,) signed residual, may hold NaN
            weight_c = {int(c): (0.0 if np.isnan(r[c]) else max(float(r[c]), 0.0))
                        for c in flagged}
        else:  # region: # flows the deployed frozen model predicts into class c
            reg = np.bincount(pred_e, minlength=n_classes)
            weight_c = {int(c): float(reg[c]) for c in flagged}

        sel_rng = np.random.default_rng(args.sel_seed * 100000 + w)
        buy, n_flag, served = buy_adaptive(lab_e, flagged, weight_c, sel_rng)
        assert len(buy) == BUDGET and len(np.unique(buy)) == BUDGET, \
            f"week {w}: buy={len(buy)} unique={len(np.unique(buy))}"
        held = np.zeros(len(emb_e), bool)
        held[buy] = True
        Xcur = emb_e[buy].astype(np.float32)
        ycur = lab_e[buy].astype(np.int64)
        n_spill = BUDGET - n_flag
        cumulative += BUDGET
        cum_flag += n_flag
        cum_spill += n_spill

        preds = {}
        p2_after, p2_frozen = [], []
        em = ~held
        for seed in HEAD_SEEDS:
            rng = np.random.default_rng(seed)
            Xb, yb = [], []
            for cc, ii in src_by_class.items():
                jj = ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)]
                Xb.append(src_X[jj])
                yb.append(np.full(len(jj), cc))
            if paid_X:
                Xb.extend(paid_X)
                yb.extend(paid_y)
            Xb.append(Xcur)
            yb.append(ycur)
            Xb = np.vstack(Xb)
            yb = np.concatenate(yb)
            clf = fit_head(Xb, yb)
            pred = clf.predict(emb_e)
            preds[seed] = pred.astype(np.int64)
            p2_after.append(jr.macro_f1_all(lab_e[em], pred[em], all_classes))
            p2_frozen.append(jr.macro_f1_all(lab_e[em], pred_e[em], all_classes))

        paid_X.append(Xcur)
        paid_y.append(ycur)

        np.savez(os.path.join(npz_dir, f"WEEK-2022-{w:02d}.npz"),
                 true_labels=lab_e, pred_labels=preds[HEAD_SEEDS[0]],
                 pred_labels_s2=preds[HEAD_SEEDS[1]],
                 embedding_indices=idx, labeled_mask=held)

        pa, pf = float(np.mean(p2_after)), float(np.mean(p2_frozen))
        per_week[f"{w:02d}"] = {
            "n_flagged": int(len(flagged)), "flags_served": int(served),
            "flag_labels": int(n_flag), "spill_labels": int(n_spill),
            "labels_spent": BUDGET, "cumulative_labels": cumulative,
            "cumulative_flag": cum_flag, "cumulative_spill": cum_spill,
            "bank_rows": int(sum(len(x) for x in paid_X)),
            "p2_after": round(pa, 4), "p2_frozen": round(pf, 4),
            "p2_per_seed": [round(v, 4) for v in p2_after],
            "seconds": round(time.time() - t0, 1)}
        print(f"[wk {w:>2}] weight={args.weight} sel_seed={args.sel_seed} "
              f"flagged={len(flagged)} served={served} flag={n_flag} spill={n_spill} "
              f"cum={cumulative} | globalF1 {pf:.4f} -> {pa:.4f} (Δ{pa - pf:+.4f})", flush=True)

        Path(out).parent.mkdir(parents=True, exist_ok=True)
        wk = sorted(per_week)
        fq = [k for k in wk if int(k) >= 41]
        json.dump({
            "experiment": f"ADAPTIVE ALLOCATION ({args.weight}) purchases (900/week) + MEDIC "
                          "detv5 bank-refit machinery (multinomial LR head, paid bank, "
                          "head_cap 150, --fast, holdout, global replace)",
            "parents": ["scripts/baselines/flat_bankrefit_ctrl.py (machinery + spill)",
                        "scripts/baselines/hybrid_flags_spill_ctrl.py (flag shot / spill)"],
            "weight_mode": args.weight,
            "alloc_rule": f"floor={FLOOR}, per_class_cap={PER_CLASS_CAP}, "
                          "proportional-to-weight redistribution, then flat spill to 900",
            "flags": args.flags, "sel_seed": args.sel_seed, "head_seeds": HEAD_SEEDS,
            "source_week": REF_WEEK, "budget_per_week": BUDGET,
            "labels_total": cumulative, "labels_flag": cum_flag, "labels_spill": cum_spill,
            "p2_whole": float(np.mean([per_week[k]["p2_after"] for k in wk])),
            "p2_final_quarter": float(np.mean([per_week[k]["p2_after"] for k in fq])) if fq else None,
            "p2_frozen_whole": float(np.mean([per_week[k]["p2_frozen"] for k in wk])),
            "weeks": per_week}, open(out, "w"), indent=2)

    print(f"done; labels total={cumulative} flag={cum_flag} spill={cum_spill} -> {out}")


if __name__ == "__main__":
    main()
