#!/usr/bin/env python
"""
CELL D of the schedule-x-machinery bridge: FLAT spending + BANK-REFIT machinery.

MEDIC's detv5 update machinery (weekly multinomial-LR head refit on the paid
bank; scripts/analysis/joint_repair_discriminative.py run with --decision
multinomial --bank paid --fast --shots current --holdout --K 10 --head_cap 150)
fed by the FLAT purchase schedule of cell A: 900 uniform-random flows per week
from the week's embedding subsample, bought with the IDENTICAL generator as
cell A (np.random.default_rng(sel_seed*100000 + week).choice(len(emb), 900,
replace=False)) -- so with the same --sel_seed, cells A and D buy the exact
same flows and differ ONLY in update machinery.

Faithful reproduction of the parent's multinomial paid-bank path (line refs =
joint_repair_discriminative.py; scripts/baselines/medic_informed_shots.py is
its verbatim copy):
  - features: raw 600-d embeddings (detv5 --feat raw).
  - head seeds: jr.SEEDS[:2] = [1, 2] (parent line 248, "head fit is costly");
    weekly P2 = mean over head seeds, exactly how the MEDIC corner is read.
  - bank, per head seed: source-week rows capped at head_cap=150 per class via
    the per-seed rng (lines 278-288, --bank paid so no evict) + ALL accumulated
    purchases from weeks < w, keyed by their true class, UNCAPPED (the parent
    leaves paid rows uncapped, lines 262-290; kept -- favorable recency) + the
    current week's 900 purchases (the analogue of the parent's current shots,
    lines 291-297), held out of that week's eval (lines 296, 333).
  - head: single process-global warm-start LogisticRegression shared across
    weeks AND seeds (parent's --fast, lines 302-316): max_iter 200 on the first
    fit, 30 afterwards; C=1.0, class_weight='balanced', lbfgs, n_jobs=-1;
    cold restart on class-set change.
  - decision: pred = head.predict(emb) EVERYWHERE (detv5 sets no --route, so
    the refit head replaces the deployed prediction globally, line 320).
  - eval: jr.macro_f1_all(lab[~held], pred[~held], arange(180)) -- P2, the
    all-180 absent->0 macro-F1 on the shared embedding subsample, identical to
    fig_maintenance_p2.p2 (algebraically: F1 = 2tp/(2tp+fp+fn), 0 when
    tp+fp==0 or tp+fn==0).

Judgment calls (documented, most-favorable-defensible):
  - "Which classes get head-refit": the parent refits ONE GLOBAL multinomial
    head every week regardless of flags -- flags only select which classes get
    fresh shots. Kept: global head, refit every week; every class bought that
    week enters the bank whether or not any detector would have flagged it.
  - Purchases accumulate uncapped (parent behavior for paid rows). By week 52
    a heavy class holds ~100s of purchased rows vs 150 capped source rows, so
    the bank drifts toward recent data for exactly the classes flat spending
    samples most -- the favorable direction for this cell.
  - true_labels of every eval week asserted bit-identical to
    results/inference_auditfix/week_16_vanilla_bs64 (embedding subsample rows).

Output: results/repair/flat_bankrefit_K900_week16_sel<SEL_SEED>_v01/metrics.json
        + results/inference/baseline_flat_bankrefit_w16_sel<SEL_SEED>/WEEK-2022-XX.npz
        (true_labels, pred_labels [head seed 1], pred_labels_s2 [head seed 2],
        embedding_indices, labeled_mask) -- audit trail; the official number is
        the in-script head-seed mean, the MEDIC-corner convention.

Run:  python scripts/baselines/flat_bankrefit_ctrl.py --sel_seed 42
CPU-only; via slurm_files/run_ctrl_bridge.slurm (cpu-killable).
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

BUDGET = 900                 # cell A's flat weekly buy
HEAD_CAP = 150               # detv5 --head_cap
C_REG = 1.0                  # detv5 default --C
HEAD_SEEDS = jr.SEEDS[:2]    # [1, 2] -- the exact detv5 head seeds
REF_WEEK = jr.REF_WEEK       # 16

_HEAD = None  # parent's --fast process-global warm-start head (shared across weeks AND seeds)


def fit_head(Xb, yb):
    """Parent lines 302-316 (--fast path) verbatim semantics."""
    global _HEAD
    if _HEAD is None:
        _HEAD = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                   solver='lbfgs', n_jobs=-1, warm_start=True)
    try:
        _HEAD.fit(Xb, yb)
    except Exception:   # class-set changed -> cold restart once
        _HEAD = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                   solver='lbfgs', n_jobs=-1, warm_start=True)
        _HEAD.fit(Xb, yb)
    _HEAD.max_iter = 30   # subsequent weeks start from the adjacent optimum
    return _HEAD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    ap.add_argument("--sel_seed", type=int, default=42,
                    help="seed for the RANDOM 900-flow weekly buy only (cell-A convention); "
                         "head/bank RNG = the parent's head seeds [1, 2]")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(
        ROOT, f"results/repair/flat_bankrefit_K900_week16_sel{args.sel_seed}_v01/metrics.json")
    npz_dir = os.path.join(ROOT, f"results/inference/baseline_flat_bankrefit_w16_sel{args.sel_seed}")
    os.makedirs(npz_dir, exist_ok=True)

    names = sorted(json.load(open(F.LABEL_MAP)).keys())
    n_classes = len(names)
    all_classes = np.arange(n_classes)

    src_emb, src_lab = jr.load_week(REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}

    paid_X, paid_y = [], []   # accumulated purchases from prior weeks (the paid bank)
    per_week = {}
    cumulative = 0

    for w in range(args.weeks[0], args.weeks[1] + 1):
        t0 = time.time()
        emb_e, lab_e = jr.load_week(w)
        d = np.load(os.path.join(F.INF_DIR, f"WEEK-2022-{w:02d}.npz"))
        idx = d["embedding_indices"]
        pred_e = d["pred_labels"][idx].astype(int)           # deployed frozen softmax head
        # bit-match: the eval labels ARE the vanilla cache subsample labels
        assert np.array_equal(lab_e, d["true_labels"][idx].astype(np.int64)), \
            f"week {w}: subsample labels differ from the vanilla cache"

        # --- CELL A's buy, verbatim generator: identical flows for identical sel_seed ---
        sel_rng = np.random.default_rng(args.sel_seed * 100000 + w)
        buy = sel_rng.choice(len(emb_e), BUDGET, replace=False)
        held = np.zeros(len(emb_e), bool)
        held[buy] = True
        Xcur = emb_e[buy].astype(np.float32)
        ycur = lab_e[buy].astype(np.int64)
        cumulative += len(buy)

        preds = {}
        p2_after, p2_frozen = [], []
        em = ~held
        for seed in HEAD_SEEDS:
            rng = np.random.default_rng(seed)
            Xb, yb = [], []
            # source week, per class capped at HEAD_CAP (parent paid-mode source rows)
            for cc, ii in src_by_class.items():
                jj = ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)]
                Xb.append(src_X[jj])
                yb.append(np.full(len(jj), cc))
            # paid bank: every prior week's purchases, keyed by true class, uncapped
            if paid_X:
                Xb.extend(paid_X)
                yb.extend(paid_y)
            # current week's purchases (held out of eval)
            Xb.append(Xcur)
            yb.append(ycur)
            Xb = np.vstack(Xb)
            yb = np.concatenate(yb)
            clf = fit_head(Xb, yb)
            pred = clf.predict(emb_e)                        # global replace (no --route)
            preds[seed] = pred.astype(np.int64)
            p2_after.append(jr.macro_f1_all(lab_e[em], pred[em], all_classes))
            p2_frozen.append(jr.macro_f1_all(lab_e[em], pred_e[em], all_classes))

        # purchases enter the bank for all future weeks
        paid_X.append(Xcur)
        paid_y.append(ycur)

        np.savez(os.path.join(npz_dir, f"WEEK-2022-{w:02d}.npz"),
                 true_labels=lab_e, pred_labels=preds[HEAD_SEEDS[0]],
                 pred_labels_s2=preds[HEAD_SEEDS[1]],
                 embedding_indices=idx, labeled_mask=held)

        pa, pf = float(np.mean(p2_after)), float(np.mean(p2_frozen))
        per_week[f"{w:02d}"] = {
            "labels_spent": int(len(buy)), "cumulative_labels": cumulative,
            "bank_rows": int(sum(len(x) for x in paid_X)),
            "p2_after": round(pa, 4), "p2_frozen": round(pf, 4),
            "p2_per_seed": [round(v, 4) for v in p2_after],
            "seconds": round(time.time() - t0, 1)}
        # parent-style line so curve_log-style regex tooling also parses this
        print(f"[wk {w:>2}] sel_seed={args.sel_seed} labels={len(buy)} cum={cumulative} | "
              f"globalF1 {pf:.4f} -> {pa:.4f} (Δ{pa - pf:+.4f})", flush=True)

        Path(out).parent.mkdir(parents=True, exist_ok=True)
        wk = sorted(per_week)
        fq = [k for k in wk if int(k) >= 41]
        json.dump({
            "experiment": "BRIDGE CELL D: flat 900/week purchases + MEDIC detv5 bank-refit "
                          "machinery (multinomial LR head, paid bank, head_cap 150, --fast, "
                          "holdout, global replace)",
            "parents": ["scripts/analysis/joint_repair_discriminative.py (machinery, "
                        "via its verbatim copy scripts/baselines/medic_informed_shots.py)",
                        "scripts/baselines/flat_random_ctrl.py (purchase schedule)"],
            "sel_seed": args.sel_seed, "head_seeds": HEAD_SEEDS,
            "source_week": REF_WEEK, "budget_per_week": BUDGET,
            "p2_whole": float(np.mean([per_week[k]["p2_after"] for k in wk])),
            "p2_final_quarter": float(np.mean([per_week[k]["p2_after"] for k in fq])) if fq else None,
            "p2_frozen_whole": float(np.mean([per_week[k]["p2_frozen"] for k in wk])),
            "weeks": per_week}, open(out, "w"), indent=2)

    print(f"done; cumulative labels: {cumulative} -> {out}")


if __name__ == "__main__":
    main()
