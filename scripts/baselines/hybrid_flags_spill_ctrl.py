#!/usr/bin/env python
"""
HYBRID purchase schedule "flags-first, spill flat" + BANK-REFIT machinery.

Question: does MEDIC's flag information ADD value on top of flat coverage at
the same budget?  Cell D (scripts/baselines/flat_bankrefit_ctrl.py) showed
flat-900/week random purchases through the detv5 bank-refit machinery beat
targeted (MEDIC) spending.  This cell keeps cell D's budget (900/week) and
machinery EXACTLY, changing only WHICH flows the 900 labels buy:

  1. FLAGS FIRST: every application flagged by the detv5 detector in week w
     (results/detection_round2/flags_v5_week16.npz) gets up to K=10 randomly
     selected flows of its true class, following the PARENT's
     (scripts/analysis/joint_repair_discriminative.py, --decision multinomial
     --shots current) shot logic verbatim:
         eligible: flagged AND (lab == c).sum() >= 15   (line 238)
         kc = min(10, max(5, n_c - 10))                 (line 294)
     drawn without replacement from the week's embedding subsample with the
     dedicated selection generator (sel_seed*100000 + week, the cell-A/D
     convention; purchases are a single real-world action, identical across
     head seeds).
  2. CAP RULE (documented): if the flag-designated purchases exceed the
     weekly budget of 900, the pooled flag buys are uniformly downsampled to
     exactly 900 with the same sel_rng ("flags priority": no spill that week;
     the downsample is uniform over the pooled flag rows, so each flagged
     class keeps ~kc * 900/total shots -- coverage of every flagged app is
     preserved in expectation rather than serving some apps fully and
     dropping others).  flags_v5 flags 19..140 apps/week over weeks 17-52, so
     the cap binds from roughly week 28 onward (>= ~91 flags * 10 > 900).
  3. SPILL FLAT: the remaining budget (900 - flag labels) is spent on
     uniformly random flows from the rest of the week's subsample (excluding
     already-bought flows), same sel_rng.  Every week spends exactly 900
     labels -> 32,400 over weeks 17-52, bit-matching cell A/D's budget.

UPDATE MACHINERY: byte-identical to cell D / detv5 paid-bank multinomial path
(see flat_bankrefit_ctrl.py docstring): head seeds jr.SEEDS[:2]=[1,2];
source week capped at head_cap=150/class per head-seed rng; paid bank =
ALL accumulated purchases from weeks < w keyed by true class, uncapped;
current week's 900 purchases in the fit and HELD OUT of that week's eval;
single process-global warm-start LogisticRegression (--fast: max_iter 200
first fit then 30, C=1.0, balanced, lbfgs); pred = head.predict everywhere
(global replace, no routing); eval = jr.macro_f1_all(lab[~held], pred[~held],
arange(180)) -- P2, all-180 absent->0 macro-F1 on the shared embedding
subsample of results/inference_auditfix/week_16_vanilla_bs64 (true_labels
asserted bit-identical to the cache subsample every week).

Output: results/inference/baseline_hybrid_spill_w16_sel<SEL_SEED>/WEEK-2022-XX.npz
        (true_labels, pred_labels [head seed 1], pred_labels_s2 [head seed 2],
        embedding_indices, labeled_mask for that week's buys)
        + summary.json (per week: flags served, flag labels, spill labels,
        cumulative, p2).  Official numbers = the canonical recompute from the
        saved npz via fig_maintenance_p2.curve_dir (seed-1 pred_labels), the
        exact convention the cell D corner numbers (FQ 0.7271/0.7292) use.

Run:  python scripts/baselines/hybrid_flags_spill_ctrl.py --sel_seed 42
CPU-only; via slurm_files/run_ctrl_hybrid.slurm (cpu-killable).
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

BUDGET = 900                 # cell A/D's flat weekly budget
KSHOT = 10                   # detv5 --K
HEAD_CAP = 150               # detv5 --head_cap
C_REG = 1.0                  # detv5 default --C
HEAD_SEEDS = jr.SEEDS[:2]    # [1, 2] -- the exact detv5 head seeds
REF_WEEK = jr.REF_WEEK       # 16
FLAGS_NPZ = os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz")

_HEAD = None  # parent's --fast process-global warm-start head (shared across weeks AND seeds)


def fit_head(Xb, yb):
    """Parent lines 302-316 (--fast path) verbatim semantics (= cell D)."""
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


def buy_hybrid(lab, flagged, sel_rng):
    """Flags-first (parent detv5 shot rule), uniform-downsample cap at BUDGET,
    then flat random spill to exactly BUDGET.  Returns (buy, n_flag, served)."""
    flag_idx = []
    served = 0
    for c in sorted(flagged):
        ci = np.where(lab == c)[0]
        n_c = len(ci)
        if n_c < 15:                       # parent line 238: repairable needs >= 15
            continue
        kc = min(KSHOT, max(5, n_c - 10))  # parent line 294: adaptive current-shot K
        flag_idx.append(sel_rng.choice(ci, kc, replace=False))
        served += 1
    flag_buy = np.concatenate(flag_idx) if flag_idx else np.zeros(0, dtype=np.int64)
    if len(flag_buy) > BUDGET:             # CAP RULE: uniform downsample of the pool
        flag_buy = sel_rng.choice(flag_buy, BUDGET, replace=False)
        served = len(np.unique(lab[flag_buy]))   # every class keeps shots w.h.p.; recount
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
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    ap.add_argument("--sel_seed", type=int, default=42,
                    help="seed for the weekly purchase only (cell-A/D convention); "
                         "head/bank RNG = the parent's head seeds [1, 2]")
    ap.add_argument("--flags", default=FLAGS_NPZ)
    args = ap.parse_args()
    npz_dir = os.path.join(ROOT, f"results/inference/baseline_hybrid_spill_w16_sel{args.sel_seed}")
    os.makedirs(npz_dir, exist_ok=True)
    out = os.path.join(npz_dir, "summary.json")

    _f = np.load(args.flags)
    FV = {int(w): _f["flags"][i].astype(bool) for i, w in enumerate(_f["weeks"])}

    names = sorted(json.load(open(F.LABEL_MAP)).keys())
    n_classes = len(names)
    all_classes = np.arange(n_classes)

    src_emb, src_lab = jr.load_week(REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}

    paid_X, paid_y = [], []   # accumulated purchases from prior weeks (the paid bank)
    per_week = {}
    cumulative = cum_flag = cum_spill = 0

    for w in range(args.weeks[0], args.weeks[1] + 1):
        t0 = time.time()
        emb_e, lab_e = jr.load_week(w)
        d = np.load(os.path.join(F.INF_DIR, f"WEEK-2022-{w:02d}.npz"))
        idx = d["embedding_indices"]
        pred_e = d["pred_labels"][idx].astype(int)           # deployed frozen softmax head
        # bit-match: the eval labels ARE the vanilla cache subsample labels
        assert np.array_equal(lab_e, d["true_labels"][idx].astype(np.int64)), \
            f"week {w}: subsample labels differ from the vanilla cache"

        flagged = np.where(FV.get(w, np.zeros(n_classes, bool)))[0]

        # --- THE ONE CHANGE vs cell D: hybrid flags-first / spill-flat buy ---
        sel_rng = np.random.default_rng(args.sel_seed * 100000 + w)
        buy, n_flag, served = buy_hybrid(lab_e, flagged, sel_rng)
        assert len(buy) == BUDGET and len(np.unique(buy)) == BUDGET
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
            "n_flagged": int(len(flagged)), "flags_served": int(served),
            "flag_labels": int(n_flag), "spill_labels": int(n_spill),
            "capped": bool(n_spill == 0 and n_flag == BUDGET),
            "labels_spent": BUDGET, "cumulative_labels": cumulative,
            "cumulative_flag": cum_flag, "cumulative_spill": cum_spill,
            "bank_rows": int(sum(len(x) for x in paid_X)),
            "p2_after": round(pa, 4), "p2_frozen": round(pf, 4),
            "p2_per_seed": [round(v, 4) for v in p2_after],
            "seconds": round(time.time() - t0, 1)}
        print(f"[wk {w:>2}] sel_seed={args.sel_seed} flagged={len(flagged)} served={served} "
              f"flag={n_flag} spill={n_spill} cum={cumulative} | "
              f"globalF1 {pf:.4f} -> {pa:.4f} (Δ{pa - pf:+.4f})", flush=True)

        wk = sorted(per_week)
        fq = [k for k in wk if int(k) >= 41]
        json.dump({
            "experiment": "HYBRID flags-first/spill-flat purchases (900/week) + MEDIC detv5 "
                          "bank-refit machinery (multinomial LR head, paid bank, head_cap 150, "
                          "--fast, holdout, global replace)",
            "parents": ["scripts/baselines/flat_bankrefit_ctrl.py (machinery + spill schedule)",
                        "scripts/analysis/joint_repair_discriminative.py (flag shot rule: "
                        "flagged & n_c>=15, kc=min(10,max(5,n_c-10)))"],
            "cap_rule": "if pooled flag buys exceed 900, uniformly downsample the pool to 900 "
                        "with sel_rng (flags priority, no spill that week)",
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
