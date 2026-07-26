#!/usr/bin/env python
"""
FLAG-EVERYONE purchase schedule + BANK-REFIT machinery.

Bridges targeted (per-flag K shots on a detector-selected subset) and flat
(900 uniform-random flows).  Here EVERY application PRESENT in the current
week's subsample (>=15 flows, the parent's repairable threshold) gets a small,
CLASS-UNIFORM number of random shots -- no detector, no severity weight, just
"buy a few of everyone who showed up".  With ~180 present classes and a 900
weekly budget that is ~5 shots/class; the exact per-class K is chosen so the
total lands as close to 900 as availability allows, and any remainder SPILLS
FLAT (uniform random over the rest of the subsample) so every week spends
exactly BUDGET=900 -> 32,400 over weeks 17-52 (bit-matching cell A/D/hybrid).

This is the "class-uniform coverage" corner: it removes flat spending's
proportional-to-volume bias (flat buys 900 uniformly over FLOWS, so heavy
classes dominate) and replaces it with equal shots PER CLASS -- the coverage
pattern a naive "label a handful of every app every week" operator would use,
and the strongest non-detector way targeting/coverage could differ from flat.

Everything downstream of the buy (paid bank, source cap 150, warm-start
multinomial LR head, 2 head seeds, holdout, global replace, P2 macro_f1_all
over all 180 classes on the week_16_vanilla_bs64 subsample) is BYTE-IDENTICAL
to scripts/baselines/flat_bankrefit_ctrl.py (cell D).  ONLY buy_everyone()
differs.

Output: results/inference/baseline_flag_everyone_w16_sel<SEL>/WEEK-2022-XX.npz
        + results/repair/flag_everyone_week16_sel<SEL>_v01/metrics.json
Official number = in-script head-seed-mean p2_after (cell-D / MEDIC convention);
parent-style "globalF1 X -> Y" line also printed for canonical log parsing.

Run:  python scripts/baselines/flag_everyone_ctrl.py --sel_seed 42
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
PRESENT_MIN = 15             # parent line 238: repairable class needs >= 15 flows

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


def buy_everyone(lab, sel_rng):
    """Class-uniform K shots for every PRESENT class (>=15 flows), then flat spill
    to BUDGET.  K = floor(BUDGET / n_present) (>=1), classes with < K flows take all
    they have; remainder spills flat.  Returns (buy, n_uniform, served)."""
    present = [int(c) for c in np.unique(lab) if np.sum(lab == c) >= PRESENT_MIN]
    n_present = len(present)
    if n_present == 0:
        buy = sel_rng.choice(len(lab), BUDGET, replace=False)
        return buy, 0, 0
    k = max(1, BUDGET // n_present)         # ~5 at 180 present classes
    idx_list = []
    served = 0
    for c in present:
        ci = np.where(lab == c)[0]
        take = min(k, len(ci))
        idx_list.append(sel_rng.choice(ci, take, replace=False))
        served += 1
    uni_buy = np.concatenate(idx_list) if idx_list else np.zeros(0, dtype=np.int64)
    if len(uni_buy) > BUDGET:               # never happens for k=floor, but guard
        uni_buy = sel_rng.choice(uni_buy, BUDGET, replace=False)
    n_uniform = len(uni_buy)
    spill_n = BUDGET - n_uniform
    if spill_n > 0:
        rest = np.setdiff1d(np.arange(len(lab)), uni_buy, assume_unique=False)
        spill = sel_rng.choice(rest, spill_n, replace=False)
        buy = np.concatenate([uni_buy, spill])
    else:
        buy = uni_buy
    return buy, n_uniform, served


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    ap.add_argument("--sel_seed", type=int, default=42)
    args = ap.parse_args()

    npz_dir = os.path.join(ROOT, f"results/inference/baseline_flag_everyone_w16_sel{args.sel_seed}")
    os.makedirs(npz_dir, exist_ok=True)
    out = os.path.join(ROOT, f"results/repair/flag_everyone_week16_sel{args.sel_seed}_v01/metrics.json")

    names = sorted(json.load(open(F.LABEL_MAP)).keys())
    n_classes = len(names)
    all_classes = np.arange(n_classes)

    src_emb, src_lab = jr.load_week(REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}

    paid_X, paid_y = [], []
    per_week = {}
    cumulative = cum_uni = cum_spill = 0

    for w in range(args.weeks[0], args.weeks[1] + 1):
        t0 = time.time()
        emb_e, lab_e = jr.load_week(w)
        d = np.load(os.path.join(F.INF_DIR, f"WEEK-2022-{w:02d}.npz"))
        idx = d["embedding_indices"]
        pred_e = d["pred_labels"][idx].astype(int)
        assert np.array_equal(lab_e, d["true_labels"][idx].astype(np.int64)), \
            f"week {w}: subsample labels differ from the vanilla cache"

        sel_rng = np.random.default_rng(args.sel_seed * 100000 + w)
        buy, n_uni, served = buy_everyone(lab_e, sel_rng)
        assert len(buy) == BUDGET and len(np.unique(buy)) == BUDGET, \
            f"week {w}: buy={len(buy)} unique={len(np.unique(buy))}"
        held = np.zeros(len(emb_e), bool)
        held[buy] = True
        Xcur = emb_e[buy].astype(np.float32)
        ycur = lab_e[buy].astype(np.int64)
        n_spill = BUDGET - n_uni
        cumulative += BUDGET
        cum_uni += n_uni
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
            "n_present": int(served), "uniform_labels": int(n_uni),
            "spill_labels": int(n_spill), "labels_spent": BUDGET,
            "cumulative_labels": cumulative, "cumulative_uniform": cum_uni,
            "cumulative_spill": cum_spill,
            "bank_rows": int(sum(len(x) for x in paid_X)),
            "p2_after": round(pa, 4), "p2_frozen": round(pf, 4),
            "p2_per_seed": [round(v, 4) for v in p2_after],
            "seconds": round(time.time() - t0, 1)}
        print(f"[wk {w:>2}] flag-everyone sel_seed={args.sel_seed} present={served} "
              f"uniform={n_uni} spill={n_spill} cum={cumulative} | "
              f"globalF1 {pf:.4f} -> {pa:.4f} (Δ{pa - pf:+.4f})", flush=True)

        Path(out).parent.mkdir(parents=True, exist_ok=True)
        wk = sorted(per_week)
        fq = [k for k in wk if int(k) >= 41]
        json.dump({
            "experiment": "FLAG-EVERYONE class-uniform (~5/present class) purchases (900/week) + "
                          "MEDIC detv5 bank-refit machinery (multinomial LR head, paid bank, "
                          "head_cap 150, --fast, holdout, global replace)",
            "parents": ["scripts/baselines/flat_bankrefit_ctrl.py (machinery + spill)"],
            "coverage_rule": f"K=floor(900/n_present) shots per present class (>= {PRESENT_MIN} "
                             "flows), then flat spill to 900",
            "sel_seed": args.sel_seed, "head_seeds": HEAD_SEEDS,
            "source_week": REF_WEEK, "budget_per_week": BUDGET,
            "labels_total": cumulative, "labels_uniform": cum_uni, "labels_spill": cum_spill,
            "p2_whole": float(np.mean([per_week[k]["p2_after"] for k in wk])),
            "p2_final_quarter": float(np.mean([per_week[k]["p2_after"] for k in fq])) if fq else None,
            "p2_frozen_whole": float(np.mean([per_week[k]["p2_frozen"] for k in wk])),
            "weeks": per_week}, open(out, "w"), indent=2)

    print(f"done; labels total={cumulative} uniform={cum_uni} spill={cum_spill} -> {out}")


if __name__ == "__main__":
    main()
