#!/usr/bin/env python
"""
HYBRID "flags-first, spill flat" + BANK-REFIT machinery, PARAMETRIZED flag-K.

Verbatim copy of scripts/baselines/hybrid_flags_spill_ctrl.py (the K=10 hybrid,
already known FQ 0.704), with ONE addition: --K exposes the per-flag shot count
that the parent hardcoded at KSHOT=10.  This sweeps the hybrid's flag-K in
{3, 5, 15} to check whether spending FEWER (more spill -> closer to flat) or MORE
(less spill -> closer to targeted) per flagged application moves the hybrid off
0.704.  K=10 is left to the original script so nothing is re-run.

The adaptive shot rule (parent line 294) becomes
    kc = min(K, max(min(5, K), n_c - 10))
so the floor never exceeds K (for K<5 the floor collapses to K, i.e. exactly K
shots per flagged class up to availability).  Everything else -- cap-at-900
uniform-downsample, flat spill, and the entire cell-D bank-refit machinery
(paid bank, source cap 150, warm-start multinomial LR, 2 head seeds, holdout,
global replace, P2 macro_f1_all over all 180 classes on the
week_16_vanilla_bs64 subsample) -- is byte-identical to the parent.

Output: results/inference/baseline_hybrid_spill_K<K>_w16_sel<SEL>/WEEK-2022-XX.npz
        + results/repair/hybrid_spill_K<K>_week16_sel<SEL>_v01/metrics.json
Official number = in-script head-seed-mean p2_after; "globalF1 X -> Y" printed.

Run:  python scripts/baselines/hybrid_flags_spill_K_ctrl.py --K 5 --sel_seed 42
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

_HEAD = None


def fit_head(Xb, yb):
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


def buy_hybrid(lab, flagged, sel_rng, kshot):
    flag_idx = []
    served = 0
    floor = min(5, kshot)
    for c in sorted(flagged):
        ci = np.where(lab == c)[0]
        n_c = len(ci)
        if n_c < 15:
            continue
        kc = min(kshot, max(floor, n_c - 10))
        flag_idx.append(sel_rng.choice(ci, kc, replace=False))
        served += 1
    flag_buy = np.concatenate(flag_idx) if flag_idx else np.zeros(0, dtype=np.int64)
    if len(flag_buy) > BUDGET:
        flag_buy = sel_rng.choice(flag_buy, BUDGET, replace=False)
        served = len(np.unique(lab[flag_buy]))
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
    ap.add_argument("--K", type=int, required=True, help="per-flag shot count")
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    ap.add_argument("--sel_seed", type=int, default=42)
    ap.add_argument("--flags", default=FLAGS_NPZ)
    args = ap.parse_args()
    npz_dir = os.path.join(ROOT, f"results/inference/baseline_hybrid_spill_K{args.K}_w16_sel{args.sel_seed}")
    os.makedirs(npz_dir, exist_ok=True)
    out = os.path.join(ROOT, f"results/repair/hybrid_spill_K{args.K}_week16_sel{args.sel_seed}_v01/metrics.json")

    _f = np.load(args.flags)
    FV = {int(w): _f["flags"][i].astype(bool) for i, w in enumerate(_f["weeks"])}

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

        sel_rng = np.random.default_rng(args.sel_seed * 100000 + w)
        buy, n_flag, served = buy_hybrid(lab_e, flagged, sel_rng, args.K)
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
            "K": args.K, "n_flagged": int(len(flagged)), "flags_served": int(served),
            "flag_labels": int(n_flag), "spill_labels": int(n_spill),
            "capped": bool(n_spill == 0 and n_flag == BUDGET),
            "labels_spent": BUDGET, "cumulative_labels": cumulative,
            "cumulative_flag": cum_flag, "cumulative_spill": cum_spill,
            "bank_rows": int(sum(len(x) for x in paid_X)),
            "p2_after": round(pa, 4), "p2_frozen": round(pf, 4),
            "p2_per_seed": [round(v, 4) for v in p2_after],
            "seconds": round(time.time() - t0, 1)}
        print(f"[wk {w:>2}] hybrid K={args.K} sel_seed={args.sel_seed} flagged={len(flagged)} "
              f"served={served} flag={n_flag} spill={n_spill} cum={cumulative} | "
              f"globalF1 {pf:.4f} -> {pa:.4f} (Δ{pa - pf:+.4f})", flush=True)

        Path(out).parent.mkdir(parents=True, exist_ok=True)
        wk = sorted(per_week)
        fq = [k for k in wk if int(k) >= 41]
        json.dump({
            "experiment": f"HYBRID flags-first/spill-flat K={args.K} purchases (900/week) + "
                          "MEDIC detv5 bank-refit machinery",
            "parents": ["scripts/baselines/hybrid_flags_spill_ctrl.py (K=10 parent)"],
            "K": args.K, "flags": args.flags, "sel_seed": args.sel_seed,
            "head_seeds": HEAD_SEEDS, "source_week": REF_WEEK, "budget_per_week": BUDGET,
            "labels_total": cumulative, "labels_flag": cum_flag, "labels_spill": cum_spill,
            "p2_whole": float(np.mean([per_week[k]["p2_after"] for k in wk])),
            "p2_final_quarter": float(np.mean([per_week[k]["p2_after"] for k in fq])) if fq else None,
            "p2_frozen_whole": float(np.mean([per_week[k]["p2_frozen"] for k in wk])),
            "weeks": per_week}, open(out, "w"), indent=2)

    print(f"done; labels total={cumulative} flag={cum_flag} spill={cum_spill} -> {out}")


if __name__ == "__main__":
    main()
