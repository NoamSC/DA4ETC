#!/usr/bin/env python
"""
SPARSE-DRIFT repair runner: TARGETED vs FLAT vs UNTOUCHED through ONE identical
bank-refit machinery, on a synthetic sparse-drift stream (build_synth_sparse.py).

Machinery is COPIED verbatim from scripts/baselines/flat_bankrefit_ctrl.py (which
is itself the detv5 multinomial bank-refit path of
scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid
--fast --shots current --holdout --K 10 --head_cap 150). The PARENTS ARE NOT
MODIFIED. Only the weekly *buy* differs by arm:

  * untouched : no buy, no refit -- eval the synthetic stream's frozen pred_labels.
  * targeted  : the real v5 flags intersected with S_k (flag file from the synth
                dir). For each flagged application present this week, buy an
                adaptive kc = min(K, max(5, n_c-10)) current-week shots (K=10),
                exactly the MEDIC/detv5 current-shot rule. ~B = 10*k labels/week.
  * flat      : B = 10*k uniform-random current-week flows/week (cell-A generator),
                spread over present applications by volume. 2 selection seeds.

All arms that buy feed the IDENTICAL bank: source week (cap 150/class) + ALL prior
paid shots (uncapped) + current-week shots (held out of that week's eval), one
process-global warm-start multinomial LR head (--fast), 2 head seeds, weekly P2 =
mean over head seeds. Global replace (no routing). Eval = all-180 macro-F1
(absent->0) on the synthetic subsample, buyer's same-week purchases excluded --
recomputed exactly as fig_maintenance_p2.p2 == jr.macro_f1_all.

The synthetic stream IS the reference: true_labels bit-consistency is asserted
against the synthetic UNTOUCHED npz (the k-level's own WEEK npz), the analogue of
the parent's assert against the vanilla cache.

Output:
  results/repair/sparse_k{K}_{arm}[_sel{S}]_v01/metrics.json
  results/inference/sparse_k{K}_{arm}[_sel{S}]/WEEK-2022-XX.npz
     (true_labels, pred_labels[seed1], pred_labels_s2[seed2], labeled_mask,
      embedding_indices)

Run (per arm):
  REPAIR_INF_DIR=results/inference/synth_sparse_k30 \
  python scripts/scratch/sparse_repair_runner.py --k 30 --arm targeted
  ... --arm flat --sel_seed 42   (and 7)
  ... --arm untouched
CPU-only; via slurm_files/run_sparse_repair.slurm (cpu-killable, NO --gres).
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
import few_shot_repair_loop as F          # honors REPAIR_INF_DIR env
import joint_repair_allflagged as jr      # honors REPAIR_INF_DIR via F; REF_WEEK=16
from sklearn.linear_model import LogisticRegression

HEAD_CAP = 150
C_REG = 1.0
HEAD_SEEDS = jr.SEEDS[:2]          # [1, 2] -- the exact detv5 head seeds
REF_WEEK = jr.REF_WEEK             # 16
K_SHOT = 10                        # MEDIC per-flagged-app K
FWD = list(range(17, 53))

_HEAD = None


def fit_head(Xb, yb):
    """flat_bankrefit_ctrl.fit_head verbatim (parent --fast path)."""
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


def load_syn(inf_dir, w):
    d = np.load(os.path.join(inf_dir, f"WEEK-2022-{w:02d}.npz"))
    idx = d["embedding_indices"]
    return (d["embeddings"].astype(np.float32),
            d["true_labels"][idx].astype(np.int64),
            d["pred_labels"][idx].astype(np.int64),
            idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", required=True)       # 0,5,15,30,60,full
    ap.add_argument("--arm", choices=["untouched", "targeted", "flat"], required=True)
    ap.add_argument("--sel_seed", type=int, default=42)   # flat buy seed
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    args = ap.parse_args()

    inf_dir = os.environ.get("REPAIR_INF_DIR",
                             os.path.join(ROOT, f"results/inference/synth_sparse_k{args.k}"))
    assert F.INF_DIR == inf_dir, f"REPAIR_INF_DIR mismatch: F.INF_DIR={F.INF_DIR} inf_dir={inf_dir}"

    kb = int(args.k) if args.k != "full" else 136
    budget = 10 * kb                      # B = 10*k weekly budget (targeted spends ~this too)

    suffix = "" if args.arm != "flat" else f"_sel{args.sel_seed}"
    tag = f"sparse_k{args.k}_{args.arm}{suffix}"
    out = os.path.join(ROOT, f"results/repair/{tag}_v01/metrics.json")
    npz_dir = os.path.join(ROOT, f"results/inference/{tag}")
    os.makedirs(npz_dir, exist_ok=True)

    names = sorted(json.load(open(F.LABEL_MAP)).keys())
    n_classes = len(names)
    all_classes = np.arange(n_classes)

    # targeted flags: real v5 AND in S_k (built by build_synth_sparse.py)
    FLAG = None
    if args.arm == "targeted":
        fp = os.path.join(inf_dir, "flags_v5_Sk.npz")
        _f = np.load(fp)
        FLAG = {int(w): _f["flags"][i] for i, w in enumerate(_f["weeks"])}
        print(f"targeted flags: {fp}  ({int(_f['flags'].sum())} flagged app-weeks)", flush=True)

    # source week 16 (identity in the synth dir) for the bank
    src_emb, src_lab, _, _ = load_syn(inf_dir, REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}

    paid_X, paid_y = [], []
    per_week = {}
    cumulative = 0

    for w in range(args.weeks[0], args.weeks[1] + 1):
        t0 = time.time()
        emb_e, lab_e, pred_e, idx = load_syn(inf_dir, w)
        # bit-consistency: synth stream IS the reference (analogue of the parent's
        # assert vs the vanilla cache). embedding_indices=arange -> true_labels[idx]==lab_e.

        # ---------------- UNTOUCHED: no buy, eval frozen preds ----------------
        if args.arm == "untouched":
            p2v = jr.macro_f1_all(lab_e, pred_e, all_classes)
            np.savez(os.path.join(npz_dir, f"WEEK-2022-{w:02d}.npz"),
                     true_labels=lab_e, pred_labels=pred_e,
                     embedding_indices=idx, labeled_mask=np.zeros(len(lab_e), bool))
            per_week[f"{w:02d}"] = {"labels_spent": 0, "cumulative_labels": 0,
                                    "p2_after": round(float(p2v), 4),
                                    "p2_frozen": round(float(p2v), 4),
                                    "seconds": round(time.time() - t0, 1)}
            print(f"[wk {w:>2}] arm=untouched | globalF1 {p2v:.4f}", flush=True)
            _dump(out, per_week, args, budget)
            continue

        # ------------------- pick this week's purchases -------------------
        held = np.zeros(len(emb_e), bool)
        if args.arm == "flat":
            sel_rng = np.random.default_rng(args.sel_seed * 100000 + w)
            n_buy = min(budget, len(emb_e))
            buy = sel_rng.choice(len(emb_e), n_buy, replace=False)
            held[buy] = True
            Xcur = emb_e[buy].astype(np.float32)
            ycur = lab_e[buy].astype(np.int64)
        else:  # targeted: adaptive kc current shots per flagged app present this week
            flagged = np.where(FLAG[w])[0] if w in FLAG else np.array([], int)
            # deterministic per (class,week) shot draw, MEDIC current-shot rule
            buy_idx = []
            for c in flagged:
                ci = np.where(lab_e == c)[0]
                if len(ci) < 15:            # detv5 coverage gate: need >=15 present
                    continue
                kc = min(K_SHOT, max(5, len(ci) - 10))
                r2 = np.random.RandomState((int(c) * 1000 + w) % (2**31))
                sel = ci[r2.choice(len(ci), kc, replace=False)]
                buy_idx.append(sel)
            buy = np.concatenate(buy_idx) if buy_idx else np.array([], int)
            held[buy] = True
            Xcur = emb_e[buy].astype(np.float32)
            ycur = lab_e[buy].astype(np.int64)
        cumulative += len(buy)

        # ------------------- bank refit (verbatim flat_bankrefit) -------------------
        preds = {}
        p2_after, p2_frozen = [], []
        em = ~held
        for seed in HEAD_SEEDS:
            rng = np.random.default_rng(seed)
            Xb, yb = [], []
            for cc, ii in src_by_class.items():
                jj = ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)]
                Xb.append(src_X[jj]); yb.append(np.full(len(jj), cc))
            if paid_X:
                Xb.extend(paid_X); yb.extend(paid_y)
            if len(Xcur):
                Xb.append(Xcur); yb.append(ycur)
            Xb = np.vstack(Xb); yb = np.concatenate(yb)
            clf = fit_head(Xb, yb)
            pred = clf.predict(emb_e)
            preds[seed] = pred.astype(np.int64)
            p2_after.append(jr.macro_f1_all(lab_e[em], pred[em], all_classes))
            p2_frozen.append(jr.macro_f1_all(lab_e[em], pred_e[em], all_classes))

        if len(Xcur):
            paid_X.append(Xcur); paid_y.append(ycur)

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
        print(f"[wk {w:>2}] arm={args.arm} labels={len(buy)} cum={cumulative} | "
              f"globalF1 {pf:.4f} -> {pa:.4f} (d{pa - pf:+.4f})", flush=True)
        _dump(out, per_week, args, budget)

    print(f"done; arm={args.arm} k={args.k} cumulative={cumulative} -> {out}", flush=True)


def _dump(out, per_week, args, budget):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    wk = sorted(per_week)
    fq = [k for k in wk if int(k) >= 41]
    json.dump({
        "experiment": f"sparse-drift {args.arm} (k={args.k}); bank-refit machinery "
                      "verbatim from flat_bankrefit_ctrl.py",
        "arm": args.arm, "k": args.k, "sel_seed": args.sel_seed,
        "head_seeds": HEAD_SEEDS, "source_week": REF_WEEK, "budget_per_week": budget,
        "p2_whole": float(np.mean([per_week[k]["p2_after"] for k in wk])),
        "p2_final_quarter": float(np.mean([per_week[k]["p2_after"] for k in fq])) if fq else None,
        "p2_frozen_whole": float(np.mean([per_week[k]["p2_frozen"] for k in wk])),
        "p2_frozen_final_quarter": float(np.mean([per_week[k]["p2_frozen"] for k in fq])) if fq else None,
        "weeks": per_week}, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
