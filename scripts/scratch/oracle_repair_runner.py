#!/usr/bin/env python
"""
ORACLE-CEILING repair runner: measure the CEILING of targeted repair under
PERFECT (oracle) detection on the REAL full-year CESNET-TLS W16 stream, through
the IDENTICAL bank-refit machinery used everywhere else.

Copied verbatim from scripts/scratch/sparse_repair_runner.py (itself a copy of
scripts/baselines/flat_bankrefit_ctrl.py == the detv5 multinomial paid-bank head:
scripts/analysis/joint_repair_discriminative.py --decision multinomial --bank paid
--fast --shots current --holdout --K 10 --head_cap 150). PARENTS ARE NOT MODIFIED.
Only the weekly *buy* differs by arm. Eval = all-180 macro-F1 (absent->0) on the
shared 10% embedding subsample of results/inference_auditfix/week_16_vanilla_bs64,
buyer's same-week purchases held out of that week's eval, recomputed exactly as
fig_maintenance_p2.p2 == jr.macro_f1_all. true_labels bit-identity asserted against
the vanilla cache subsample on every evaluated week.

Arms (all feed the identical bank: source week cap 150/class + ALL prior paid
shots + current-week shots held out of eval; one warm-start multinomial LR head,
2 head seeds, global replace):

  oracle_drift        ARM 1. flags = exactly the drifted app-weeks (perfect
                      which-app detection). Fixed MEDIC adaptive-K rule
                      kc = min(10, max(5, n_c-10)) per flagged app present.
                      Budget floats (~400/wk avg, ~590/wk FQ).

  oracle_budgetmatched ARM 2. same oracle-drift flags, but the ~900 flat budget
                      (--budget) is spread over ONLY the drifted apps this week:
                      adaptive Kc = clip(budget / n_drifted_present, 5, cap) shots
                      per drifted app. Tests whether concentrating flat's exact
                      budget on the truly-drifted apps beats spreading it flat.

  oracle_confusers    ARM 3. flags = drifted apps UNION their top confusers
                      (oracle_drift_confusers_week16.npz). Same budget-matched
                      allocation (~900/wk) split over drifted+confuser apps, so
                      both sides of every contested boundary get labeled.

  oracle_errors       ARM 4 (flow-level upper bound). label exactly the
                      MISCLASSIFIED frozen flows (true != pred) each week, up to
                      --budget, sampled uniformly; perfect flow-level targeting.

  flat                reference (matched budget, uniform random) -- for a same-run
                      re-anchor of the 0.728 flat number on this exact machinery.

Run (per arm), REAL full-year dir:
  REPAIR_INF_DIR=results/inference_auditfix/week_16_vanilla_bs64 \
  python scripts/scratch/oracle_repair_runner.py --arm oracle_drift \
      --flags results/detection_round2/oracle_drift_week16.npz
CPU-only; via slurm_files/run_oracle_ceiling.slurm (cpu-killable, NO --gres).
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
import joint_repair_allflagged as jr      # REF_WEEK=16, honors REPAIR_INF_DIR via F
from sklearn.linear_model import LogisticRegression

HEAD_CAP = 150
C_REG = 1.0
HEAD_SEEDS = jr.SEEDS[:2]          # [1, 2] -- the exact detv5 head seeds
REF_WEEK = jr.REF_WEEK             # 16
K_SHOT = 10                        # MEDIC per-flagged-app K (arm 1)
FWD = list(range(17, 53))
VAN = os.path.join(ROOT, "results/inference_auditfix/week_16_vanilla_bs64")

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


def load_real(w):
    """Real dir: embeddings already subsample; labels/preds full -> index by
    embedding_indices (matches jr.load_week / the parent convention)."""
    d = np.load(os.path.join(VAN, f"WEEK-2022-{w:02d}.npz"))
    idx = d["embedding_indices"]
    return (d["embeddings"].astype(np.float32),
            d["true_labels"][idx].astype(np.int64),
            d["pred_labels"][idx].astype(np.int64),
            idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["oracle_drift", "oracle_budgetmatched", "oracle_confusers",
                             "oracle_errors", "flat"])
    ap.add_argument("--flags", default=None, help="oracle flag npz {flags:[T,180],weeks}")
    ap.add_argument("--budget", type=int, default=900, help="matched weekly budget (flat=900)")
    ap.add_argument("--per_app_cap", type=int, default=150,
                    help="max shots per app in budget-matched arms")
    ap.add_argument("--sel_seed", type=int, default=42)   # flat / error buy seed
    ap.add_argument("--weeks", nargs=2, type=int, default=[17, 52])
    args = ap.parse_args()

    inf_dir = os.environ.get("REPAIR_INF_DIR", VAN)
    rp = lambda p: os.path.realpath(p if os.path.isabs(p) else os.path.join(ROOT, p))
    assert rp(F.INF_DIR) == rp(inf_dir) == rp(VAN), \
        f"REPAIR_INF_DIR must be the real vanilla dir: F.INF_DIR={F.INF_DIR} inf_dir={inf_dir}"

    suffix = f"_sel{args.sel_seed}" if args.arm in ("flat", "oracle_errors") else ""
    tag = f"oracle_{args.arm}{suffix}"
    out = os.path.join(ROOT, f"results/repair/{tag}_v01/metrics.json")
    npz_dir = os.path.join(ROOT, f"results/inference/{tag}")
    os.makedirs(npz_dir, exist_ok=True)

    names = sorted(json.load(open(F.LABEL_MAP)).keys())
    n_classes = len(names)
    all_classes = np.arange(n_classes)

    FLAG = None
    if args.flags:
        _f = np.load(args.flags)
        FLAG = {int(w): _f["flags"][i] for i, w in enumerate(_f["weeks"])}
        print(f"oracle flags: {args.flags}  ({int(_f['flags'].sum())} flagged app-weeks)", flush=True)

    # source week 16 for the bank
    src_emb, src_lab, _, _ = load_real(REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}

    paid_X, paid_y = [], []
    per_week = {}
    cumulative = 0

    for w in range(args.weeks[0], args.weeks[1] + 1):
        t0 = time.time()
        emb_e, lab_e, pred_e, idx = load_real(w)
        # bit-identity vs vanilla cache subsample (canonical assert)
        vt = np.load(os.path.join(VAN, f"WEEK-2022-{w:02d}.npz"))["true_labels"][idx]
        assert np.array_equal(lab_e, vt), f"true_labels mismatch wk{w}"

        held = np.zeros(len(emb_e), bool)

        if args.arm == "flat":
            sel_rng = np.random.default_rng(args.sel_seed * 100000 + w)
            n_buy = min(args.budget, len(emb_e))
            buy = sel_rng.choice(len(emb_e), n_buy, replace=False)

        elif args.arm == "oracle_errors":
            # label misclassified frozen flows (true != pred), up to budget, uniform
            err = np.where(lab_e != pred_e)[0]
            sel_rng = np.random.default_rng(args.sel_seed * 100000 + w)
            n_buy = min(args.budget, len(err))
            buy = err[sel_rng.choice(len(err), n_buy, replace=False)] if len(err) else np.array([], int)

        else:  # oracle_drift / oracle_budgetmatched / oracle_confusers (flag-driven)
            flagged = np.where(FLAG[w])[0] if w in FLAG else np.array([], int)
            # present flagged apps with enough current samples (detv5 coverage gate >=15)
            present_flagged = [int(c) for c in flagged if (lab_e == c).sum() >= 15]
            buy_idx = []
            if args.arm == "oracle_drift":
                # fixed MEDIC adaptive-K rule
                for c in present_flagged:
                    ci = np.where(lab_e == c)[0]
                    kc = min(K_SHOT, max(5, len(ci) - 10))
                    r2 = np.random.RandomState((c * 1000 + w) % (2**31))
                    buy_idx.append(ci[r2.choice(len(ci), kc, replace=False)])
            else:  # budget-matched: spread ~budget over the present flagged apps
                n_apps = max(1, len(present_flagged))
                base_k = max(5, args.budget // n_apps)
                for c in present_flagged:
                    ci = np.where(lab_e == c)[0]
                    kc = int(min(base_k, args.per_app_cap, len(ci)))
                    kc = max(kc, min(5, len(ci)))
                    r2 = np.random.RandomState((c * 1000 + w) % (2**31))
                    buy_idx.append(ci[r2.choice(len(ci), kc, replace=False)])
            buy = np.concatenate(buy_idx) if buy_idx else np.array([], int)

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
        _dump(out, per_week, args)

    print(f"done; arm={args.arm} cumulative={cumulative} "
          f"(avg {cumulative/(args.weeks[1]-args.weeks[0]+1):.0f}/wk) -> {out}", flush=True)


def _dump(out, per_week, args):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    wk = sorted(per_week)
    fq = [k for k in wk if int(k) >= 41]
    json.dump({
        "experiment": f"oracle-ceiling {args.arm}; bank-refit machinery verbatim "
                      "from sparse_repair_runner.py / flat_bankrefit_ctrl.py",
        "arm": args.arm, "flags": args.flags, "budget": args.budget,
        "sel_seed": args.sel_seed, "head_seeds": HEAD_SEEDS, "source_week": REF_WEEK,
        "labels_per_week_avg": float(np.mean([per_week[k]["labels_spent"] for k in wk])),
        "labels_per_week_fq_avg": float(np.mean([per_week[k]["labels_spent"] for k in fq])) if fq else None,
        "p2_whole": float(np.mean([per_week[k]["p2_after"] for k in wk])),
        "p2_final_quarter": float(np.mean([per_week[k]["p2_after"] for k in fq])) if fq else None,
        "p2_frozen_whole": float(np.mean([per_week[k]["p2_frozen"] for k in wk])),
        "p2_frozen_final_quarter": float(np.mean([per_week[k]["p2_frozen"] for k in fq])) if fq else None,
        "weeks": per_week}, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
