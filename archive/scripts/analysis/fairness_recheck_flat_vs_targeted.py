#!/usr/bin/env python
"""FAIRNESS RE-CHECK: is FLAT's win over CE(BBSE)-targeted repair an artifact of
(a) a tiny budget surplus, or (b) a lucky flat draw?

The canonical decouple/ksweep result (results/critics/decouple_arcface_detector_k5.json):
  K=5  flat FQ=0.6953 (T=16308)  vs  ce_targeted_ce FQ=0.6723 (T=16263)  -> flat +0.023.
Flat's total (16308) exceeds the CE-targeted total (16263) by 45 labels because flat's
per-week buy b was pegged to the ARCFACE arm's total (round(16293/36)=453), not the
CE-targeted arm's. This script settles two fairness questions at matched budget:

  1. EXACT-BUDGET flat: set the flat per-week buy so flat's TOTAL == the CE-targeted
     TOTAL as closely as integer-per-week allows (b = round(T_ce/36)), removing the
     +45-label surplus. Does flat still beat ce_targeted?
  2. MULTI-SEED flat: run flat at several selection seeds (not just 42). Is the win
     robust to the random draw, or was seed 42 lucky?

Everything else is IDENTICAL to ksweep_ours_vs_flat.py (imported verbatim): the same
warm-start multinomial LR head, source cap 150/class, uncapped paid bank, head seeds
[1,2], all-180 P2 absent->0 macro-F1, buyer purchases excluded from eval, FQ=weeks
41-52. Only the flat per-week budget and selection seed vary. So any delta is purely
allocation, not machinery.

CPU-only; run via slurm_files/run_fairness_recheck.slurm.
"""
import argparse, json, os, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
import joint_repair_allflagged as jr
import ksweep_ours_vs_flat as KS   # reuse buy_targeted / buy_flat / run_config machinery

WEEKS = KS.WEEKS
FQW = KS.FQW
FLAG_BY_WEEK = KS.FLAG_BY_WEEK


def run_one(cfg):
    """cfg = ('ours', k, None, None) targeted, or ('flat', k, b, sel_seed).
    Mirrors KS.run_config exactly but threads a selection seed for flat."""
    mode, k, b, sel_seed = cfg
    from sklearn.linear_model import LogisticRegression
    head = {"m": None}

    def fit(Xb, yb):
        if head["m"] is None:
            head["m"] = LogisticRegression(max_iter=200, C=KS.C_REG, class_weight='balanced',
                                           solver='lbfgs', n_jobs=1, warm_start=True)
        try:
            head["m"].fit(Xb, yb)
        except Exception:
            head["m"] = LogisticRegression(max_iter=200, C=KS.C_REG, class_weight='balanced',
                                           solver='lbfgs', n_jobs=1, warm_start=True)
            head["m"].fit(Xb, yb)
        head["m"].max_iter = 30
        return head["m"]

    src_emb, src_lab = jr.load_week(KS.REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}
    all_classes = np.arange(180)
    paid_X, paid_y = [], []
    per_week = {}
    cumulative = 0
    for w in WEEKS:
        emb_e, lab_e = jr.load_week(w)
        if mode == "ours":
            buy = KS.buy_targeted(w, lab_e, k)
        else:
            buy = KS.buy_flat(w, len(emb_e), b, sel_seed=sel_seed)
        held = np.zeros(len(emb_e), bool); held[buy] = True
        Xcur, ycur = emb_e[buy].astype(np.float32), lab_e[buy].astype(np.int64)
        cumulative += len(buy); em = ~held
        p2a = []
        for seed in KS.HEAD_SEEDS:
            head["m"] = None
            rng = np.random.default_rng(seed)
            Xb, yb = [], []
            for cc, ii in src_by_class.items():
                jj = ii[rng.choice(len(ii), min(KS.HEAD_CAP, len(ii)), replace=False)]
                Xb.append(src_X[jj]); yb.append(np.full(len(jj), cc))
            if paid_X:
                Xb.extend(paid_X); yb.extend(paid_y)
            if len(buy):
                Xb.append(Xcur); yb.append(ycur)
            clf = fit(np.vstack(Xb), np.concatenate(yb))
            pred = clf.predict(emb_e)
            p2a.append(jr.macro_f1_all(lab_e[em], pred[em], all_classes))
        if len(buy):
            paid_X.append(Xcur); paid_y.append(ycur)
        per_week[w] = float(np.mean(p2a))
    fq = float(np.mean([per_week[w] for w in FQW]))
    whole = float(np.mean([per_week[w] for w in WEEKS]))
    return dict(mode=mode, k=k, b=b, sel_seed=sel_seed, fq=fq, whole=whole, cumulative=cumulative)


def targeted_total(k):
    counts = {}
    for w in WEEKS:
        _, lab = jr.load_week(w)
        counts[w] = np.bincount(lab, minlength=180)
    return sum(int(min(k, counts[w][c])) for w in WEEKS for c in np.where(FLAG_BY_WEEK[w])[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--flat_seeds", type=int, nargs="+", default=[42, 1, 2, 7, 123])
    ap.add_argument("--out", default=os.path.join(ROOT, "results/critics/fairness_recheck_flat_vs_targeted.json"))
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    k = args.k
    T_ce = targeted_total(k)                 # exact CE-targeted total labels
    b_exact = int(round(T_ce / len(WEEKS)))  # exact-budget flat per-week buy
    print(f"k={k}: CE-targeted total labels T_ce={T_ce}; exact-budget flat b={b_exact} "
          f"(T_flat_exact={b_exact*len(WEEKS)}, surplus vs T_ce={b_exact*len(WEEKS)-T_ce:+d})",
          flush=True)

    # targeted arm (CE/BBSE detector = flags_v5_week16) once; flat at exact budget x each seed
    configs = [("ours", k, None, None)]
    configs += [("flat", k, b_exact, s) for s in args.flat_seeds]

    by = {}
    with Pool(min(len(configs), 8)) as p:
        for r in p.imap_unordered(run_one, configs):
            key = ("ours",) if r["mode"] == "ours" else ("flat", r["sel_seed"])
            by[key] = r
            tag = "ce_targeted" if r["mode"] == "ours" else f"flat(seed={r['sel_seed']})"
            print(f"[done] {tag:>18} FQ={r['fq']:.4f} whole={r['whole']:.4f} T={r['cumulative']} "
                  f"({round(time.time()-t0)}s)", flush=True)

    ours = by[("ours",)]
    flat_rows = [by[("flat", s)] for s in args.flat_seeds]
    flat_fqs = np.array([f["fq"] for f in flat_rows])
    result = dict(
        experiment="fairness_recheck_flat_vs_targeted",
        protocol=("all-180 P2 macro-F1, FQ=wk41-52, buyer purchases excluded; ksweep "
                  "machinery (source cap150, paid uncapped, warm-start LR head seeds[1,2]); "
                  "flat at EXACT CE-targeted budget, swept over selection seeds"),
        detector="results/detection_round2/flags_v5_week16.npz (CE/BBSE R_corr)",
        k=k,
        ce_targeted_total_labels=int(T_ce),
        flat_exact_per_week=b_exact,
        flat_exact_total_labels=int(b_exact * len(WEEKS)),
        budget_surplus_flat_minus_targeted=int(b_exact * len(WEEKS) - T_ce),
        ce_targeted=dict(fq=round(ours["fq"], 4), whole=round(ours["whole"], 4),
                         total_labels=ours["cumulative"]),
        flat_per_seed={str(f["sel_seed"]): dict(fq=round(f["fq"], 4), whole=round(f["whole"], 4),
                                                total_labels=f["cumulative"]) for f in flat_rows},
        flat_fq_mean=round(float(flat_fqs.mean()), 4),
        flat_fq_std=round(float(flat_fqs.std()), 4),
        flat_fq_min=round(float(flat_fqs.min()), 4),
        flat_fq_max=round(float(flat_fqs.max()), 4),
        delta_flatmean_minus_targeted=round(float(flat_fqs.mean() - ours["fq"]), 4),
        delta_flatworst_minus_targeted=round(float(flat_fqs.min() - ours["fq"]), 4),
        flat_wins_every_seed=bool(np.all(flat_fqs > ours["fq"])),
        seconds=round(time.time() - t0, 1),
    )
    verdict = ("flat wins at EXACT budget across ALL flat seeds"
               if result["flat_wins_every_seed"] else
               "flat's win is seed-sensitive at exact budget")
    result["verdict"] = verdict
    json.dump(result, open(args.out, "w"), indent=2)

    print("\n" + "=" * 70)
    print(f"ce_targeted(BBSE) FQ = {ours['fq']:.4f} (T={ours['cumulative']})")
    print(f"flat exact-budget (b={b_exact}, T={b_exact*len(WEEKS)}) FQ per seed: "
          + ", ".join(f"{f['sel_seed']}:{f['fq']:.4f}" for f in flat_rows))
    print(f"flat FQ mean={flat_fqs.mean():.4f} std={flat_fqs.std():.4f} "
          f"min={flat_fqs.min():.4f} max={flat_fqs.max():.4f}")
    print(f"delta (flat_mean - ce_targeted) = {flat_fqs.mean()-ours['fq']:+.4f}")
    print(f"delta (flat_WORST - ce_targeted) = {flat_fqs.min()-ours['fq']:+.4f}")
    print(f"VERDICT: {verdict}")
    print(f"wrote {args.out}  ({result['seconds']}s)")


if __name__ == "__main__":
    main()
