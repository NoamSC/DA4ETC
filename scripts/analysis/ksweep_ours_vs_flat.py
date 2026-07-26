#!/usr/bin/env python
""" k-sweep: targeted repair ("ours", k labels per detector hit) vs FLAT labeling
at the SAME TOTAL label budget each k implies.

For each k:
  1. OURS: the detector (flags_v5_week16) flags applications each week; buy k labeled
     flows per flagged application-week, accumulate into the paid bank, refit the head,
     evaluate all-180 macro-F1. Total labels T(k) = sum of purchases (precomputed
     deterministically from the flag schedule x per-week class counts).
  2. FLAT at T(k): spend the same T(k) labels as round(T(k)/36) uniform-random flows
     per week, through the IDENTICAL bank-refit + eval. Only the purchase schedule
     differs, so this isolates allocation.

Machinery verbatim from scripts/baselines/flat_bankrefit_ctrl.py (source rows capped
150/class, paid bank uncapped, current purchases held out of eval, --fast warm-start
multinomial LR head per seed, head seeds [1,2], canonical p2 all-180 absent->0 macro-F1).
FQ = weeks 41-52.

The 8 arms (4 k-values x {ours, flat}) are independent, so they run as a
multiprocessing pool (one core each; multinomial lbfgs is serial so n_jobs=1 costs
nothing) -- ~8x faster than the serial warm-chain. Frozen (untouched) FQ for reference.

CPU only; run via slurm_files/run_ksweep_ours_vs_flat.slurm (cpu-killable, 8 cpus).
"""
import argparse, json, os, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = "/home/anatbr/students/noamshakedc/da4etc"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts/analysis"))
import few_shot_repair_loop as F
import joint_repair_allflagged as jr
from sklearn.linear_model import LogisticRegression

HEAD_CAP = 150
C_REG = 1.0
HEAD_SEEDS = jr.SEEDS[:2]            # [1, 2]
REF_WEEK = jr.REF_WEEK              # 16
WEEKS = list(range(17, 53))
FQW = [w for w in WEEKS if w >= 41]
_F = np.load(os.path.join(ROOT, "results/detection_round2/flags_v5_week16.npz"))
FLAG_BY_WEEK = {int(w): _F["flags"][i] for i, w in enumerate(_F["weeks"])}


def buy_targeted(w, lab_e, k):
    """k flows per flagged application-week, deterministic per (w, class)."""
    idx = []
    for c in np.where(FLAG_BY_WEEK[w])[0]:
        ci = np.where(lab_e == c)[0]
        if len(ci) == 0:
            continue
        r = np.random.default_rng(1234567 * w + int(c))
        idx.append(ci[r.choice(len(ci), min(k, len(ci)), replace=False)])
    return np.concatenate(idx) if idx else np.array([], int)


def buy_flat(w, n_e, b, sel_seed=42):
    r = np.random.default_rng(sel_seed * 100000 + w)
    return r.choice(n_e, min(b, n_e), replace=False)


def run_config(cfg):
    """cfg = ('ours', k, None) or ('flat', k, b). Fresh local warm-start head."""
    mode, k, b = cfg
    head = {"m": None}

    def fit(Xb, yb):
        if head["m"] is None:
            head["m"] = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                           solver='lbfgs', n_jobs=1, warm_start=True)
        try:
            head["m"].fit(Xb, yb)
        except Exception:
            head["m"] = LogisticRegression(max_iter=200, C=C_REG, class_weight='balanced',
                                           solver='lbfgs', n_jobs=1, warm_start=True)
            head["m"].fit(Xb, yb)
        head["m"].max_iter = 30
        return head["m"]

    src_emb, src_lab = jr.load_week(REF_WEEK)
    src_X = src_emb.astype(np.float32)
    src_by_class = {int(cc): np.where(src_lab == cc)[0] for cc in np.unique(src_lab)}
    all_classes = np.arange(180)
    paid_X, paid_y = [], []; per_week = {}; cumulative = 0
    for w in WEEKS:
        emb_e, lab_e = jr.load_week(w)
        buy = buy_targeted(w, lab_e, k) if mode == "ours" else buy_flat(w, len(emb_e), b)
        held = np.zeros(len(emb_e), bool); held[buy] = True
        Xcur, ycur = emb_e[buy].astype(np.float32), lab_e[buy].astype(np.int64)
        cumulative += len(buy); em = ~held
        p2a = []
        for seed in HEAD_SEEDS:
            head["m"] = None  # independent warm-chain per seed
            rng = np.random.default_rng(seed)
            Xb, yb = [], []
            for cc, ii in src_by_class.items():
                jj = ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)]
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
    return dict(mode=mode, k=k, b=b, fq=fq, whole=whole, cumulative=cumulative)


def wk_class_counts():
    c = {}
    for w in WEEKS:
        _, lab = jr.load_week(w); c[w] = np.bincount(lab, minlength=180)
    return c


def frozen_fq():
    all_classes = np.arange(180); pw = {}
    for w in WEEKS:
        _, lab_e = jr.load_week(w)
        d = np.load(os.path.join(F.INF_DIR, f"WEEK-2022-{w:02d}.npz"))
        pred_e = d["pred_labels"][d["embedding_indices"]].astype(int)
        pw[w] = jr.macro_f1_all(lab_e, pred_e, all_classes)
    return float(np.mean([pw[w] for w in FQW]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 5, 10, 20])
    ap.add_argument("--out", default=os.path.join(ROOT, "results/critics/ksweep_ours_vs_flat.json"))
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    froz = frozen_fq()
    counts = wk_class_counts()
    T = {k: sum(int(min(k, counts[w][c])) for w in WEEKS for c in np.where(FLAG_BY_WEEK[w])[0])
         for k in args.ks}
    B = {k: int(round(T[k] / len(WEEKS))) for k in args.ks}
    print(f"frozen FQ={froz:.4f}; budgets T={T}; flat b/wk={B}", flush=True)

    configs = [("ours", k, None) for k in args.ks] + [("flat", k, B[k]) for k in args.ks]

    def dump(by):
        rows = []
        for k in args.ks:
            o, f = by.get(("ours", k)), by.get(("flat", k))
            if o is None or f is None:
                continue
            rows.append(dict(k=k, ours_total_labels=o["cumulative"], ours_fq=round(o["fq"], 4),
                             ours_whole=round(o["whole"], 4), flat_per_week=B[k],
                             flat_total_labels=f["cumulative"], flat_fq=round(f["fq"], 4),
                             flat_whole=round(f["whole"], 4),
                             delta_ours_minus_flat=round(o["fq"] - f["fq"], 4),
                             winner=("ours" if o["fq"] > f["fq"] else "flat" if f["fq"] > o["fq"] else "tie")))
        json.dump({"frozen_fq": round(froz, 4),
                   "protocol": "all-180 p2 macro-F1, FQ=wk41-52, buyer purchases excluded; "
                               "flat_bankrefit machinery (source cap150, paid uncapped, head seeds [1,2])",
                   "flags": "results/detection_round2/flags_v5_week16.npz",
                   "seconds": round(time.time() - t0, 1), "rows": rows}, open(args.out, "w"), indent=2)
        return rows

    by = {}
    with Pool(min(len(configs), 8)) as p:
        for r in p.imap_unordered(run_config, configs):
            by[(r["mode"], r["k"])] = r
            print(f"[done] {r['mode']} k={r['k']} FQ={r['fq']:.4f} T={r['cumulative']} "
                  f"({round(time.time()-t0)}s elapsed)", flush=True)
            dump(by)  # incremental save: complete (ours,flat) pairs persisted as they land
    for row in dump(by):
        print(f"k={row['k']:>2} | T={row['ours_total_labels']:>6} ours_FQ={row['ours_fq']:.4f} | "
              f"flat(b={row['flat_per_week']},T={row['flat_total_labels']}) FQ={row['flat_fq']:.4f} | "
              f"delta={row['delta_ours_minus_flat']:+.4f} -> {row['winner']}", flush=True)
    print(f"done in {round(time.time()-t0)}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
