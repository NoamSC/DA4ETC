#!/usr/bin/env python
"""
wf_prior_sweep (#32) -- WF analog of the CESNET estimator ladder.
================================================================================
On the WF targeted-repair head (BBSE-detect + paid-bank cold LR head, the
wf_ours_repair recipe), compare CURRENT-DAY label-prior estimators used for the
logit adjustment:
    uncorrected / bbse / rlls / oracle(true current-day prior)
holding the detector, paid bank, head, and held-out eval rows FIXED across arms
so the only thing that changes is pi_t.  Report per-day and final present-class
macro-F1, and the % of the oracle gain each estimator recovers -- does RLLS beat
BBSE and recover most of the oracle gain on WF too?

Head = class_weight=None (empirical bank prior pi_s), matching the CESNET ladder
(medic_prior_estimators.py) so the correction basis is unambiguous.
Correction: logit'_c = logit_c + log pi_t(c) - log pi_s(c).
pi_t: oracle = true current-day class freqs (Laplace); bbse/rlls = estimated from
the head's target predictions + a day0/train (labeled) source confusion matrix.

Present-class macro-F1 mask matches wf_ours_repair (>= N_MIN current samples;
buys held out of eval).

OUTPUT: results/critics/wf_prior_sweep.json + .md

RUN (CPU-only, slurm cpu-killable NO gres)
  python scripts/analysis/wf_prior_sweep.py --run wf_day0_vanilla
  python scripts/analysis/wf_prior_sweep.py --run wf_day0_vanilla --smoke
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression

import wf_ours_repair as W                 # noqa: E402
import wf_medic_fullrlls as F              # noqa: E402  (reuse prior estimators)

NUM_CLASSES = W.NUM_CLASSES
N_MIN = W.N_MIN
HEAD_CAP = W.HEAD_CAP
KVAL = W.KVAL
MIN_CURRENT = W.MIN_CURRENT
SEEDS = W.SEEDS
FWD = W.FWD
DAYS = W.DAYS

ARMS = ["uncorrected", "bbse", "rlls", "oracle"]


def run_seed(zc, ref, tau, seed, fwd):
    """One shared BBSE-detect targeted bank; per day, fit the none-head once and
    evaluate all four prior arms on the SAME head + SAME held-out eval rows."""
    C, C_T_pinv, ref_region_H, cell_H = ref
    rng = np.random.default_rng(seed)
    tr_true, _, _, tr_emb = zc["train"]
    bankX, bankY = W.bank_from(tr_true, tr_emb, HEAD_CAP, rng)

    vm = np.zeros(len(tr_true), bool)
    for cc in np.unique(tr_true):
        ii = np.where(tr_true == cc)[0]
        take = ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]
        vm[take] = True
    Xval = tr_emb[vm].astype(np.float32)
    yval = tr_true[vm].astype(np.int64)

    paidX, paidY = [], []
    budget = 0
    out = {}
    for s in fwd:
        true, pred, soft, emb = zc[s]
        r = W.r_corr_scores(pred, soft, C, C_T_pinv, ref_region_H, cell_H)
        flagged = [c for c in range(NUM_CLASSES)
                   if np.isfinite(r[c]) and r[c] > tau]
        held = np.zeros(len(true), bool)
        for c in flagged:
            idx = np.where(true == c)[0]
            if len(idx) >= MIN_CURRENT:
                kc = min(KVAL, max(5, len(idx) - 10))
                shots = rng.choice(idx, kc, replace=False)
                paidX.append(emb[shots]); paidY.append(np.full(kc, c))
                held[shots] = True
                budget += kc
        if paidX:
            X = np.concatenate([bankX] + paidX)
            Y = np.concatenate([bankY] + paidY)
        else:
            X, Y = bankX, bankY
        clf = LogisticRegression(max_iter=200, C=1.0, class_weight=None,
                                 multi_class="multinomial", n_jobs=1).fit(X, Y)
        pi_s = F.prior_from_counts(np.bincount(Y, minlength=NUM_CLASSES), eps=1e-6)

        em = emb[~held]; te = true[~held]
        present = np.array([np.sum(te == c) >= N_MIN for c in range(NUM_CLASSES)])

        pi_oracle = F.prior_from_counts(np.bincount(te, minlength=NUM_CLASSES))
        pi_bbse = F.bbse_prior(clf, Xval, yval, em)
        pi_rlls = F.rlls_prior(clf, Xval, yval, em)
        priors = dict(uncorrected=None, bbse=pi_bbse, rlls=pi_rlls, oracle=pi_oracle)

        rec = {}
        for arm, pit in priors.items():
            pred_arm = F.eval_with_prior(clf, em, pi_t=pit,
                                         pi_s=(None if pit is None else pi_s))
            f1 = W.per_class_f1(te, pred_arm)
            rec[arm] = float(np.nanmean(f1[present]))
        rec["day"] = DAYS[s]
        rec["budget"] = int(budget)
        rec["n_flagged"] = len(flagged)
        out[s] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="wf_day0_vanilla")
    ap.add_argument("--tau_z", type=float, default=2.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--far_days", type=int, default=2,
                    help="# of last days averaged for the 'final' summary")
    ap.add_argument("--out", default="results/critics/wf_prior_sweep.json")
    ap.add_argument("--K", type=int, default=None,
                    help="shots per flagged website (default None keeps W.KVAL=10; "
                         "set 5 to match the paper's CESNET operating point).")
    args = ap.parse_args()

    if args.K is not None:
        global KVAL
        KVAL = args.K
        print(f"[cfg] KVAL overridden to {KVAL}", flush=True)

    fwd = ["day14", "day30"] if args.smoke else FWD
    zc = {s: W.load(args.run, s) for s in ["train", "valid"] + fwd}
    ref = W.build_reference(*zc["train"][:3])
    r_valid = W.r_corr_scores(zc["valid"][1], zc["valid"][2], *ref)
    fin = r_valid[np.isfinite(r_valid)]
    tau = float(fin.mean() + args.tau_z * fin.std())
    print(f"tau={tau:.4f}", flush=True)

    seed_outs = [run_seed(zc, ref, tau, sd, fwd) for sd in SEEDS]
    per_day = {}
    for s in fwd:
        per_day[s] = dict(day=DAYS[s],
                          budget=int(np.mean([o[s]["budget"] for o in seed_outs])),
                          n_flagged=float(np.mean([o[s]["n_flagged"] for o in seed_outs])))
        for a in ARMS:
            per_day[s][a] = float(np.mean([o[s][a] for o in seed_outs]))
        m = per_day[s]
        print(f"{s:7s} day={m['day']:>3} " +
              " ".join(f"{a}={m[a]:.4f}" for a in ARMS), flush=True)

    # final = average over the last `far_days` forward days
    far = fwd[-args.far_days:]
    final = {a: float(np.mean([per_day[s][a] for s in far])) for a in ARMS}
    base, ora = final["uncorrected"], final["oracle"]
    recov = {a: ((final[a] - base) / (ora - base) * 100 if ora > base else float("nan"))
             for a in ARMS}

    day270 = per_day.get("day270")
    out = dict(run=args.run, tau=tau, smoke=args.smoke, seeds=SEEDS,
               far_days=[DAYS[s] for s in far],
               per_day=per_day, final=final, recovered_pct=recov,
               day270={a: (day270[a] if day270 else None) for a in ARMS} if day270 else None)
    outp = _root / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=2)
    print(f"saved {outp}", flush=True)

    # markdown table
    lines = []
    lines.append("# WF prior-correction sweep (targeted MEDIC head)\n")
    lines.append(f"run `{args.run}`, seeds {SEEDS}, present-class macro-F1 "
                 f"(>= {N_MIN} current samples), tau={tau:.4f}\n")
    lines.append("Correction: logit'_c = logit_c + log pi_t(c) - log pi_s(c), "
                 "pi_s=empirical bank prior (none-head).\n")
    hdr = "| day | " + " | ".join(ARMS) + " | budget | flagged |"
    sep = "|" + "---|" * (len(ARMS) + 3)
    lines.append(hdr); lines.append(sep)
    for s in fwd:
        m = per_day[s]
        lines.append("| {} | ".format(m["day"]) +
                     " | ".join(f"{m[a]:.4f}" for a in ARMS) +
                     f" | {m['budget']} | {m['n_flagged']:.0f} |")
    lines.append("")
    lines.append("## Final (avg of days %s)\n" % ", ".join(str(DAYS[s]) for s in far))
    lines.append("| estimator | final macro-F1 | % oracle gain recovered |")
    lines.append("|---|---|---|")
    for a in ARMS:
        lines.append(f"| {a} | {final[a]:.4f} | {recov[a]:.0f}% |")
    lines.append("")
    verdict = ("RLLS >= BBSE" if final["rlls"] >= final["bbse"] else "BBSE > RLLS")
    lines.append(f"**Verdict:** {verdict}; RLLS recovers {recov['rlls']:.0f}% of the "
                 f"oracle gain (BBSE {recov['bbse']:.0f}%).\n")
    mdp = outp.with_suffix(".md")
    open(mdp, "w").write("\n".join(lines))
    print(f"saved {mdp}", flush=True)
    print("\n==== final (days %s) ====" % ",".join(str(DAYS[s]) for s in far))
    for a in ARMS:
        print(f"  {a:12s} {final[a]:.4f}  recovers {recov[a]:5.0f}%", flush=True)


if __name__ == "__main__":
    main()
