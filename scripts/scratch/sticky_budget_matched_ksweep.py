#!/usr/bin/env python
"""BUDGET-MATCHED K-sweep for the sticky-flag ablation.

Sticky (flags held open once raised) gets FQ=0.7857 but at 38,659 labels/yr vs
the full re-evaluated narrow arm's 30,598 (x1.26). That +0.013 FQ is confounded
with a 26% larger label budget. This driver removes the confound: it sweeps K on
the RE-EVALUATED (non-sticky) narrow panel until its capped held-shot budget
reaches ~38,659 labels/yr, then reports the interpolated matched-budget FQ.

CRITICAL: uses the SAME capped held-shot accounting as the sticky harness (both
eval_split's kc=min(K,max(5,present-10)) and prep_targeted's min(K,len(bank))),
NOT the uncapped K*flags accounting of kchoice_multitau_repro.json. K drives BOTH
pack_targeted (repair) AND labels_per_week (budget), swept together.

Protocol identical to tau0p10_sticky_flags_repro.py: tau=0.10 on R_rlls, W16
source, FQ 41-52 all-180 macro-F1, cold balanced LR + RLLS current-week prior
(narrow), buys held out, new wk16 backbone (cesnet_mm_repro_w16_vanilla).

SANITY GATE: reproduces full-narrow K=10 -> FQ 0.7732, labels 30,598 first.

Writes ONLY results/critics_repro/sticky_budget_matched_ksweep.json.

RUN (CPU-only, cpu-killable NO gres):
  python scripts/scratch/sticky_budget_matched_ksweep.py
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

INFDIR = 'results/inference/cesnet_mm_repro_w16_vanilla'
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / INFDIR))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs_repro/estimator_variants_cache.npz'))

import warnings; warnings.filterwarnings('ignore')
import repair_core as rc                        # noqa: E402
import labelprior_repair as LP                  # noqa: E402
import medic_prior_estimators as PE             # noqa: E402
import medic_fullrlls_maintenance as MF         # noqa: E402
from joblib import Parallel, delayed            # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

# reuse the EXACT panel/accounting helpers from the sticky harness
import tau0p10_sticky_flags_repro as SK          # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR; NMIN = rc.N_MIN
TAU = 0.10
STICKY_FQ = 0.7857245057969321          # from ablation_sticky_flags.json
STICKY_LABELS = 38659
OUT = ROOT / 'results/critics_repro/sticky_budget_matched_ksweep.json'


def medic_worker(pack, Xval, yval, max_iter):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = PE.estimate_priors(clf, Xval, yval, Xe)['rlls']
    return w, float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis))


def run_parallel(worker, packs, n_jobs, *wargs):
    res = Parallel(n_jobs=n_jobs, backend='loky')(delayed(worker)(p, *wargs) for p in packs)
    return {w: v for w, v in res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_jobs', type=int, default=16)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--kmax', type=int, default=25)
    args = ap.parse_args()
    weeks = list(range(17, 53))
    eval_weeks = list(range(FQ, 53))
    fwd_weeks = list(range(REF + 1, 53))

    print(f'[cfg] tau={TAU} REF={REF} weeks {weeks[0]}..{weeks[-1]} FQ {FQ}..52 inf={INFDIR}', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    rpanel, nrlls = SK.build_rlls_tau_panel(bbse, TAU)   # RE-EVALUATED (non-sticky) panel
    print(f'[flags] RLLS@tau{TAU} re-eval flags={nrlls}', flush=True)

    # RLLS validation split (rng 7, <=80/class) -- identical recipe.
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    def fqm(cur):
        v = [cur[w] for w in eval_weeks if w in cur]
        return float(np.mean(v)) if v else float('nan')

    def run_K(K):
        """Capped held-shot budget + FQ for the re-evaluated panel at this K."""
        per_wk = SK.labels_per_week(rpanel, fwd_weeks, K)
        yr = int(sum(per_wk.values()))
        packs = [MF.pack_of(rc.prep_targeted(rpanel, w, ctx['bank_f'], ctx['bank_idx'],
                                             ctx['src_by_class'], K=K, seed=rc.SEL_SEED))
                 for w in weeks]
        cur = run_parallel(medic_worker, packs, args.n_jobs, Xval, yval, args.head_max_iter)
        return yr, fqm(cur), per_wk

    # === SANITY GATE: full-narrow K=10 -> FQ 0.7732, labels 30,598 ===========
    t0 = time.time()
    yr10, fq10, _ = run_K(10)
    print(f'[anchor K=10] labels/yr={yr10}  FQ={fq10:.4f}  ({time.time()-t0:.0f}s)', flush=True)
    anchor_ok = (abs(fq10 - 0.7732) <= 0.004) and (abs(yr10 - 30598) <= 50)
    if not anchor_ok:
        print(f'[FATAL] anchor mismatch: FQ {fq10:.4f} vs 0.7732, labels {yr10} vs 30598.', flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(ABORTED=True, anchor_fq=fq10, anchor_labels=yr10,
                       expected=dict(fq=0.7732, labels=30598)), open(OUT, 'w'), indent=2)
        sys.exit(1)
    print('[anchor] OK -- proceeding to budget-matched sweep', flush=True)

    # === SWEEP K until labels/yr >= STICKY_LABELS ============================
    curve = [dict(K=10, labels_per_year_fwd=yr10, fq=fq10)]
    K = 11
    while K <= args.kmax:
        t0 = time.time()
        yr, fq, _ = run_K(K)
        print(f'[K={K:2d}] labels/yr={yr}  FQ={fq:.4f}  ({time.time()-t0:.0f}s)', flush=True)
        curve.append(dict(K=K, labels_per_year_fwd=yr, fq=fq))
        if yr >= STICKY_LABELS:
            break
        K += 1

    # === interpolate matched-budget FQ at STICKY_LABELS =====================
    curve_sorted = sorted(curve, key=lambda d: d['labels_per_year_fwd'])
    matched = None
    for i in range(len(curve_sorted) - 1):
        lo, hi = curve_sorted[i], curve_sorted[i + 1]
        if lo['labels_per_year_fwd'] <= STICKY_LABELS <= hi['labels_per_year_fwd']:
            span = hi['labels_per_year_fwd'] - lo['labels_per_year_fwd']
            frac = 0.0 if span == 0 else (STICKY_LABELS - lo['labels_per_year_fwd']) / span
            fq_i = lo['fq'] + frac * (hi['fq'] - lo['fq'])
            matched = dict(labels_target=STICKY_LABELS, fq_interp=fq_i,
                           bracket_lo=lo, bracket_hi=hi, frac=frac)
            break

    reeval_matched_fq = matched['fq_interp'] if matched else None
    verdict = None; recommendation = None
    if reeval_matched_fq is not None:
        d = reeval_matched_fq - STICKY_FQ
        if reeval_matched_fq >= STICKY_FQ - 0.0005:
            verdict = (f'At matched budget (~{STICKY_LABELS:,} labels/yr) re-evaluation FQ='
                       f'{reeval_matched_fq:.4f} >= sticky FQ={STICKY_FQ:.4f} (d={d:+.4f}). '
                       f'Sticky buys NOTHING at equal budget; re-evaluation dominates.')
            recommendation = ('OMIT the sticky ablation row. Re-evaluation matches/beats '
                              f'sticky at equal budget: at ~{STICKY_LABELS:,} labels/yr the '
                              f'non-sticky narrow reaches FQ={reeval_matched_fq:.4f} vs sticky '
                              f'{STICKY_FQ:.4f}. The +0.013 was a 26% budget artifact.')
        else:
            verdict = (f'At matched budget (~{STICKY_LABELS:,} labels/yr) re-evaluation FQ='
                       f'{reeval_matched_fq:.4f} < sticky FQ={STICKY_FQ:.4f} (d={d:+.4f}). '
                       f'Sticky genuinely helps at equal budget.')
            recommendation = ('KEEP an HONEST budget-matched sticky row: sticky FQ='
                              f'{STICKY_FQ:.4f} vs re-eval FQ={reeval_matched_fq:.4f} at the '
                              f'SAME ~{STICKY_LABELS:,} labels/yr (d={STICKY_FQ-reeval_matched_fq:+.4f}).')

    out = dict(
        protocol='FQ 41-52 all-180 macro-F1, W16 source, cold balanced LR + RLLS '
                 'current-week prior (narrow), buys held out. tau=0.10 label-free '
                 'operating point on R_rlls. NEW wk16 backbone, inf=%s. K swept on '
                 'the RE-EVALUATED (non-sticky) panel; capped held-shot accounting '
                 '(eval_split kc + prep_targeted min(K,bank)) for BOTH arms -- the '
                 'SAME accounting as ablation_sticky_flags.json. NOT the uncapped '
                 'K*flags accounting of kchoice_multitau_repro.json.' % INFDIR,
        tau=TAU, n_flags_reeval=int(nrlls),
        anchor=dict(K=10, fq=fq10, labels_per_year_fwd=yr10,
                    expected_fq=0.7732, expected_labels=30598, ok=bool(anchor_ok)),
        curve=curve,
        sticky_reference=dict(fq=STICKY_FQ, labels_per_year_fwd=STICKY_LABELS,
                              n_flags_sticky=4561),
        matched_budget=matched,
        reeval_matched_fq=reeval_matched_fq,
        verdict=verdict, recommendation=recommendation,
        weeks=weeks, eval_weeks=eval_weeks, fwd_weeks=fwd_weeks,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=2)
    print(f'[json] -> {OUT}', flush=True)

    print('\n==== BUDGET-MATCHED sticky sweep @ tau=0.10 (FQ 41-52 all-180 macro-F1) ====')
    for c in curve:
        print(f'  K={c["K"]:2d}  labels/yr={c["labels_per_year_fwd"]:6d}  FQ={c["fq"]:.4f}')
    print(f'  sticky reference   FQ={STICKY_FQ:.4f}  labels/yr={STICKY_LABELS}')
    if matched:
        print(f'  matched-budget re-eval FQ (interp @ {STICKY_LABELS}) = {reeval_matched_fq:.4f}')
    print(f'\n  VERDICT: {verdict}')
    print(f'  RECOMMENDATION: {recommendation}')


if __name__ == '__main__':
    main()
