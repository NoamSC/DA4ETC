#!/usr/bin/env python
"""App-A estimator ladder for the *repair correction* at the paper's tau=0.10
operating point (new wk16 backbone, clip+mask).

Holds DETECTION FIXED on the RLLS-at-tau=0.10 panel (exactly the shipped
MEDIC-narrow detector, full FQ ~0.773) and K=10 targeted buys, and swaps only
the current-week label-shift prior estimator used in the logit adjustment:
    uncorrected / naive-predicted (q_hat) / argmax-hist / bbse (soft & hard) /
    rlls / em_mlls / oracle (true test-week prior).

This is the ladder quoted in Appendix A ("the final quarter reads X uncorrected,
Y with BBSE or EM, Z with the raw predicted distribution, W with RLLS, and V
with the true distribution"). The shipped repro only anchored BBSE-both at
tau=0.10 (ablation_table_tau0p10_repro.json); this fills the rest of the ladder
at the same operating point with the SHARED repair_core / labelprior machinery,
so every number is protocol-identical to the shipped harness.

Protocol: FQ = weeks 41-52, all-180 macro-F1, W16 source, cold BALANCED LR head,
buys held out of eval. Identical to medic_fullrlls_maintenance.py --tau_labelfree 0.10.

Writes ONLY under results/critics_repro/.

RUN (CPU-only, cpu-killable NO gres):
  python scripts/scratch/tau0p10_estimator_ladder_repro.py
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
sys.path.insert(0, str(ROOT / 'scripts/scratch'))

INFDIR = 'results/inference/cesnet_mm_repro_w16_vanilla'
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / INFDIR))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs_repro/estimator_variants_cache.npz'))

import warnings; warnings.filterwarnings('ignore')
import repair_core as rc                          # noqa: E402
import labelprior_repair as LP                    # noqa: E402
import medic_prior_estimators as PE               # noqa: E402
import medic_fullrlls_maintenance as MF           # noqa: E402
from joblib import Parallel, delayed              # noqa: E402
# reuse the exact RLLS-at-tau panel builder from the ablation driver
import tau0p10_ablation_detector_repro as ABL     # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START
TAU = 0.10
OUT = ROOT / 'results/critics_repro/estimator_ladder_tau0p10_repro.json'

METHODS = ['uncorrected', 'naive_qhat', 'argmax_hist', 'bbse_soft', 'bbse_hard',
           'rlls', 'em_mlls', 'oracle']


def ladder_worker(pack, Xval, yval, max_iter):
    """Cold BALANCED LR head (matches shipped MEDIC-narrow), swap prior only."""
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit_true = LP._prior_from_counts(np.bincount(ye, minlength=N))
    r = {}
    r['uncorrected'] = float(LP.eval_with_prior(clf, Xe, ye))
    r['bbse_hard'] = float(LP.eval_with_prior(
        clf, Xe, ye, pi_t=LP.bbse_target_prior(clf, Xval, yval, Xe, clf.classes_.astype(int)),
        pi_s=pis))
    r['oracle'] = float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit_true, pi_s=pis))
    for name, pit in PE.estimate_priors(clf, Xval, yval, Xe).items():
        r[name] = float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis))
    return w, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=16)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    weeks = [42, 48] if args.quick else list(range(17, 53))
    eval_weeks = [42, 48] if args.quick else list(range(FQ, 53))

    print(f'[cfg] tau={TAU} REF={REF} weeks {weeks[0]}..{weeks[-1]} FQ {FQ}..52 inf={INFDIR}',
          flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    rpanel, nrlls = ABL.build_rlls_tau_panel(bbse, TAU)
    print(f'[flags] RLLS@tau{TAU}={nrlls}', flush=True)

    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    t0 = time.time()
    packs = ABL.pack_targeted(rpanel, weeks, ctx, K=10)
    print(f'[prep] {len(packs)} K=10 targeted packs in {time.time()-t0:.0f}s; running ladder ...',
          flush=True)
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(ladder_worker)(p, Xval, yval, args.head_max_iter) for p in packs)
    per = {w: r for w, r in res}

    fq_weeks = [w for w in eval_weeks if w in per]
    fq = {m: float(np.mean([per[w][m] for w in fq_weeks])) for m in METHODS}

    out = dict(
        protocol='App-A estimator ladder for the REPAIR CORRECTION. Detection FIXED on '
                 'RLLS@tau=0.10 panel (shipped MEDIC-narrow detector), K=10 targeted buys, '
                 'cold BALANCED LR head, buys held out. FQ=41-52 all-180 macro-F1, W16 source. '
                 'NEW wk16 backbone (clip+mask), inf=%s. Only the current-week prior estimator '
                 'is swapped.' % INFDIR,
        tau=TAU, n_flags_rlls=int(nrlls), weeks=weeks, eval_weeks=eval_weeks,
        fq_weeks=fq_weeks, methods=METHODS, fq=fq,
        per_week={str(w): per[w] for w in weeks if w in per},
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=2)
    print(f'[json] -> {OUT}', flush=True)

    base, real = fq['uncorrected'], fq['oracle']
    print('\n==== App-A estimator ladder @ tau=0.10 (FQ 41-52 all-180 macro-F1) ====')
    for m in METHODS:
        rec = (fq[m] - base) / (real - base) * 100 if real > base else float('nan')
        print(f'  {m:14s} FQ={fq[m]:.4f}  recovers {rec:5.0f}% of oracle gain')
    print('  (shipped full MEDIC-narrow, detector on RLLS estimate: 0.773)')


if __name__ == '__main__':
    main()
