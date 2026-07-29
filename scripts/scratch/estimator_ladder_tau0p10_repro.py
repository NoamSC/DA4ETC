#!/usr/bin/env python
"""Appendix-A REPAIR-CORRECTION estimator ladder at tau=0.10 (new wk16 backbone).

Fills paper/main.tex App A (sec app:estimators) placeholders:
  "the final quarter reads <uncorrected> uncorrected, <bbse/em> with BBSE or EM,
   <naive_qhat> with the raw predicted distribution, <rlls> with RLLS, and
   <oracle> with the true distribution".

Protocol is byte-identical to tau0p10_ablation_detector_repro.py: the SAME
RLLS-at-tau=0.10 detection gate, the SAME balanced cold LR head, the SAME
K=10 targeted accumulating bank, FQ = weeks 41-52, all-180 macro-F1, W16 source,
buys held out of eval. Only the prior estimator used for the logit adjustment
varies across arms (detection is held fixed on the RLLS gate). The RLLS arm must
reproduce the 0.773 of Table I (sanity anchor).

Writes ONLY results/critics_repro/estimator_ladder_tau0p10_repro.json.

RUN (CPU-only, cpu-killable, NO --gres):
  python scripts/scratch/estimator_ladder_tau0p10_repro.py [--quick]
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
# reuse the EXACT tau=0.10 RLLS panel builder + pack helpers from the ablation driver
import tau0p10_ablation_detector_repro as ABL     # noqa: E402
from joblib import Parallel, delayed              # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR
TAU = 0.10
OUT = ROOT / 'results/critics_repro/estimator_ladder_tau0p10_repro.json'

# the repair-correction ladder arms (detection held fixed on RLLS tau=0.10 gate).
# 'oracle' uses the true target prior; 'uncorrected' applies no logit adjustment.
LADDER = ['uncorrected', 'naive_qhat', 'argmax_hist', 'bbse_soft', 'bbse_hard',
          'em_mlls', 'rlls', 'oracle']


def ladder_worker(pack, Xval, yval, max_iter):
    """Balanced cold LR head (== shipped MEDIC), evaluated once per prior arm."""
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit_true = LP._prior_from_counts(np.bincount(ye, minlength=N))
    ests = PE.estimate_priors(clf, Xval, yval, Xe)
    pit_bbse = LP.bbse_target_prior(clf, Xval, yval, Xe, clf.classes_.astype(int))
    r = {}
    r['uncorrected'] = float(LP.eval_with_prior(clf, Xe, ye))
    r['bbse_hard'] = float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit_bbse, pi_s=pis))
    r['oracle'] = float(LP.eval_with_prior(clf, Xe, ye, pi_t=pit_true, pi_s=pis))
    for name in ('naive_qhat', 'argmax_hist', 'bbse_soft', 'em_mlls', 'rlls'):
        r[name] = float(LP.eval_with_prior(clf, Xe, ye, pi_t=ests[name], pi_s=pis))
    # composition-estimation accuracy: TV / L1 distance of estimated prior to
    # the TRUE target prior (for App A "BBSE estimates that composition about X
    # more accurately than RLLS"). Normalize each prior to a distribution first.
    def _norm(p):
        p = np.asarray(p, float); s = p.sum()
        return p / s if s > 0 else p
    pt = _norm(pit_true)
    def _tv(pi):  # total variation = 0.5 * L1
        return float(0.5 * np.abs(_norm(pi) - pt).sum())
    def _l1(pi):
        return float(np.abs(_norm(pi) - pt).sum())
    r['tv_bbse_soft'] = _tv(ests['bbse_soft']); r['l1_bbse_soft'] = _l1(ests['bbse_soft'])
    r['tv_bbse_hard'] = _tv(pit_bbse);          r['l1_bbse_hard'] = _l1(pit_bbse)
    r['tv_rlls'] = _tv(ests['rlls']);           r['l1_rlls'] = _l1(ests['rlls'])
    r['tv_em_mlls'] = _tv(ests['em_mlls']);     r['l1_em_mlls'] = _l1(ests['em_mlls'])
    r['tv_naive_qhat'] = _tv(ests['naive_qhat'])
    return w, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=16)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    weeks = [42, 48] if args.quick else list(range(17, 53))
    eval_weeks = [42, 48] if args.quick else list(range(FQ, 53))

    print(f'[cfg] tau={TAU} REF={REF} weeks {weeks[0]}..{weeks[-1]} FQ {FQ}..52', flush=True)
    print('[ctx] bank + BBSE panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    rpanel, nrlls = ABL.build_rlls_tau_panel(bbse, TAU)
    print(f'[flags] RLLS@tau{TAU} = {nrlls}', flush=True)

    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    t0 = time.time()
    mpacks = ABL.pack_targeted(rpanel, weeks, ctx, K=10)
    print(f'[prep] {len(mpacks)} targeted K=10 packs; fitting {len(LADDER)} arms ...', flush=True)
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(ladder_worker)(p, Xval, yval, args.head_max_iter) for p in mpacks)
    per = {w: r for w, r in res}

    fq_weeks = [w for w in eval_weeks if w in per]
    fq = {m: float(np.mean([per[w][m] for w in fq_weeks])) for m in LADDER}
    whole = {m: float(np.mean([per[w][m] for w in per])) for m in LADDER}
    # composition-estimation accuracy (mean over FQ weeks), lower = better
    err_keys = [k for k in next(iter(per.values())) if k.startswith(('tv_', 'l1_'))]
    est_err = {k: float(np.mean([per[w][k] for w in fq_weeks])) for k in err_keys}

    out = {
        'tau': TAU, 'n_flags_rlls': int(nrlls),
        'fq_weeks': [fq_weeks[0], fq_weeks[-1]] if fq_weeks else [],
        'head': 'balanced cold LR (shipped MEDIC), K=10 targeted accumulating bank',
        'note': 'detection held fixed on RLLS tau=0.10 gate; only repair prior varies. '
                'rlls arm is the sanity anchor and must reproduce ~0.773 of Table I. '
                'est_err = mean over FQ weeks of TV/L1 distance from estimated prior to '
                'true target prior (composition accuracy; lower is better).',
        'fq': fq, 'whole': whole, 'est_err': est_err,
        'per_week': {str(w): per[w] for w in sorted(per)},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=2)
    print(f'\n==== FQ ({fq_weeks[0] if fq_weeks else "?"}-52) repair-correction ladder @ tau=0.10 ====',
          flush=True)
    for m in LADDER:
        print(f'  {m:14s} FQ={fq[m]:.4f}', flush=True)
    print('  --- composition accuracy (TV to true prior, lower=better) ---', flush=True)
    for k in sorted(est_err):
        if k.startswith('tv_'):
            print(f'  {k:16s} {est_err[k]:.5f}', flush=True)
    print(f'[anchor] rlls={fq["rlls"]:.4f} (should be ~0.773)', flush=True)
    print(f'[json] -> {OUT}  ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
