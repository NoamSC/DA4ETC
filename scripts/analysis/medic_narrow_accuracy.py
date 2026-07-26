#!/usr/bin/env python
"""MEDIC-narrow per-week micro-ACCURACY (all-180) on the CANONICAL P2 maintenance
protocol that produces macro-F1 whole=0.7341 / FQ=0.7184 (W16 source).

Reuses repair_core context + build_rlls_panel + prep_targeted + RLLS prior exactly
as scripts/analysis/medic_fullrlls_maintenance.py (the medic arm). The only addition:
the worker also returns micro-accuracy = mean(pred == ye) over the SAME held-out
current-week eval flows (bought shots excluded via prep_targeted's held mask), using
the SAME prior-adjusted head that yields macro-F1. Emits per-week macro-F1 (sanity
anchor) AND per-week accuracy, plus whole-year + FQ (weeks 41-52) means.

OUT: results/critics/medic_narrow_accuracy.json
"""
import json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

# W16 source regime (canonical anchor). Match medic_fullrlls_maintenance.py defaults.
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs/isolation_w16/isolation_scores_cache.npz'))
os.environ.setdefault('JR_THR', '0.21595234348064105')
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs/isolation_w16/estimator_variants_cache.npz'))

import repair_core as rc
import labelprior_repair as LP
import medic_prior_estimators as PE
import joint_repair_allflagged as jr
from joblib import Parallel, delayed
import medic_fullrlls_maintenance as M   # reuse build_rlls_panel / pack_of

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR
CLS = np.arange(N)
HEAD_MAX_ITER = 200
N_JOBS = 14
SEED = rc.SEL_SEED


def medic_worker_acc(pack, Xval, yval, max_iter):
    """Identical fit + RLLS prior as medic_fullrlls_maintenance.medic_worker, but
    reproduce eval_with_prior's prediction inline to also return micro-accuracy."""
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = PE.estimate_priors(clf, Xval, yval, Xe)['rlls']
    # --- exact copy of LP.eval_with_prior prediction path ---
    S = clf.predict_log_proba(Xe)
    classes = clf.classes_.astype(int)
    adj = np.log(np.clip(pit[classes], 1e-12, None)) - np.log(np.clip(pis[classes], 1e-12, None))
    pred = classes[np.argmax(S + adj[None, :], axis=1)]
    mf1 = jr.macro_f1_all(ye, pred, CLS)          # anchor: must match shipped medic arm
    acc = float(np.mean(pred == ye))              # micro-accuracy on held-out eval
    return w, float(mf1), acc, int(len(ye))


def main():
    weeks = list(range(17, 53))
    print(f'[cfg] REF={REF} THR={THR:.5f} weeks {weeks[0]}..{weeks[-1]} FQ>={FQ}', flush=True)

    print('[ctx] bank + BBSE panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    nbbse = sum(len(bbse['flagged_weeks'][cc]) for cc in range(N))
    rpanel, nrlls, thr = M.build_rlls_panel(bbse, nbbse)
    print(f'[flags] BBSE={nbbse} RLLS={nrlls} thr_rlls={thr:.4f}', flush=True)

    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    t0 = time.time()
    mpacks = [M.pack_of(rc.prep_targeted(rpanel, w, ctx['bank_f'], ctx['bank_idx'],
                                         ctx['src_by_class'], seed=SEED))
              for w in weeks]
    res = Parallel(n_jobs=N_JOBS, backend='loky')(
        delayed(medic_worker_acc)(p, Xval, yval, HEAD_MAX_ITER) for p in mpacks)
    print(f'[medic] {len(weeks)} weeks in {time.time()-t0:.0f}s', flush=True)

    macro = {w: mf1 for w, mf1, _, _ in res}
    acc = {w: a for w, _, a, _ in res}
    nev = {w: n for w, _, _, n in res}

    def wmean(d):
        return float(np.mean([d[w] for w in weeks if w in d]))

    def fqmean(d):
        return float(np.mean([d[w] for w in weeks if w >= FQ and w in d]))

    out = dict(
        tag='w16', reference_week=int(REF), thr_rlls=float(thr),
        n_flags_rlls=int(nrlls), seed=int(SEED), weeks=weeks, fq_start=FQ,
        protocol='canonical medic_fullrlls_maintenance W16 medic arm '
                 '(RLLS-detect + cold balanced-LR head on targeted bank + RLLS prior)',
        per_week_macro_f1={str(w): macro[w] for w in weeks},
        per_week_accuracy={str(w): acc[w] for w in weeks},
        per_week_n_eval={str(w): nev[w] for w in weeks},
        summary=dict(
            macro_f1=dict(whole=wmean(macro), final_quarter=fqmean(macro)),
            accuracy=dict(whole=wmean(acc), final_quarter=fqmean(acc)),
        ),
    )
    outp = ROOT / 'results/critics/medic_narrow_accuracy.json'
    json.dump(out, open(outp, 'w'), indent=2)

    print('\n==== MEDIC-narrow (W16) ====')
    print(f"  macro-F1  whole {out['summary']['macro_f1']['whole']:.4f}  "
          f"FQ {out['summary']['macro_f1']['final_quarter']:.4f}  "
          f"(anchor: whole 0.7341 / FQ 0.7184)")
    print(f"  accuracy  whole {out['summary']['accuracy']['whole']:.4f}  "
          f"FQ {out['summary']['accuracy']['final_quarter']:.4f}")
    print(f'[json] -> {outp}')


if __name__ == '__main__':
    main()
