#!/usr/bin/env python
"""Consolidated-ablation NEW arms on the CANONICAL full-RLLS MEDIC-narrow base
(W16 source, results/inference_auditfix/week_16_vanilla_bs64, FQ = weeks 41-52,
all-180 macro-F1, buys excluded — the exact medic_fullrlls_maintenance protocol).

Existing ablations for warm-head and windowed-bank were measured on OTHER bases
(warm_head_medic.json: BBSE-detect+RLLS-prior 0.707 base; bank_management /
jumpstay: uncorrected-0.67 or oracle-flag bases). This script re-runs ONLY those
two component ablations on the canonical 0.7184 base, plus a 0-ablation anchor
that must reproduce the canonical curve bit-for-bit before the new arms are
trusted.

Arms (all share the identical held-out eval rows of the canonical protocol):
  anchor      cold accumulating bank, RLLS detect + RLLS prior  == canonical
              (hard-asserts per-week equality vs medic_fullrlls_maintenance_w16.json)
  windowed5   same, but the PAID bank forgets buys older than 5 weeks
  windowed10  same, window 10 weeks   (source head_cap rows are kept, as in
              bank_management_repair windowed_lr)
  warm30      warm-started persistent LR head (30 LBFGS iters/week, sequential
              chain, class-balanced like the canonical cold head), RLLS prior
  warm100     same, 100 iters/week

Non-invasive: imports repair_core / medic_fullrlls_maintenance verbatim; no
canonical file is touched. Incremental json after every arm.

OUT: results/critics/ablation/ablation_arms_w16.json
RUN (CPU-only, slurm cpu-killable, NO gres):
  python scripts/analysis/ablation_arms.py [--quick]
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'))
os.environ.setdefault('JR_REF_WEEK', '16')

import warnings
warnings.filterwarnings('ignore')
import repair_core as rc                        # noqa: E402
import labelprior_repair as LP                  # noqa: E402
import medic_prior_estimators as PE             # noqa: E402
import medic_fullrlls_maintenance as MF         # noqa: E402
from joblib import Parallel, delayed            # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START
CANON = ROOT / 'results/critics/medic_fullrlls_maintenance_w16.json'
OUT = ROOT / 'results/critics/ablation/ablation_arms_w16.json'


def build_val(ctx):
    """Identical recipe to medic_fullrlls_maintenance (rng 7, <=80/class)."""
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    return src[vm].astype(np.float32), slab[vm].astype(np.int64)


def src_means(ctx):
    se, sl = ctx['src_emb'], ctx['src_lab']
    g = se.mean(0)
    M = np.tile(g, (N, 1)).astype(np.float64)
    for c in np.unique(sl):
        M[int(c)] = se[sl == c].mean(0)
    return M


def pad_all_classes(Xb, yb, M):
    present = set(int(c) for c in np.unique(yb))
    missing = [c for c in range(N) if c not in present]
    if not missing:
        return Xb, yb
    return (np.vstack([Xb, M[missing]]),
            np.concatenate([yb, np.array(missing, dtype=yb.dtype)]))


def targeted_packs(panel, weeks, ctx):
    return [MF.pack_of(rc.prep_targeted(panel, w, ctx['bank_f'], ctx['bank_idx'],
                                        ctx['src_by_class'], seed=rc.SEL_SEED))
            for w in weeks]


def run_parallel(packs, Xval, yval, n_jobs):
    out = Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(MF.medic_worker)(p, Xval, yval, 200) for p in packs)
    return {w: v for w, v in out}


def run_warm(packs, M, Xval, yval, n_iter):
    """Persistent warm-start LR chain, week-ordered; canonical-matching head
    hyperparams (C=1, class_weight='balanced', lbfgs) + RLLS prior at eval."""
    warm = LogisticRegression(warm_start=True, max_iter=n_iter, C=1.0,
                              class_weight='balanced', solver='lbfgs', n_jobs=1)
    out = {}
    for pk in packs:
        w = pk['w']
        Xb, yb = pk['Xb'].astype(np.float64), pk['yb']
        Xe, ye = pk['Xe'].astype(np.float64), pk['ye']
        pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
        Xp, yp = pad_all_classes(Xb, yb, M)
        warm.fit(Xp, yp)
        pit = PE.estimate_priors(warm, Xval, yval, Xe)['rlls']
        out[w] = float(LP.eval_with_prior(warm, Xe, ye, pi_t=pit, pi_s=pis))
        print(f'  [warm{n_iter}] week {w}: {out[w]:.4f}', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--arms', default='anchor,windowed5,windowed10,warm30,warm100')
    args = ap.parse_args()
    weeks = [42, 48] if args.quick else list(range(17, 53))
    arms = args.arms.split(',')

    print('[ctx] bank + panels ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    nbbse = sum(len(bbse['flagged_weeks'][cc]) for cc in range(N))
    rpanel, nrlls, thr = MF.build_rlls_panel(bbse, nbbse)
    print(f'[flags] BBSE={nbbse} RLLS={nrlls} thr_rlls={thr:.4f}', flush=True)
    Xval, yval = build_val(ctx)
    canon_pw = json.load(open(CANON))['per_week']['medic']

    res, meta = {}, dict(
        base='canonical full-RLLS MEDIC-narrow (W16, thr_rlls=%.6f)' % thr,
        protocol='p2/all-180 macro-F1, W16 vanilla subsample, buys excluded, '
                 'fwd 17..52, FQ 41..52, RLLS detect + cold-or-warm LR head + '
                 'RLLS current-week prior',
        n_flags_rlls=int(nrlls), weeks=weeks, fq_start=FQ, quick=args.quick,
        inference_dir=os.environ['REPAIR_INF_DIR'],
        canonical_json=str(CANON))

    def flush(anchor_check=None):
        def fqm(c):
            v = [c[w] for w in weeks if w >= FQ and w in c]
            return float(np.mean(v)) if v else float('nan')
        out = dict(meta, anchor_check=anchor_check,
                   fq={k: fqm(c) for k, c in res.items()},
                   whole={k: float(np.mean([c[w] for w in weeks if w in c]))
                          for k, c in res.items()},
                   per_week={k: {str(w): c[w] for w in weeks if w in c}
                             for k, c in res.items()})
        OUT.parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(OUT, 'w'), indent=2)
        return out

    anchor_check = None
    if 'anchor' in arms:
        t0 = time.time()
        packs = targeted_packs(rpanel, weeks, ctx)
        res['anchor'] = run_parallel(packs, Xval, yval, args.n_jobs)
        del packs
        diffs = {w: abs(res['anchor'][w] - canon_pw[str(w)])
                 for w in weeks if str(w) in canon_pw}
        mx = max(diffs.values())
        anchor_check = dict(max_abs_perweek_diff=float(mx),
                            fq=float(np.mean([res['anchor'][w] for w in weeks if w >= FQ])),
                            passes=bool(mx < 1e-9))
        print(f'[anchor] {time.time()-t0:.0f}s  FQ='
              f'{anchor_check["fq"]:.6f}  max|diff| vs canonical={mx:.2e}', flush=True)
        flush(anchor_check)
        if mx >= 1e-9:
            print('[FATAL] anchor does NOT reproduce the canonical curve; '
                  'aborting before the ablation arms.', flush=True)
            sys.exit(1)

    for name in arms:
        if name.startswith('windowed'):
            W = int(name.replace('windowed', ''))
            t0 = time.time()
            packs = []
            for w in weeks:
                fw = {cc: [u for u in rpanel['flagged_weeks'][cc] if u > w - W]
                      for cc in range(N)}
                wp = dict(rpanel, flagged_weeks=fw)
                packs.append(MF.pack_of(rc.prep_targeted(
                    wp, w, ctx['bank_f'], ctx['bank_idx'],
                    ctx['src_by_class'], seed=rc.SEL_SEED)))
            res[name] = run_parallel(packs, Xval, yval, args.n_jobs)
            del packs
            print(f'[{name}] {time.time()-t0:.0f}s', flush=True)
            flush(anchor_check)

    if any(a.startswith('warm') for a in arms):
        M = src_means(ctx)
        packs = targeted_packs(rpanel, weeks, ctx)   # same banks as anchor
        for name in arms:
            if not name.startswith('warm'):
                continue
            ni = int(name.replace('warm', ''))
            t0 = time.time()
            res[name] = run_warm(packs, M, Xval, yval, ni)
            print(f'[{name}] {time.time()-t0:.0f}s', flush=True)
            flush(anchor_check)

    out = flush(anchor_check)
    print('\n==== FQ (41-52) all-180 macro-F1, canonical full-RLLS base ====')
    for k, v in out['fq'].items():
        print(f'  {k:12s} {v:.4f}')
    print(f'[json] -> {OUT}')


if __name__ == '__main__':
    main()
