#!/usr/bin/env python
"""CRITIC: MEDIC-narrow maintenance at a LABEL-FREE detector threshold chosen by
an OWAD-style empirical-CDF quantile, vs the shipped Gaussian mean+2*std tau.

Everything downstream of the flag test (RLLS estimator, cold-refit balanced LR
head on the accumulating targeted bank, RLLS current-week prior adjustment,
subsample, buys-excluded eval) is IDENTICAL to
scripts/analysis/medic_fullrlls_maintenance.py -- we import and reuse its
workers / context builder verbatim. The ONLY thing this script changes is how the
per-class detection threshold tau on the RLLS residual R_rlls is calibrated:

  --mode gauss        tau = mean + z*std  of the REFERENCE-WEEK self-null residuals
                      (z=2 default; the shipped label-free recipe -> tau~=0.0184,
                      ~4274 flags, FQ~=0.736). --q is ignored.
  --mode ecdf_global  tau = the q-th PERCENTILE of the SAME reference-week self-null
                      residual set (distribution-free global quantile). One scalar
                      tau applied to every app. This is the apples-to-apples OWAD
                      swap for mean+2sigma (use q=97.72 for the 2-sigma equivalent).
  --mode ecdf_perapp  per-app tau_c = q-th percentile of a BOOTSTRAP of app c's
                      reference-week residual (resample app c's reference-week
                      region flows B times, recompute its corrected residual each
                      time -> a per-app null distribution). Flag if R_rlls[w,c]>tau_c.

The reference-week self-null residuals are computed with the EXACT same code path
as scripts/analysis/labelfree_tau_cesnet.py (build_reference / build_estimators /
corrected_residual on the reference-week inference file), so --mode gauss here is
byte-for-byte the shipped label-free tau.

RUN (CPU-only, no gres):
  python scripts/scratch/narrow_at_tau.py --tag w16 --mode ecdf_global --q 97.72
OUT: results/critics/narrow_at_tau_{tag}_{mode}[_q{q}].json
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

REG = {
    'w16': dict(inf='results/inference_auditfix/week_16_vanilla_bs64', ref=16,
                panel='figs/isolation_w16/isolation_scores_cache.npz',
                thr='0.21595234348064105',
                est='figs/isolation_w16/estimator_variants_cache.npz'),
    'w1':  dict(inf='results/inference_auditfix/week_1_vanilla_bs64', ref=1,
                panel='figs/isolation/isolation_scores_cache.npz',
                thr='0.3536258632788629',
                est='figs/isolation/estimator_variants_cache.npz'),
}


def _set_regime(tag):
    cfg = REG[tag]
    os.environ['REPAIR_INF_DIR'] = str(ROOT / cfg['inf'])
    os.environ['JR_REF_WEEK'] = str(cfg['ref'])
    os.environ['JR_PANEL'] = str(ROOT / cfg['panel'])
    os.environ['JR_THR'] = cfg['thr']
    os.environ['MEDIC_EST_CACHE'] = str(ROOT / cfg['est'])
    return cfg


# --------------------------------------------------------------------------- #
# Reference-week self-null of the RLLS-corrected residual.
# Returns:  null_scalar[c]  (one residual per class; NaN where not scorable)  and
#           a callable boot(c, B, rng) -> np.ndarray of B bootstrap residuals for
#           app c (resampling app c's reference-week region flows).
# Same code path as labelfree_tau_cesnet.py.
# --------------------------------------------------------------------------- #
def reference_null(cfg, seed=42):
    from precision_isolation_ablation import (
        load_week, entropy_rows, build_reference, N_MIN_REGION)
    from isolation_estimator_variants import build_estimators, corrected_residual

    ref_file = ROOT / cfg['inf'] / f"WEEK-2022-{cfg['ref']:02d}.npz"
    print(f'[ref-null] loading {ref_file}', flush=True)
    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(ref_file)
    nc = ref_soft.shape[1]
    ref = build_reference(ref_true, ref_pred, ref_soft, ref_emb, ref_eidx, nc)
    H = entropy_rows(ref_soft)
    estimators = build_estimators(ref_soft, ref_true, nc, seed)
    p_rlls = estimators['rlls'](ref_pred, ref_soft)

    # per-class scalar residual (== r_rlls in labelfree_tau_cesnet.py)
    r_scalar = corrected_residual(ref_pred, H, p_rlls, ref, nc)

    C, cell_H, ref_region_H = ref['C'], ref['cell_H'], ref['ref_region_H']

    # Precompute the per-class SUBTRAHEND (sum_k w_k * cell_H[k,c]) that
    # corrected_residual uses; the only stochastic part under a bootstrap of app
    # c's own region flows is obs = mean(H over resampled region-c flows). p_est
    # is a global label-dist estimate held fixed (source-side), exactly as tau is
    # a source-side null. -> boot residual = mean(H_boot) - subtrahend[c].
    subtrahend = np.full(nc, np.nan)
    for c in range(nc):
        mass = p_rlls * C[:, c]
        valid = (mass > 0) & ~np.isnan(cell_H[:, c])
        if valid.sum() > 0 and mass[valid].sum() > 0:
            w = mass[valid] / mass[valid].sum()
            subtrahend[c] = float(np.dot(w, cell_H[valid, c]))
        else:
            subtrahend[c] = ref_region_H[c]

    region_H = {c: H[ref_pred == c] for c in range(nc)
                if (ref_pred == c).sum() >= N_MIN_REGION}

    def boot(c, B, rng):
        if c not in region_H or not np.isfinite(subtrahend[c]):
            return np.array([])
        h = region_H[c]; n = len(h)
        idx = rng.integers(0, n, size=(B, n))
        obs = h[idx].mean(axis=1)
        return obs - subtrahend[c]

    return r_scalar, boot, nc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', choices=['w16', 'w1'], default='w16')
    ap.add_argument('--mode', choices=['gauss', 'ecdf_global', 'ecdf_perapp'],
                    required=True)
    ap.add_argument('--q', type=float, default=97.72,
                    help='percentile for ecdf modes (ignored for gauss)')
    ap.add_argument('--z', type=float, default=2.0, help='gauss z (default 2)')
    ap.add_argument('--boot', type=int, default=2000,
                    help='bootstrap draws per app for ecdf_perapp')
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--medic_only', action='store_true',
                    help='skip flat/deployed/retrain (narrow sweep only)')
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()

    cfg = _set_regime(args.tag)
    # imports AFTER regime env is set (repair_core reads it at import time)
    import repair_core as rc
    import labelprior_repair as LP
    import medic_prior_estimators as PE
    from joblib import Parallel, delayed
    import medic_fullrlls_maintenance as M

    N = rc.N_CLASSES; REF = rc.REF_WEEK; THR = rc.THR; NMIN = rc.N_MIN; FQ = rc.FQ_START
    assert REF == cfg['ref']

    # ---- reference-week null + tau ---------------------------------------- #
    r_scalar, boot, nc = reference_null(cfg, seed=args.seed)
    fr = r_scalar[np.isfinite(r_scalar)]
    n_scorable = int(fr.size)

    R = np.load(os.environ['MEDIC_EST_CACHE'])['R_rlls']   # (weeks, 180)

    if args.mode == 'gauss':
        tau = float(fr.mean() + args.z * fr.std())
        tau_desc = tau
        col_tau = np.full(N, tau)                          # broadcast global
    elif args.mode == 'ecdf_global':
        tau = float(np.percentile(fr, args.q))
        tau_desc = tau
        col_tau = np.full(N, tau)
    else:  # ecdf_perapp
        rng = np.random.default_rng(args.seed)
        col_tau = np.full(N, np.inf)                       # unscorable -> never flag
        for c in range(N):
            b = boot(c, args.boot, rng)
            if b.size:
                col_tau[c] = float(np.percentile(b, args.q))
        finite = col_tau[np.isfinite(col_tau)]
        tau = float(np.median(finite))                     # summary value
        tau_desc = dict(median=tau, mean=float(finite.mean()),
                        min=float(finite.min()), max=float(finite.max()),
                        n_apps=int(finite.size))

    # ---- build the RLLS panel with the chosen (per-app) tau --------------- #
    # Shift each column so is_flagged (Rsh>THR) <=> R_rlls>tau_c. Reuse the
    # maintenance module's row_of / Nt via its build_rlls_panel scaffolding.
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    rpanel0, _, _ = M.build_rlls_panel(bbse, sum(len(bbse['flagged_weeks'][cc])
                                                 for cc in range(N)))
    Rsh = R - col_tau[None, :] + THR                       # per-column shift
    rpanel = dict(R=Rsh, Nt=rpanel0['Nt'], row_of=rpanel0['row_of'],
                  fwd_all=rpanel0['fwd_all'])
    rpanel['flagged_weeks'] = {cc: [w for w in rpanel['fwd_all']
                                    if rc.is_flagged(rpanel, w, cc)]
                               for cc in range(N)}
    nflags = sum(len(v) for v in rpanel['flagged_weeks'].values())
    print(f'[{args.mode}] q={args.q} tau={tau:.5f} n_scorable_null={n_scorable} '
          f'-> flags={nflags}', flush=True)

    # ---- weeks ------------------------------------------------------------ #
    lo = 17 if REF == 16 else (REF + 1)
    weeks = ([42, 48] if args.quick else list(range(lo, 53)))

    # RLLS validation set (identical recipe to maintenance main) ------------ #
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    # ---- MEDIC-narrow arm ------------------------------------------------- #
    t0 = time.time()
    mpacks = [M.pack_of(rc.prep_targeted(rpanel, w, ctx['bank_f'], ctx['bank_idx'],
                                         ctx['src_by_class'], seed=args.seed))
              for w in weeks]
    mres = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(M.medic_worker)(p, Xval, yval, args.head_max_iter) for p in mpacks)
    medic = {w: v for w, v in mres}
    print(f'[medic] {len(weeks)} weeks in {time.time()-t0:.0f}s', flush=True)

    curves = dict(medic=medic)
    if not args.medic_only:
        t0 = time.time()
        fpacks = [M.pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab'],
                                         sel_seed=args.seed)) for w in weeks]
        fres = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(M.flat_worker)(p, args.head_max_iter) for p in fpacks)
        flat = {w: v for w, v in fres}
        van = os.environ['REPAIR_INF_DIR'].replace(str(ROOT) + '/', '')
        deployed = M.frozen_curve(van, weeks, van)
        retrain = M.frozen_curve(M.RETRAIN_DIR, weeks, van)
        curves.update(flat=flat, deployed=deployed, retrain=retrain)
        print(f'[flat/frozen] {time.time()-t0:.0f}s', flush=True)

    def fqm(cur):
        v = [cur[w] for w in weeks if w >= FQ and w in cur]
        return float(np.mean(v)) if v else float('nan')
    summary = {k: dict(final_quarter=fqm(c),
                       whole=float(np.mean([c[w] for w in weeks if w in c])))
               for k, c in curves.items()}

    # count total buys (labels) across weeks for the narrow arm
    n_labels = int(sum(len(rpanel['flagged_weeks'][cc]) for cc in range(N)) * rc.K)

    out = dict(experiment='owad_ecdf_narrow_tau', tag=args.tag, mode=args.mode,
               q=args.q, z=args.z, reference_week=int(REF), THR=float(THR),
               tau=tau_desc, n_flags=int(nflags), n_labels=n_labels,
               n_scorable_null=n_scorable, boot=(args.boot if args.mode ==
                                                 'ecdf_perapp' else None),
               K=int(rc.K), weeks=weeks, fq_start=int(FQ), seed=args.seed,
               medic_only=args.medic_only,
               per_week={k: {str(w): c[w] for w in weeks if w in c}
                         for k, c in curves.items()},
               summary=summary)
    qs = ('' if args.mode == 'gauss' else f'_q{args.q:g}')
    outp = ROOT / 'results/critics' / f'narrow_at_tau_{args.tag}_{args.mode}{qs}.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    print('\n==== FQ (>=%d) / whole macro-F1 ====' % FQ)
    for k in ('deployed', 'flat', 'medic', 'retrain'):
        if k in summary:
            print(f"  {k:10s} FQ {summary[k]['final_quarter']:.4f}  "
                  f"whole {summary[k]['whole']:.4f}")
    print(f'[flags={nflags} labels={n_labels}] [json] -> {outp}', flush=True)


if __name__ == '__main__':
    main()
