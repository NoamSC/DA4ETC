"""Full MEDIC with RLLS for BOTH detection and repair (no BBSE) — directive:
"the 1000x label shift is not real", so use RLLS (higher clean detection AUROC)
everywhere. Compares to the shipped heterogeneous pipeline (BBSE-detect + RLLS-repair).

Detection: threshold the RLLS-corrected entropy residual R_rlls (figs/isolation_w16/
estimator_variants_cache.npz) to flags, threshold CALIBRATED so RLLS flags the SAME
total count as the BBSE panel over forward weeks (isolates estimator quality, not
aggressiveness). Repair: RLLS current-week prior correction on the balanced head.
Reuses repair_core.prep_targeted via an R-shift so is_flagged works with RLLS scores.

Arms (P2, FQ 41-52, all-180 macro-F1, K=10):
  bbse_detect_uncorr     BBSE flags + no prior      (~0.670 anchor)
  bbse_detect_rlls_prior BBSE flags + RLLS prior     (~0.707, shipped)
  rlls_detect_uncorr     RLLS flags + no prior
  rlls_detect_rlls_prior RLLS flags + RLLS prior     (the "full RLLS" pipeline)
Output: results/critics/rlls_full_medic.json
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts/analysis'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT/'results/inference_auditfix/week_16_vanilla_bs64'))
os.environ.setdefault('JR_REF_WEEK', '16')
import repair_core as rc, labelprior_repair as LP, medic_prior_estimators as PE
from joblib import Parallel, delayed
N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR; NMIN = rc.N_MIN


def build_rlls_panel(match_count):
    """Panel dict with R shifted so rc.is_flagged (global THR) fires exactly where
    R_rlls > thr_rlls; thr_rlls calibrated so #flags == match_count over fwd weeks."""
    c = np.load(ROOT/'figs/isolation_w16/estimator_variants_cache.npz')
    wn = c['week_nums'].astype(int); R = c['R_rlls']; Nt = c['Ntrue']
    row_of = {int(wn[i]): i for i in range(len(wn))}
    fwd = sorted(w for w in wn if w > REF and w in row_of)
    cands = [R[row_of[w], cc] for w in fwd for cc in range(N)
             if Nt[row_of[w], cc] >= NMIN and np.isfinite(R[row_of[w], cc])]
    cands.sort(reverse=True)
    thr = cands[min(match_count, len(cands)) - 1]           # value giving match_count flags
    Rsh = R - thr + THR                                     # is_flagged: Rsh>THR <=> R>thr
    panel = dict(R=Rsh, Nt=Nt, row_of=row_of, fwd_all=fwd)
    panel['flagged_weeks'] = {cc: [w for w in fwd if rc.is_flagged(panel, w, cc)]
                              for cc in range(N)}
    nfl = sum(len(v) for v in panel['flagged_weeks'].values())
    return panel, nfl, thr


def worker(pack, Xval, yval, use_rlls_prior, max_iter):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    if not use_rlls_prior:
        return w, LP.eval_with_prior(clf, Xe, ye)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = PE.estimate_priors(clf, Xval, yval, Xe)['rlls']
    return w, LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis)


def pack_of(payload):
    w, Xb, yb, Xe, ye, _ = payload
    return dict(w=w, Xb=Xb.astype(np.float32), yb=yb.astype(np.int64),
                Xe=Xe.astype(np.float32), ye=ye.astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=14)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    weeks = [42, 48] if args.quick else list(range(17, 53))

    print('[ctx] bank ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']
    nbbse = sum(len(bbse['flagged_weeks'][c]) for c in range(N))
    rpanel, nrlls, thr = build_rlls_panel(nbbse)
    # flag overlap
    bset = {(w, c) for c in range(N) for w in bbse['flagged_weeks'][c]}
    rset = {(w, c) for c in range(N) for w in rpanel['flagged_weeks'][c]}
    jac = len(bset & rset) / max(len(bset | rset), 1)
    print(f'[flags] BBSE={nbbse} RLLS={nrlls} (thr_rlls={thr:.4f}) overlap-Jaccard={jac:.3f}', flush=True)

    src = ctx['src_emb']; slab = ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]; vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    def run(panel, use_rlls_prior, label):
        t0 = time.time()
        packs = [pack_of(rc.prep_targeted(panel, w, ctx['bank_f'], ctx['bank_idx'], ctx['src_by_class']))
                 for w in weeks]
        res = Parallel(n_jobs=args.n_jobs, backend='loky')(
            delayed(worker)(p, Xval, yval, use_rlls_prior, args.head_max_iter) for p in packs)
        cur = {w: v for w, v in res}
        fq = float(np.mean([cur[w] for w in weeks if w >= FQ]))
        print(f'[{label}] FQ={fq:.4f}  ({time.time()-t0:.0f}s)', flush=True)
        return fq, cur

    arms = {}
    arms['bbse_detect_uncorr'], _   = run(bbse,   False, 'bbse_detect_uncorr')
    arms['bbse_detect_rlls_prior'], _ = run(bbse, True,  'bbse_detect_rlls_prior')
    arms['rlls_detect_uncorr'], _   = run(rpanel, False, 'rlls_detect_uncorr')
    arms['rlls_detect_rlls_prior'], _ = run(rpanel, True, 'rlls_detect_rlls_prior')

    out = dict(weeks=weeks, n_flags_bbse=int(nbbse), n_flags_rlls=int(nrlls),
               flag_jaccard=jac, thr_rlls=float(thr), fq=arms,
               refs=dict(flat=0.727, bbse_detect_bbse_prior=0.697))
    (ROOT/'results/critics').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT/'results/critics/rlls_full_medic.json', 'w'), indent=2)
    print('\n== FQ macro-F1 ==')
    for k, v in arms.items(): print(f'  {k:24s} {v:.4f}')
    print(f'  {"[ref] flat":24s} 0.7270\n  {"[ref] BBSE-det+BBSE-prior":24s} 0.6970')
    print('[json] -> results/critics/rlls_full_medic.json')


if __name__ == '__main__':
    main()
