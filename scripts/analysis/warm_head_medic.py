"""Fork: maintenance with a WARM-STARTED head (updated from the previous week) vs the
cold-refit baseline, for the RLLS-prior MEDIC. Everything else identical to the
estimator sweep (targeted bank, none-head, RLLS current-week prior, P2 / FQ 41-52):
only the head-fitting changes.

  cold      : fresh LogisticRegression().fit(bank) each week (== medic_prior_estimators
              RLLS arm; anchor ~0.707).
  warm_N    : ONE persistent LogisticRegression(warm_start=True, max_iter=N); each week
              continue N LBFGS iterations from last week's weights on the current
              accumulating targeted bank. Weeks are processed SEQUENTIALLY (warm chain).

Class space is locked to all 180 (each week's bank padded with per-class source means
for any missing class) so warm_start coef shape is stable across weeks. RLLS prior is
recomputed from the (warm) head each week and applied as the same logit adjustment.

Output: results/critics/warm_head_medic.json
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
import repair_core as rc
import labelprior_repair as LP
from medic_prior_estimators import estimate_priors
from sklearn.linear_model import LogisticRegression
N = rc.N_CLASSES; FQ_START = rc.FQ_START


def build_val(ctx):
    se, sl = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(sl), bool)
    for cc in np.unique(sl):
        ii = np.where(sl == cc)[0]; vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    return se[vm].astype(np.float64), sl[vm].astype(np.int64)


def src_means(ctx):
    se, sl = ctx['src_emb'], ctx['src_lab']
    g = se.mean(0)
    M = np.tile(g, (N, 1)).astype(np.float64)
    for c in np.unique(sl):
        M[int(c)] = se[sl == c].mean(0)
    return M


def pad_all_classes(Xb, yb, M):
    """Ensure every class 0..N-1 appears (one source-mean row for any missing) so the
    warm LR keeps a fixed 180-way coef across weeks."""
    present = set(int(c) for c in np.unique(yb))
    missing = [c for c in range(N) if c not in present]
    if not missing:
        return Xb, yb
    Xp = np.vstack([Xb, M[missing]])
    yp = np.concatenate([yb, np.array(missing, dtype=yb.dtype)])
    return Xp, yp


def eval_week(clf, Xe, ye, Xval, yval, pis):
    pit = estimate_priors(clf, Xval, yval, Xe)['rlls']
    return LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis)


def run_config(mode, n_iter, packs, M, Xval, yval):
    """mode='cold' -> fresh head each week; mode='warm' -> persistent warm head, n_iter
    LBFGS iters/week. Sequential over weeks. Returns {week: macroF1_rlls}."""
    warm = LogisticRegression(warm_start=True, max_iter=n_iter, C=1.0,
                              class_weight=None, solver='lbfgs', n_jobs=1) if mode == 'warm' else None
    out = {}
    for pk in packs:                                  # packs are week-ordered
        w = pk['w']
        Xb = pk['Xb'].astype(np.float64); yb = pk['yb']
        Xe = pk['Xe'].astype(np.float64); ye = pk['ye']
        Xb, yb = pad_all_classes(Xb, yb, M)
        pis = LP._prior_from_counts(np.bincount(pk['yb'], minlength=N), eps=1e-6)
        if mode == 'cold':
            clf = LogisticRegression(max_iter=200, C=1.0, class_weight=None,
                                     solver='lbfgs', n_jobs=1).fit(Xb, yb)
        else:
            warm.fit(Xb, yb)                          # warm_start continues from last week
            clf = warm
        out[w] = eval_week(clf, Xe, ye, Xval, yval, pis)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', default='17-52')
    ap.add_argument('--n_iters', default='5,30,100', help='warm n_iter sweep')
    ap.add_argument('--out', default='results/critics/warm_head_medic.json')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.weeks.split('-'))
    weeks = [42, 48] if a.quick else list(range(lo, hi + 1))
    n_iters = [int(x) for x in a.n_iters.split(',')]

    print(f'[ctx] building bank; weeks {weeks[0]}-{weeks[-1]} ...', flush=True)
    ctx = rc.build_context(quick=False)
    Xval, yval = build_val(ctx); M = src_means(ctx)
    t0 = time.time()
    packs = [LP.make_week_pack('targeted', w, ctx) for w in weeks]  # week-ordered, reused across configs
    print(f'[prep] {len(packs)} packs in {time.time()-t0:.0f}s', flush=True)

    configs = [('cold', 200)] + [('warm', ni) for ni in n_iters]
    per = {}
    for mode, ni in configs:
        name = 'cold_refit' if mode == 'cold' else f'warm_{ni}'
        t = time.time()
        per[name] = run_config(mode, ni, packs, M, Xval, yval)
        fqw = [w for w in weeks if w >= FQ_START] or weeks
        fq = float(np.mean([per[name][w] for w in fqw]))
        print(f'[{name}] done in {time.time()-t:.0f}s  FQ={fq:.4f}', flush=True)  # noqa

    fqw = [w for w in weeks if w >= FQ_START] or weeks
    fq = {name: float(np.mean([per[name][w] for w in fqw])) for name in per}
    whole = {name: float(np.mean([per[name][w] for w in weeks])) for name in per}
    json.dump({'weeks': weeks, 'fq_weeks': fqw, 'fq': fq, 'whole': whole,
               'per_week': {name: {str(w): per[name][w] for w in weeks} for name in per},
               'note': 'RLLS-prior MEDIC (none-head). cold=fresh LBFGS/week; warm_N=persistent '
                       'warm_start LBFGS, N iters/week, sequential. cold-refit anchor ~0.707.'},
              open(ROOT / a.out, 'w'), indent=2)
    print('\n==== FQ (41-52) macro-F1 — RLLS MEDIC, warm vs cold head ====')
    print(f'  {"cold_refit":12s} FQ={fq["cold_refit"]:.4f}  (anchor ~0.707)')
    for ni in n_iters:
        print(f'  {"warm_"+str(ni):12s} FQ={fq["warm_"+str(ni)]:.4f}')
    print(f'  [ref] flat 0.729, MEDIC+BBSE 0.697, uncorrected 0.665')


if __name__ == '__main__':
    main()
