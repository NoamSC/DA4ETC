"""Complementary experiment: WHERE does the current-week label-prior enter the repair?

MEDIC as shipped: the cold LR head is trained class_weight='balanced' (uniform prior)
on the ACCUMULATED targeted bank (source-capped + K-shot paid across weeks), and the
current-week RLLS prior is applied ONLY at inference as a post-hoc logit adjustment
(logit_c += log pi_t(c) - log pi_s(c)). So training uses NEITHER the current-week
prediction NOR last-week sampling.

This script runs the complementary variant: inject the current-week prior into
TRAINING (per-class sample weighting so the LR's implied prior = pi_t), then argmax
raw logits — and compares to the post-hoc logit adjustment. Same targeted bank, same
RLLS/oracle prior, K=10, P2 protocol, FQ weeks 41-52 (bank accumulates from prior
flagged weeks regardless of eval weeks, so 41-52 gives the correct FQ).

Arms (none-head base, matching the estimator ladder where logit_adjust_rlls~0.707):
  uncorrected            balanced-ish none head, argmax raw (bank-empirical prior)
  logit_adjust_rlls      SHIPPED: none head + post-hoc logit adjust by RLLS pi_t
  train_prior_rlls       COMPLEMENTARY: refit with class_weight=pi_t^RLLS/n_c, argmax raw
  logit_adjust_oracle    ceiling for inference-injection (true prior)
  train_prior_oracle     ceiling for training-injection (true prior)
  both_rlls              train_prior AND logit-adjust (should over-correct)
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'))
os.environ.setdefault('JR_REF_WEEK', '16')

import repair_core as rc
import labelprior_repair as LP
import medic_prior_estimators as MPE
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed
N = rc.N_CLASSES; FQ_START = rc.FQ_START


def fit_with_prior(Xb, yb, pi_t, max_iter):
    """LR whose IMPLIED class prior = pi_t, via class_weight[c] = Ntot*pi_t(c)/n_c
    (total weight = Ntot, so C-regularization stays comparable to unweighted)."""
    present, counts = np.unique(yb, return_counts=True)
    Ntot = len(yb)
    cw = {int(c): float(Ntot * max(pi_t[int(c)], 1e-6) / cnt)
          for c, cnt in zip(present, counts)}
    return LogisticRegression(max_iter=max_iter, C=1.0, class_weight=cw,
                              solver='lbfgs', n_jobs=1).fit(Xb, yb)


def worker(pack, Xval, yval, max_iter):
    w = pack['w']; Xb, yb, Xe, ye = pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf0 = LP.fit_lr(Xb, yb, balanced=False, max_iter=max_iter)          # base (none head)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit_true = LP._prior_from_counts(np.bincount(ye, minlength=N))
    pit_rlls = MPE.estimate_priors(clf0, Xval, yval, Xe)['rlls']

    def raw_f1(clf):
        return jr_macro(ye, clf.predict(Xe))

    r = {}
    r['uncorrected'] = LP.eval_with_prior(clf0, Xe, ye)
    r['logit_adjust_rlls'] = LP.eval_with_prior(clf0, Xe, ye, pi_t=pit_rlls, pi_s=pis)
    r['logit_adjust_oracle'] = LP.eval_with_prior(clf0, Xe, ye, pi_t=pit_true, pi_s=pis)
    clf_r = fit_with_prior(Xb, yb, pit_rlls, max_iter)
    r['train_prior_rlls'] = raw_f1(clf_r)
    clf_o = fit_with_prior(Xb, yb, pit_true, max_iter)
    r['train_prior_oracle'] = raw_f1(clf_o)
    # both: prior in training AND post-hoc logit adjust (implied source prior now pit_rlls)
    r['both_rlls'] = LP.eval_with_prior(clf_r, Xe, ye, pi_t=pit_rlls, pi_s=pit_rlls)
    return w, r


def jr_macro(y_true, y_pred):
    import joint_repair_allflagged as jr
    return jr.macro_f1_all(y_true, y_pred, np.arange(N))


ARMS = ['uncorrected', 'logit_adjust_rlls', 'train_prior_rlls',
        'logit_adjust_oracle', 'train_prior_oracle', 'both_rlls']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--weeks', default='41-52')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()
    if args.quick:
        weeks = [42, 48]
    else:
        a, b = args.weeks.split('-'); weeks = list(range(int(a), int(b) + 1))

    print('[ctx] building bank ...', flush=True)
    ctx = rc.build_context(quick=False)
    src_emb, src_lab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(src_lab), bool)
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]; vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval = src_emb[vm].astype(np.float32); yval = src_lab[vm].astype(np.int64)

    t0 = time.time()
    packs = [LP.make_week_pack('targeted', w, ctx) for w in weeks]
    print(f'[prep] {len(packs)} packs in {time.time()-t0:.0f}s; fitting ...', flush=True)
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(worker)(p, Xval, yval, args.head_max_iter) for p in packs)
    per = {w: r for w, r in res}

    def fq(arm):
        v = [per[w][arm] for w in weeks if w >= FQ_START]
        return float(np.mean(v)) if v else float('nan')
    summ = {a: fq(a) for a in ARMS}
    out = dict(weeks=weeks, per_week={str(w): per[w] for w in weeks}, fq=summ,
               note='none-head base; train_prior = class_weight makes implied prior=pi_t then argmax raw; '
                    'logit_adjust = post-hoc (shipped MEDIC repair)')
    (ROOT/'results/critics').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT/'results/critics/medic_prior_where.json', 'w'), indent=2)

    print('\n==== WHERE the current-week prior enters — FQ all-180 macro-F1 ====')
    for a in ARMS:
        print(f'  {a:22s} {summ[a]:.4f}')
    d = summ['train_prior_rlls'] - summ['logit_adjust_rlls']
    print(f'\n  train_prior_rlls − logit_adjust_rlls = {d:+.4f}  '
          f'({"training-injection >=" if d>=-0.002 else "post-hoc logit-adjust wins by"} {abs(d):.4f})')
    print(f'[json] -> results/critics/medic_prior_where.json')


if __name__ == '__main__':
    main()
