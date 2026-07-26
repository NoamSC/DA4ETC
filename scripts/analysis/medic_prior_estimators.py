"""Fork: compare MORE label-shift prior estimators for MEDIC prior-correction.
Same none-head targeted MEDIC + logit adjustment as labelprior_repair (pi_s=empirical),
evaluated over the final quarter (weeks 41-52) so numbers are directly comparable to:
  MEDIC uncorrected 0.665 | +BBSE-hard 0.697 | +oracle 0.724 | flat 0.729.

5 NEW estimators (+ uncorrected/bbse_hard/oracle as reproduction gates):
  em_mlls    Saerens-Latinne-Decaestecker EM (MLE of target prior from target soft preds)
  rlls       regularized BBSE: (C^T C + lam I)^-1 (C^T mu + lam 1), soft confusion
  bbse_soft  soft confusion matrix, solved via pinv (hard version is 'bbse_hard')
  naive_qhat predict-then-aggregate: prior = mean target softmax (no confusion correction)
  argmax_hist normalized histogram of hard target predictions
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
from joblib import Parallel, delayed
N = rc.N_CLASSES; FQ_START = rc.FQ_START


def _full(prior_k, classes):
    v = np.zeros(N); v[classes] = np.clip(prior_k, 0, None)
    s = v.sum(); return v / s if s > 0 else _uniform(classes)


def _uniform(classes):
    v = np.zeros(N); v[classes] = 1.0 / len(classes); return v


def estimate_priors(clf, Xval, yval, Xe):
    classes = clf.classes_.astype(int)
    idx = {int(c): i for i, c in enumerate(classes)}; K = len(classes)
    vp = clf.predict_proba(Xval)                 # [nv,K] soft, source
    tp = clf.predict_proba(Xe)                    # [nt,K] soft, target
    thard = clf.predict(Xe)
    # source-val prior over the K bank classes
    pv = np.zeros(K)
    for y in yval:
        if int(y) in idx: pv[idx[int(y)]] += 1
    pv = pv / max(pv.sum(), 1)
    mu = tp.mean(0)                               # soft target pred marginal
    # soft conditional confusion C[k,j] = E_val[p(pred=k|x)|true=j]
    Csoft = np.zeros((K, K))
    for j in range(K):
        m = np.array([idx.get(int(y), -1) == j for y in yval])
        if m.sum() > 0: Csoft[:, j] = vp[m].mean(0)
    out = {}
    # --- EM / MLLS (Saerens) ---
    pi = pv.copy()
    for _ in range(200):
        w = pi / np.clip(pv, 1e-8, None)
        adj = tp * w[None, :]
        adj /= np.clip(adj.sum(1, keepdims=True), 1e-12, None)
        pin = adj.mean(0)
        if np.abs(pin - pi).sum() < 1e-6: pi = pin; break
        pi = pin
    out['em_mlls'] = _full(pi, classes)
    # --- RLLS (regularized, soft C) ---
    lam = 0.01 * np.trace(Csoft.T @ Csoft) / K
    w = np.linalg.solve(Csoft.T @ Csoft + lam * np.eye(K), Csoft.T @ mu + lam * np.ones(K))
    out['rlls'] = _full(np.clip(w, 0, None) * pv, classes)
    # --- BBSE-soft (pinv; hard version handled by LP.bbse_target_prior) ---
    w = np.linalg.pinv(Csoft, rcond=1e-2) @ mu
    out['bbse_soft'] = _full(np.clip(w, 0, None) * pv, classes)
    # --- naive predict-then-aggregate (q_hat) ---
    out['naive_qhat'] = _full(mu, classes)
    # --- argmax histogram of target hard preds ---
    hh = np.zeros(K)
    for p in thard:
        if int(p) in idx: hh[idx[int(p)]] += 1
    out['argmax_hist'] = _full(hh, classes)
    return out


def worker(pack, Xval, yval, max_iter):
    w = pack['w']; Xb, yb, Xe, ye = pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=False, max_iter=max_iter)     # none head (matches table)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit_true = LP._prior_from_counts(np.bincount(ye, minlength=N))
    r = {}
    r['uncorrected'] = LP.eval_with_prior(clf, Xe, ye)
    r['bbse_hard'] = LP.eval_with_prior(clf, Xe, ye,
                        pi_t=LP.bbse_target_prior(clf, Xval, yval, Xe, clf.classes_), pi_s=pis)
    r['oracle'] = LP.eval_with_prior(clf, Xe, ye, pi_t=pit_true, pi_s=pis)
    for name, pit in estimate_priors(clf, Xval, yval, Xe).items():
        r[name] = LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis)
    return w, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', default='41-52')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--out', default='results/critics/medic_prior_estimators.json')
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.weeks.split('-')); weeks = list(range(lo, hi + 1))
    print(f'[ctx] building bank; FQ weeks {weeks} ...', flush=True)
    ctx = rc.build_context(quick=False)
    se, sl = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(sl), bool)
    for cc in np.unique(sl):
        ii = np.where(sl == cc)[0]; vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = se[vm].astype(np.float32), sl[vm].astype(np.int64)
    t0 = time.time()
    packs = [LP.make_week_pack('targeted', w, ctx) for w in weeks]
    print(f'[prep] {len(packs)} packs in {time.time()-t0:.0f}s; fitting+estimating ...', flush=True)
    res = Parallel(n_jobs=a.n_jobs, backend='loky')(
        delayed(worker)(p, Xval, yval, a.head_max_iter) for p in packs)
    per = {w: r for w, r in res}
    methods = ['uncorrected', 'naive_qhat', 'argmax_hist', 'bbse_soft', 'bbse_hard',
               'rlls', 'em_mlls', 'oracle']
    # FQ summary always over weeks 41-52 (subset present), so --weeks 17-52 keeps
    # the FQ table meaning while adding the full maintenance trajectory.
    fq_weeks = [w for w in weeks if w >= FQ_START] or weeks
    fq = {m: float(np.mean([per[w][m] for w in fq_weeks])) for m in methods}
    json.dump({'weeks': weeks, 'fq_weeks': fq_weeks, 'fq': fq,
               'per_week': {str(w): per[w] for w in weeks}},
              open(ROOT / a.out, 'w'), indent=2)
    base, real = fq['uncorrected'], fq['oracle']
    print('\n==== FQ (weeks %d-%d) macro-F1 — prior estimators (none-head MEDIC) ====' % (lo, hi))
    for m in methods:
        rec = (fq[m] - base) / (real - base) * 100 if real > base else float('nan')
        tag = '  [gate]' if m in ('uncorrected', 'bbse_hard', 'oracle') else ''
        print(f'  {m:14s} FQ={fq[m]:.4f}  recovers {rec:5.0f}% of oracle gain{tag}')
    print('  flat reference 0.729')


if __name__ == '__main__':
    main()
