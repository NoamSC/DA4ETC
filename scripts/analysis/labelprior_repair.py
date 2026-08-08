#!/usr/bin/env python
"""
labelprior_repair -- does an explicit current-week LABEL-PRIOR correction on the
targeted MEDIC head close its gap to flat?  (Task 70)
====================================================================================

HYPOTHESIS.  flat random labeling beats targeted MEDIC partly because flat's random
buys MATCH the current-week label distribution, so the joint head gets the right
class prior for free.  Targeting skews the bank toward flagged apps, giving the head
the WRONG prior, which hurts the many unflagged classes under macro-F1.  If we bolt
an explicit label-shift (prior) correction onto the targeted head, does it recover
flat's edge?  If oracle-prior correction ~closes the gap -> flat's win IS implicit
label-shift correction (a real positive result).  If not -> flat's edge is coverage.

PROTOCOL: canonical P2 (repair_core): all-180 macro-F1 (absent app -> 0), week-16
subsample, buys excluded from eval, fwd 17..52, FQ 41..52, cold per-week head, K=10,
source cap 150/app.  Bank = ACCUMULATING targeted MEDIC bank (rc.prep_targeted).

CORRECTION.  A cold LR head outputs scores s_c(x).  Label-shift theory: to move from
the head's implicit source prior pi_s(y) to a target prior pi_t(y),
    logit'_c = logit_c + log pi_t(c) - log pi_s(c),   argmax over present classes.
Two knobs:
  * pi_s : the head's implicit source prior.
      - class_weight='balanced'  -> pi_s ~ UNIFORM over present classes  (rc default)
      - class_weight=None        -> pi_s ~ EMPIRICAL bank freq of yb
    We run BOTH so the correction basis is unambiguous.
  * pi_t : the target (current eval-week) label prior.
      - ORACLE : true eval-week class frequencies (Laplace-smoothed)  [ceiling]
      - BBSE   : black-box-shift-estimated, UNSUPERVISED, from a source confusion
                 matrix (held-out ref-week rows) + target prediction histogram
                 [deployable].

ARMS (all on the SAME targeted MEDIC bank + SAME held-out eval rows):
  targeted_balanced            reproduce rc anchor (0.670); pi_s=uniform, no corr.
  targeted_none                pi_s=empirical, no corr (baseline for the corr).
  targeted_balanced_oracle     balanced + logit += log pi_t^oracle           (pi_s=unif)
  targeted_none_oracle         none     + logit += log pi_t^oracle - log pi_s^emp
  targeted_none_bbse           none     + logit += log pi_t^bbse   - log pi_s^emp
  flat_balanced                reproduce flat anchor (0.727), no corr.
  flat_balanced_oracle         flat + oracle prior corr (is flat further improvable?)

OUTPUT: results/critics/labelprior_repair.json

RUN (CPU-only, slurm cpu-killable NO gres)
  python scripts/analysis/labelprior_repair.py            # full
  python scripts/analysis/labelprior_repair.py --quick    # 2-week smoke
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

_DEFAULT_DIR = 'results/inference_auditfix/week_16_vanilla_bs64'
INF_DIR = os.environ.get('REPAIR_INF_DIR', str(ROOT / _DEFAULT_DIR))
os.environ.setdefault('REPAIR_INF_DIR', INF_DIR)
os.environ.setdefault('JR_REF_WEEK', '16')

import joint_repair_allflagged as jr             # noqa: E402
import repair_core as rc                          # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from joblib import Parallel, delayed             # noqa: E402

REF_WEEK = rc.REF_WEEK
FQ_START = rc.FQ_START
N_CLASSES = rc.N_CLASSES
CLS = np.arange(N_CLASSES)


# --------------------------------------------------------------------------- #
# label-shift utilities
# --------------------------------------------------------------------------- #
def _prior_from_counts(counts, eps=1.0):
    """Laplace-smoothed prior over all N_CLASSES from a length-N count vector."""
    p = counts.astype(np.float64) + eps
    return p / p.sum()


def bbse_target_prior(clf, Xval, yval, Xtgt, classes, eps=1e-3):
    """Black-Box Shift Estimation of the target label prior (UNSUPERVISED on target).
    C[k,j] = P(pred=k | true=j) on a labeled source-val set (held-out ref-week rows).
    mu[k]  = P(pred=k) on the unlabeled target.  Solve C w = mu for importance
    weights w_j = pi_t(j)/pi_s(j); pi_t(j) = clip(w_j,0) * pi_s_val(j); renormalize.
    Returns a length-N_CLASSES prior (0 for classes absent from the val set)."""
    nc = len(classes)
    idx = {int(c): i for i, c in enumerate(classes)}
    pv = clf.predict(Xval)
    pt = clf.predict(Xtgt)
    C = np.zeros((nc, nc))
    for j_true, k_pred in zip(yval, pv):
        if j_true in idx:
            C[idx[k_pred], idx[j_true]] += 1
    col = C.sum(0, keepdims=True)
    col[col == 0] = 1.0
    C = C / col                                   # column-normalize -> P(pred|true)
    mu = np.zeros(nc)
    for k in pt:
        mu[idx[k]] += 1
    mu = mu / max(mu.sum(), 1)
    # source-val prior over present classes
    pv_prior = np.zeros(nc)
    for j in yval:
        if j in idx:
            pv_prior[idx[j]] += 1
    pv_prior = pv_prior / max(pv_prior.sum(), 1)
    try:
        w = np.linalg.lstsq(C + eps * np.eye(nc), mu, rcond=None)[0]
    except np.linalg.LinAlgError:
        w = np.ones(nc)
    w = np.clip(w, 0, None)
    pit = w * pv_prior
    if pit.sum() <= 0:
        pit = pv_prior.copy()
    pit = pit / pit.sum()
    full = np.zeros(N_CLASSES)
    for i, c in enumerate(classes):
        full[int(c)] = pit[i]
    return full


def fit_lr(Xb, yb, balanced, max_iter):
    cw = 'balanced' if balanced else None
    return LogisticRegression(max_iter=max_iter, C=1.0, class_weight=cw,
                              solver='lbfgs', n_jobs=1).fit(Xb, yb)


def eval_with_prior(clf, X_eval, y_eval, pi_t=None, pi_s=None, return_preds=False,
                    return_proba=False):
    """argmax of adjusted log-scores.  logit'_c = logit_c + log pi_t(c) - log pi_s(c)
    over the classes the head knows (clf.classes_).  Returns joint all-180 macro-F1.
    With return_preds=True also returns the per-flow (y_eval, pred) arrays so callers
    can bootstrap the eval set (used by the Table-V error-bar dumper).
    With return_proba=True also returns the per-flow adjusted probability matrix
    softmax(S + adj) mapped back to the full N_CLASSES-dim space (columns =
    clf.classes_; absent classes zero-filled), float32 shape (n, N_CLASSES). This
    row-normalized proba reproduces `pred` under argmax by construction."""
    S = clf.predict_log_proba(X_eval)             # (n, n_present)
    classes = clf.classes_.astype(int)
    adj = np.zeros(len(classes))
    if pi_t is not None:
        adj = adj + np.log(np.clip(pi_t[classes], 1e-12, None))
    if pi_s is not None:
        adj = adj - np.log(np.clip(pi_s[classes], 1e-12, None))
    adjusted = S + adj[None, :]                    # (n, n_present) adjusted log-scores
    pred_local = np.argmax(adjusted, axis=1)
    pred = classes[pred_local]
    f1 = jr.macro_f1_all(y_eval, pred, CLS)
    if not (return_preds or return_proba):
        return f1
    ret = [f1]
    if return_preds:
        ret += [np.asarray(y_eval), pred]
    if return_proba:
        # softmax over present classes (numerically stable), scatter into 180-dim.
        z = adjusted - adjusted.max(axis=1, keepdims=True)
        ez = np.exp(z)
        sm = ez / ez.sum(axis=1, keepdims=True)   # (n, n_present)
        proba = np.zeros((adjusted.shape[0], N_CLASSES), dtype=np.float32)
        proba[:, classes] = sm.astype(np.float32)
        ret.append(proba)
    return tuple(ret)


# --------------------------------------------------------------------------- #
# SPLIT prep (MAIN process; touches the multi-GB bank ONCE) from fit (WORKER;
# receives only the small per-week payload). Passing ctx into workers would pickle
# the whole bank to every loky worker -> OOM. jumpstay avoids this the same way.
# --------------------------------------------------------------------------- #
def make_week_pack(kind, w, ctx):
    """MAIN process: build the small per-week payload (indexes the bank once)."""
    if kind == 'targeted':
        payload = rc.prep_targeted(ctx['panel'], w, ctx['bank_f'],
                                   ctx['bank_idx'], ctx['src_by_class'])
    else:
        payload = rc.prep_flat(ctx['panel'], w, ctx['src_emb'], ctx['src_lab'])
    _, Xb, yb, X_eval, y_eval, _ = payload
    return dict(kind=kind, w=w,
                Xb=Xb.astype(np.float32), yb=yb.astype(np.int64),
                Xe=X_eval.astype(np.float32), ye=y_eval.astype(np.int64))


def week_numbers(pack, bbse_Xval, bbse_yval, max_iter, bbse):
    """WORKER: fit head(s) + prior-corrected eval. Only small arrays crossed here."""
    kind, w = pack['kind'], pack['w']
    Xb, yb, X_eval, y_eval = pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    pi_t_oracle = _prior_from_counts(np.bincount(y_eval, minlength=N_CLASSES))
    pi_s_emp = _prior_from_counts(np.bincount(yb, minlength=N_CLASSES), eps=1e-6)

    out = {}
    clf_bal = fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    if kind == 'targeted':
        out['targeted_balanced'] = eval_with_prior(clf_bal, X_eval, y_eval)
        out['targeted_balanced_oracle'] = eval_with_prior(
            clf_bal, X_eval, y_eval, pi_t=pi_t_oracle)          # pi_s=uniform
        clf_none = fit_lr(Xb, yb, balanced=False, max_iter=max_iter)
        out['targeted_none'] = eval_with_prior(clf_none, X_eval, y_eval)
        out['targeted_none_oracle'] = eval_with_prior(
            clf_none, X_eval, y_eval, pi_t=pi_t_oracle, pi_s=pi_s_emp)
        if bbse:
            pi_t_bbse = bbse_target_prior(clf_none, bbse_Xval, bbse_yval,
                                          X_eval, clf_none.classes_)
            out['targeted_none_bbse'] = eval_with_prior(
                clf_none, X_eval, y_eval, pi_t=pi_t_bbse, pi_s=pi_s_emp)
    else:
        out['flat_balanced'] = eval_with_prior(clf_bal, X_eval, y_eval)
        out['flat_balanced_oracle'] = eval_with_prior(
            clf_bal, X_eval, y_eval, pi_t=pi_t_oracle)
    return w, out


ARMS = ['targeted_balanced', 'targeted_balanced_oracle', 'targeted_none',
        'targeted_none_oracle', 'targeted_none_bbse',
        'flat_balanced', 'flat_balanced_oracle']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='2-week smoke: weeks 42,48')
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--no_bbse', action='store_true')
    ap.add_argument('--out_json', default='results/critics/labelprior_repair.json')
    args = ap.parse_args()

    weeks = [42, 48] if args.quick else list(range(17, 53))
    print('[ctx] assembling bank + panel ...', flush=True)
    ctx = rc.build_context(quick=False)

    # BBSE validation set = ref-week rows NOT used as capped source (held-out-ish).
    src_emb, src_lab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7)
    valmask = np.zeros(len(src_lab), bool)
    for cc in np.unique(src_lab):
        ii = np.where(src_lab == cc)[0]
        take = ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]
        valmask[take] = True
    bbse_Xval = src_emb[valmask].astype(np.float32)
    bbse_yval = src_lab[valmask].astype(np.int64)
    bbse = not args.no_bbse

    t0 = time.time()
    # PREP in the main process (touches the bank once); only small packs go to workers.
    packs = ([make_week_pack('targeted', w, ctx) for w in weeks] +
             [make_week_pack('flat', w, ctx) for w in weeks])
    print(f'[prep] {len(packs)} week-packs in {time.time()-t0:.0f}s; fitting ...', flush=True)
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(week_numbers)(p, bbse_Xval, bbse_yval, args.head_max_iter, bbse)
        for p in packs)
    tgt = res[:len(weeks)]
    flt = res[len(weeks):]
    print(f'[fit] {len(weeks)} weeks x2 kinds in {time.time()-t0:.0f}s', flush=True)

    per_week = {a: {} for a in ARMS}
    for w, d in tgt + flt:
        for a, v in d.items():
            per_week[a][w] = v

    def fq(a):
        v = [per_week[a][w] for w in weeks if w >= FQ_START and w in per_week[a]]
        return float(np.mean(v)) if v else float('nan')

    def whole(a):
        v = [per_week[a][w] for w in weeks if w in per_week[a]]
        return float(np.mean(v)) if v else float('nan')

    summary = {a: dict(final_quarter=fq(a), whole=whole(a)) for a in ARMS
               if per_week[a]}

    # anchor gates (only meaningful on the full run)
    if not args.quick:
        rc.assert_anchor('medic_lr', summary['targeted_balanced']['final_quarter'])
        rc.assert_anchor('flat', summary['flat_balanced']['final_quarter'])

    out = dict(config=dict(inference_dir=INF_DIR, reference_week=REF_WEEK,
                           head_max_iter=args.head_max_iter, quick=args.quick,
                           bbse=bbse,
                           correction='logit_c += log pi_t(c) - log pi_s(c); '
                                      'pi_t=oracle(true eval prior) or BBSE; '
                                      'pi_s=uniform(balanced) or empirical(none)'),
               per_week={a: {str(w): per_week[a][w] for w in weeks if w in per_week[a]}
                         for a in ARMS if per_week[a]},
               summary=summary)
    outp = ROOT / args.out_json
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    print('\n==== FQ (41-52) all-180 macro-F1 ====')
    for a in ARMS:
        if a in summary:
            print(f"  {a:26s} FQ {summary[a]['final_quarter']:.4f}  "
                  f"whole {summary[a]['whole']:.4f}")
    print(f'\n[json] -> {args.out_json}')


if __name__ == '__main__':
    main()
