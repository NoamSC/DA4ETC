#!/usr/bin/env python
"""
SCORE the BALANCED budget-matched fine-tune under three LEGITIMATE inference priors.
====================================================================================

Consumes results/critics/budget_matched_finetune_bal/WEEK-2022-<w>.npz (produced by
budget_matched_finetune_bal.py: balanced training => pi_source = UNIFORM). Each npz
holds, over the FULL eval week (same row order as the vanilla npz):
  true_labels, pred_labels, softmax (float16)
and over the WEEK-16 SOURCE test split (vanilla-subsampled): ref16_true, ref16_softmax.

For each week we score four arms by adjusting the balanced softmax and taking argmax:
    adjusted_logit = log softmax + log(pi_target) - log(pi_source),   pi_source = UNIFORM
  (1) UNIFORM     pi_target = uniform  -> raw argmax = HONEST plain continuous-train verdict
  (2) SOURCE      pi_target = week-16 SOURCE empirical label distribution
  (3) OUR-BBSE    pi_target = hard-label BBSE estimate of the CURRENT-week prior
  (4) OUR-RLLS    pi_target = RLLS estimate of the CURRENT-week prior
The TRUE current-week prior is NEVER used (no oracle arm here).

BBSE (mirrors labelprior_repair.bbse_target_prior / medic_prior_estimators):
  C[k,j] = P(pred=k | true=j) on the labeled week-16 ref (column-normalized),
  q[k]   = current-week argmax(softmax) histogram (unlabeled target),
  pi = clip(pinv(C^T) @ q, 0, None), renormalized.
RLLS (mirrors medic_prior_estimators.rlls): regularized solve
  w = solve(C^T C + lam I, C^T q + lam 1); pi = clip(w,0) * pi_src_ref, renormalized,
  with lam = 0.01 * trace(C^T C)/K and pi_src_ref = ref-week source prior.

SCORING: p2 (per-class F1 mean over 180, absent app -> 0) on the vanilla subsample
(results/inference_auditfix/week_16_vanilla_bs64 embedding_indices), byte-identical
to medic_fullrlls_maintenance.p2 / frozen_curve alignment.

OUT:
  results/critics/budget_ft_prior_comparison.json  (per-week + FQ, all four arms)
  results/critics/budget_matched_retrain_w16.json  (the UNIFORM arm = honest verdict)

RUN (CPU-only, slurm cpu-killable NO gres):
  python scripts/critics/score_budget_ft_priors.py --weeks 17-52
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))

import os as _os
BAL_DIR = ROOT / 'results/critics/budget_matched_finetune_bal'
VAN_DIR = ROOT / _os.environ.get('BMF_VAN_DIR', 'results/inference_auditfix/week_16_vanilla_bs64')
N = 180
REF_WEEK = 16
FQ_START = 41


# --------------------------------------------------------------------------- #
# scoring (identical to medic_fullrlls_maintenance.p2)
# --------------------------------------------------------------------------- #
def p2(true, pred):
    f1 = np.zeros(N)
    for cc in range(N):
        tm, pm = true == cc, pred == cc
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[cc] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


# --------------------------------------------------------------------------- #
# prior estimators on the balanced model's softmax
# --------------------------------------------------------------------------- #
def source_prior(label_mapping=None):
    """Empirical week-16 SOURCE label distribution over 180 classes, from the
    week-16 vanilla true_labels (full week). Renormalized (no smoothing needed;
    all present classes have mass)."""
    v = np.load(VAN_DIR / f'WEEK-2022-{REF_WEEK:02d}.npz')
    cnt = np.bincount(v['true_labels'].astype(int), minlength=N).astype(np.float64)
    return cnt / cnt.sum()


def confusion_from_ref(ref_true, ref_pred):
    """C[k,j] = P(pred=k | true=j) on the labeled week-16 ref (column-normalized),
    over all N classes. Columns with no true examples stay zero-normalized (col=1)."""
    C = np.zeros((N, N))
    for j, k in zip(ref_true, ref_pred):
        C[int(k), int(j)] += 1
    col = C.sum(0, keepdims=True)
    col[col == 0] = 1.0
    return C / col


def bbse_prior(C, q, pi_src):
    """Hard-label BBSE (mirrors labelprior_repair.bbse_target_prior /
    medic_prior_estimators). C is P(pred=k|true=j) (column=true). Solve C w = q for
    the importance weights w_j = pi_t(j)/pi_s(j), then pi_t = clip(w,0) * pi_s,
    renormalized. Restrict to classes present in the ref (nonzero column) for a
    well-conditioned pinv, embed back to N."""
    present = np.where(C.sum(0) > 0)[0]
    Ck = C[np.ix_(present, present)]
    qk = q[present]
    w = np.linalg.pinv(Ck, rcond=1e-2) @ qk
    pv = pi_src[present]; pv = pv / max(pv.sum(), 1e-12)
    pik = np.clip(w, 0, None) * pv
    pi = np.zeros(N); pi[present] = pik
    s = pi.sum()
    return pi / s if s > 0 else np.full(N, 1.0 / N)


def rlls_prior(C, q, pi_src):
    """Regularized BBSE (mirrors medic_prior_estimators.rlls). Restrict to the
    classes present in the ref confusion (nonzero column mass) to keep the solve
    well-conditioned, then embed back. w solves (C^T C + lam I) w = C^T q + lam 1;
    pi = clip(w,0) * pi_src(present), renormalized over all N."""
    present = np.where(C.sum(0) > 0)[0]
    K = len(present)
    Ck = C[np.ix_(present, present)]
    qk = q[present]
    lam = 0.01 * np.trace(Ck.T @ Ck) / max(K, 1)
    w = np.linalg.solve(Ck.T @ Ck + lam * np.eye(K),
                        Ck.T @ qk + lam * np.ones(K))
    pv = pi_src[present]
    pv = pv / max(pv.sum(), 1e-12)
    pik = np.clip(w, 0, None) * pv
    pi = np.zeros(N)
    pi[present] = pik
    s = pi.sum()
    return pi / s if s > 0 else np.full(N, 1.0 / N)


# --------------------------------------------------------------------------- #
# per-week: adjust softmax by prior, argmax, score on the vanilla subsample
# --------------------------------------------------------------------------- #
def adjusted_pred(softmax, pi_target, pi_source):
    """argmax over log softmax + log pi_target - log pi_source."""
    logs = np.log(np.clip(softmax.astype(np.float64), 1e-12, None))
    adj = np.log(np.clip(pi_target, 1e-12, None)) - np.log(np.clip(pi_source, 1e-12, None))
    return np.argmax(logs + adj[None, :], axis=1)


def score_week(w, pi_src):
    fp = BAL_DIR / f'WEEK-2022-{w:02d}.npz'
    if not fp.exists():
        return None
    d = np.load(fp)
    true_full = d['true_labels']
    sm = d['softmax'].astype(np.float64)             # full week, aligned to vanilla order

    # alignment to the vanilla subsample (byte-identical to frozen_curve)
    vp = VAN_DIR / f'WEEK-2022-{w:02d}.npz'
    v = np.load(vp); sub = v['embedding_indices']; t_v = v['true_labels']
    aligned = (len(true_full) == len(t_v) and np.array_equal(true_full, t_v))

    # priors
    pi_uniform = np.full(N, 1.0 / N)
    # current-week estimators from the ref-16 confusion + current argmax hist
    ref_true = d['ref16_true']; ref_sm = d['ref16_softmax'].astype(np.float64)
    ref_pred = np.argmax(ref_sm, axis=1)
    C = confusion_from_ref(ref_true, ref_pred)
    q_hard = np.argmax(sm, axis=1)
    q = np.bincount(q_hard, minlength=N).astype(np.float64)
    q = q / q.sum()
    pi_bbse = bbse_prior(C, q, pi_src)
    pi_rlls = rlls_prior(C, q, pi_src)

    arms = {}
    for name, pit in (('UNIFORM', pi_uniform), ('SOURCE', pi_src),
                      ('OUR_BBSE', pi_bbse), ('OUR_RLLS', pi_rlls)):
        pred_full = adjusted_pred(sm, pit, pi_uniform)   # pi_source = UNIFORM
        if aligned:
            t, pr = true_full[sub], pred_full[sub]
        else:
            t, pr = true_full, pred_full
        arms[name] = p2(t, pr)
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', default='17-52')
    ap.add_argument('--out', default='results/critics/budget_ft_prior_comparison.json')
    ap.add_argument('--out_uniform', default='results/critics/budget_matched_retrain_w16.json')
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.weeks.split('-')); weeks = list(range(lo, hi + 1))

    pi_src = source_prior()
    print(f'[cfg] weeks {lo}-{hi}; source prior nnz={int((pi_src>0).sum())}', flush=True)

    ARMS = ['UNIFORM', 'SOURCE', 'OUR_BBSE', 'OUR_RLLS']
    per_week = {a_: {} for a_ in ARMS}
    have = []
    for w in weeks:
        r = score_week(w, pi_src)
        if r is None:
            print(f'  week {w}: MISSING npz, skip', flush=True)
            continue
        have.append(w)
        for a_ in ARMS:
            per_week[a_][w] = r[a_]
        print(f'  week {w}: ' + '  '.join(f'{a_}={r[a_]:.4f}' for a_ in ARMS), flush=True)

    def fq(a_):
        v = [per_week[a_][w] for w in have if w >= FQ_START]
        return float(np.mean(v)) if v else float('nan')

    def whole(a_):
        v = [per_week[a_][w] for w in have]
        return float(np.mean(v)) if v else float('nan')

    fq_weeks = [w for w in have if w >= FQ_START]
    summary = {a_: dict(final_quarter=fq(a_), whole=whole(a_)) for a_ in ARMS}

    out = dict(
        training='class-balanced (WeightedRandomSampler ~ 1/count) => uniform train prior; NO current-week prior leak',
        pi_source='UNIFORM (model trained balanced)',
        correction='adjusted_logit = log softmax + log pi_target - log pi_source; argmax',
        estimators=dict(
            SOURCE='week-16 source empirical label distribution',
            OUR_BBSE='hard-label BBSE: pi=clip(pinv(C)@q); C=P(pred|true) on week-16 ref, q=current-week argmax hist',
            OUR_RLLS='regularized BBSE on present classes; lam=0.01*tr(C^T C)/K'),
        reference_week=REF_WEEK, fq_start=FQ_START,
        weeks=have, fq_weeks=fq_weeks,
        per_week={a_: {str(w): per_week[a_][w] for w in have} for a_ in ARMS},
        summary=summary)
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    # UNIFORM arm alone = the honest plain continuous-training verdict
    uni = dict(
        arm='UNIFORM (raw argmax of balanced fine-tuned model = honest plain '
            'continuous-training verdict; no prior knowledge, no leak)',
        training=out['training'], reference_week=REF_WEEK, fq_start=FQ_START,
        weeks=have, fq_weeks=fq_weeks,
        per_week={str(w): per_week['UNIFORM'][w] for w in have},
        final_quarter=summary['UNIFORM']['final_quarter'],
        whole=summary['UNIFORM']['whole'])
    outp2 = ROOT / a.out_uniform
    json.dump(uni, open(outp2, 'w'), indent=2)

    print('\n==== FQ (>= %d) macro-F1 — balanced budget-FT, three legit priors ====' % FQ_START)
    for a_ in ARMS:
        print(f"  {a_:10s} FQ {summary[a_]['final_quarter']:.4f}  "
              f"whole {summary[a_]['whole']:.4f}")
    print('  refs: MEDIC-wide 0.727 | MEDIC-narrow 0.718 | deployed 0.573 | oracle 0.806')
    print(f'[json] -> {a.out}')
    print(f'[json] -> {a.out_uniform}')


if __name__ == '__main__':
    main()
