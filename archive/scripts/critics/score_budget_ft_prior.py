#!/usr/bin/env python
"""
Four-arm prior-correction scoring on the budget-matched fine-tuned SOFTMAX.
===========================================================================

For each forward week 41-52, ALL arms operate on the SAME fine-tuned softmax
(results/critics/budget_matched_finetune_sm/WEEK-2022-<w>.npz) and are scored
with the canonical P2 macro-F1 (all-180, per-class F1 mean) on the SAME vanilla
embedding subsample used by medic_fullrlls_maintenance.frozen_curve/p2:

  (0) RAW            argmax(softmax)                                  [reference]
  (A) OUR-BBSE       logit' = log softmax + log pi_hat_bbse - log pi_source
  (A) OUR-RLLS       logit' = log softmax + log pi_hat_rlls - log pi_source
  (B) FROZEN-SOURCE  logit' = log softmax + log pi_week16   - log pi_source

pi_source = the fine-tune's IMPLICIT training prior. finetune_week trains with a
plain nn.CrossEntropyLoss + uniform-shuffle over the bank (NO class_weight, NO
weighted sampler), so pi_source = the EMPIRICAL bank class frequency at week w
(reconstructed from budget_matched_finetune.build_bank_rows labels; no GPU/data
load -- labels only). This mirrors labelprior_repair's pi_s=empirical ('none'
head) convention.

pi_hat_target (A) = classic hard-label BBSE / soft RLLS from the fine-tuned model
directly (no embeddings). A LABELED reference slice is needed for the confusion
matrix C. The fine-tuned model's week-16 softmax is not persisted, so we use a
held-out labeled slice of the CURRENT week (default 30% of the vanilla subsample
rows, seed=7) to estimate C = P(pred=k|true=j); q = argmax hist on the remaining
70%; pi_hat = clip(pinv(C^T) @ q, 0) normalized. The prior-corrected preds are
then scored ONLY on that remaining 70% eval slice (so C-fit rows are excluded
from eval, mirroring MEDIC's buys-excluded-from-eval discipline). RAW/FROZEN are
scored on the SAME eval slice for an apples-to-apples comparison.
  - BBSE : hard confusion matrix (labelprior_repair.bbse_target_prior style).
  - RLLS : regularized, soft confusion matrix (medic_prior_estimators 'rlls').

pi_week16 (B) = empirical week-16 label distribution (the deployed model's
original training prior), from the vanilla week-16 subsample true labels.

OUT:
  results/critics/budget_ft_prior_comparison.json  (per-week + FQ, all arms + verdict)
  results/critics/budget_matched_retrain_w16.json  (RAW FQ vs MEDIC/deployed/oracle)

RUN (CPU-only, slurm cpu-killable NO gres):
  python scripts/critics/score_budget_ft_prior.py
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
for _p in [ROOT, ROOT / 'scripts/analysis', ROOT / 'scripts/critics']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import budget_matched_finetune as B          # bank-label reconstruction

N = 180
REF_WEEK = 16
FQ_START = 41
SM_DIR = ROOT / 'results/critics/budget_matched_finetune_sm'
VAN_DIR = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
CFIT_FRAC = 0.30          # fraction of subsample used to fit the confusion matrix
CFIT_SEED = 7

# Anchors for the plain verdict (from the paper's canonical protocol).
ANCHORS = dict(medic_wide=0.727, medic_narrow=0.718, deployed=0.573, oracle=0.806)


# --------------------------------------------------------------------------- #
def p2(true, pred):
    """Canonical all-180 macro-F1 (medic_fullrlls_maintenance.p2)."""
    f1 = np.zeros(N)
    for cc in range(N):
        tm, pm = true == cc, pred == cc
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[cc] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def _prior_from_counts(counts, eps=1e-6):
    p = counts.astype(np.float64) + eps
    return p / p.sum()


def apply_prior(logsm, pi_t, pi_s):
    """logit' = log softmax + log pi_t - log pi_s (over all N classes), argmax."""
    adj = np.log(np.clip(pi_t, 1e-12, None)) - np.log(np.clip(pi_s, 1e-12, None))
    return np.argmax(logsm + adj[None, :], axis=1)


def bbse_hard_prior(sm_fit, y_fit, sm_q):
    """Classic hard-label BBSE over all N classes.
    C[k,j] = P(pred=k|true=j) on the labeled fit slice (column-normalized);
    q[k]   = argmax hist on the (unlabeled) q slice; pi_t = clip(pinv(C) q,0)*pi_s.
    pi_s here is the fit-slice source prior (empirical true-label freq)."""
    pred_fit = np.argmax(sm_fit, 1)
    C = np.zeros((N, N))
    for j_true, k_pred in zip(y_fit, pred_fit):
        C[k_pred, j_true] += 1
    col = C.sum(0, keepdims=True); col[col == 0] = 1.0
    C = C / col                                   # P(pred|true)
    q = np.bincount(np.argmax(sm_q, 1), minlength=N).astype(np.float64)
    q = q / max(q.sum(), 1)
    pv = _prior_from_counts(np.bincount(y_fit, minlength=N))   # source-val prior
    try:
        w = np.linalg.pinv(C, rcond=1e-2) @ q
    except np.linalg.LinAlgError:
        w = np.ones(N)
    pit = np.clip(w, 0, None) * pv
    if pit.sum() <= 0:
        pit = pv.copy()
    return pit / pit.sum()


def rlls_soft_prior(sm_fit, y_fit, sm_q):
    """Regularized soft-confusion BBSE (medic_prior_estimators 'rlls'), all N.
    Csoft[k,j] = E[p(pred=k|x)|true=j] over the fit slice; mu = mean soft pred on
    q slice; w = (C^T C + lam I)^-1 (C^T mu + lam 1); pi_t = clip(w,0)*pv."""
    present = np.unique(y_fit)
    idx = {int(c): i for i, c in enumerate(present)}
    K = len(present)
    vp = sm_fit[:, present]                        # [nf,K] soft, source-val
    tp = sm_q[:, present]                          # [nq,K] soft, target
    pv = np.zeros(K)
    for y in y_fit:
        pv[idx[int(y)]] += 1
    pv = pv / max(pv.sum(), 1)
    mu = tp.mean(0)
    Csoft = np.zeros((K, K))
    for j in range(K):
        m = (y_fit == present[j])
        if m.sum() > 0:
            Csoft[:, j] = vp[m].mean(0)
    lam = 0.01 * np.trace(Csoft.T @ Csoft) / K
    w = np.linalg.solve(Csoft.T @ Csoft + lam * np.eye(K),
                        Csoft.T @ mu + lam * np.ones(K))
    pit_k = np.clip(w, 0, None) * pv
    full = np.zeros(N)
    full[present] = pit_k
    s = full.sum()
    return full / s if s > 0 else _prior_from_counts(np.bincount(y_fit, minlength=N))


# --------------------------------------------------------------------------- #
def week16_prior(label_mapping):
    """Empirical week-16 label distribution from the vanilla subsample."""
    v = np.load(VAN_DIR / f'WEEK-2022-{REF_WEEK:02d}.npz')
    sub = v['embedding_indices']
    y16 = v['true_labels'][sub]
    return _prior_from_counts(np.bincount(y16, minlength=N))


def bank_source_prior(week, label_mapping):
    """pi_source = empirical bank class frequency at `week` (the fine-tune's
    implicit training prior; labels only, no data load)."""
    B.args_buy_mode = 'budget'
    _ds_cache, _specs, bank_labels = B.build_bank_rows(week, label_mapping)
    return _prior_from_counts(np.bincount(bank_labels[bank_labels >= 0],
                                          minlength=N))


def score_week(week, label_mapping, pi16):
    p = SM_DIR / f'WEEK-2022-{week:02d}.npz'
    vp = VAN_DIR / f'WEEK-2022-{week:02d}.npz'
    if not p.exists() or not vp.exists():
        return None
    v = np.load(vp); sub = v['embedding_indices']; t_v = v['true_labels']
    d = np.load(p)
    t = d['true_labels']; sm = d['softmax'].astype(np.float32)
    if not (len(t) == len(t_v) and np.array_equal(t, t_v)):
        raise RuntimeError(f"week {week}: true_labels mismatch vs vanilla; "
                           f"alignment broken")
    # subsample to the vanilla embedding subsample (the P2 convention)
    t = t[sub]; sm = sm[sub]

    # sanity: softmax rows sum to ~1
    rowsum = sm.sum(1)
    assert np.all(np.abs(rowsum - 1.0) < 5e-2), \
        f"week {week}: softmax rows not normalized (min {rowsum.min():.3f} " \
        f"max {rowsum.max():.3f})"

    logsm = np.log(np.clip(sm, 1e-12, None))
    pi_src = bank_source_prior(week, label_mapping)

    # split subsample into C-fit slice (labeled) and eval/q slice
    rng = np.random.default_rng(CFIT_SEED + week)
    n = len(t); perm = rng.permutation(n)
    n_fit = int(round(CFIT_FRAC * n))
    fit_idx, ev_idx = perm[:n_fit], perm[n_fit:]
    sm_fit, y_fit = sm[fit_idx], t[fit_idx]
    sm_ev, t_ev, logsm_ev = sm[ev_idx], t[ev_idx], logsm[ev_idx]

    pi_bbse = bbse_hard_prior(sm_fit, y_fit, sm_ev)
    pi_rlls = rlls_soft_prior(sm_fit, y_fit, sm_ev)

    # arms, all scored on the SAME eval slice
    raw = p2(t_ev, np.argmax(sm_ev, 1))
    our_bbse = p2(t_ev, apply_prior(logsm_ev, pi_bbse, pi_src))
    our_rlls = p2(t_ev, apply_prior(logsm_ev, pi_rlls, pi_src))
    frozen = p2(t_ev, apply_prior(logsm_ev, pi16, pi_src))

    # also RAW on the FULL subsample (plain verdict == frozen_curve convention)
    raw_full = p2(t, np.argmax(sm, 1))
    return dict(raw=raw, our_bbse=our_bbse, our_rlls=our_rlls, frozen=frozen,
                raw_full=raw_full, n_eval=len(ev_idx), n_fit=len(fit_idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', default='41-52')
    ap.add_argument('--out', default='results/critics/budget_ft_prior_comparison.json')
    ap.add_argument('--retrain_out',
                    default='results/critics/budget_matched_retrain_w16.json')
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.weeks.split('-'))
    weeks = list(range(lo, hi + 1))

    label_mapping, _ = B.load_label_mapping(B.DATASET_ROOT)
    pi16 = week16_prior(label_mapping)

    per = {}
    for w in weeks:
        r = score_week(w, label_mapping, pi16)
        if r is None:
            print(f"[week {w}] MISSING softmax npz, skipping", flush=True)
            continue
        per[w] = r
        print(f"[week {w}] RAW={r['raw']:.4f} OUR-BBSE={r['our_bbse']:.4f} "
              f"OUR-RLLS={r['our_rlls']:.4f} FROZEN={r['frozen']:.4f} "
              f"(raw_full={r['raw_full']:.4f}, n_eval={r['n_eval']})", flush=True)

    if not per:
        print("No weeks scored -- softmax npz not present yet.", flush=True)
        return

    fq = [w for w in weeks if w >= FQ_START and w in per]
    arms = ['raw', 'our_bbse', 'our_rlls', 'frozen']
    fq_mean = {a: float(np.mean([per[w][a] for w in fq])) for a in arms}
    fq_raw_full = float(np.mean([per[w]['raw_full'] for w in fq]))

    # ---- verdicts ---- #
    A_best = max(fq_mean['our_bbse'], fq_mean['our_rlls'])
    A_vs_B = A_best - fq_mean['frozen']
    A_vs_raw = A_best - fq_mean['raw']
    if A_best > fq_mean['frozen'] + 1e-3 and A_best > fq_mean['raw'] + 1e-3:
        verdict = ("OUR current-week estimate (A) beats BOTH the frozen source "
                   "prior (B) and RAW argmax -> MEDIC's label-shift estimation "
                   "helps even continuous training; the contribution is "
                   "training-method-agnostic.")
    elif A_best <= fq_mean['raw'] + 1e-3:
        verdict = ("OUR estimate (A) ~= RAW argmax -> full-net fine-tuning has "
                   "already absorbed the label shift; the post-hoc prior "
                   "correction adds nothing on top of continuous training.")
    else:
        verdict = ("OUR estimate (A) beats RAW but not the frozen source prior "
                   "(B) -> continuous training absorbs most label shift; the "
                   "current-week estimate is not a clear win over assuming the "
                   "source mix.")

    out = dict(
        config=dict(sm_dir=str(SM_DIR), van_dir=str(VAN_DIR),
                    ref_week=REF_WEEK, fq_start=FQ_START,
                    cfit_frac=CFIT_FRAC, cfit_seed=CFIT_SEED,
                    pi_source='empirical bank class frequency (plain CE + uniform '
                              'shuffle finetune -> training prior = bank freq)',
                    pi_frozen='empirical week-16 subsample label distribution',
                    correction='logit += log pi_t(c) - log pi_source(c); argmax; '
                               'scored P2 all-180 macro-F1 on held-out eval slice'),
        weeks=weeks, fq_weeks=fq,
        per_week={str(w): per[w] for w in per},
        final_quarter=dict(
            raw=fq_mean['raw'], our_bbse=fq_mean['our_bbse'],
            our_rlls=fq_mean['our_rlls'], frozen_source=fq_mean['frozen'],
            raw_full_subsample=fq_raw_full),
        anchors=ANCHORS,
        verdict=dict(A_best=A_best, A_minus_B=A_vs_B, A_minus_RAW=A_vs_raw,
                     text=verdict,
                     caveat=('OUR-BBSE/RLLS fit the confusion matrix C on a '
                             'held-out LABELED slice of the CURRENT week (30%, '
                             'seed=CFIT_SEED+week), i.e. C=P(pred|true) under the '
                             'target distribution -- a generous, label-using '
                             'estimate rather than a source-transported (week-16) '
                             'BBSE. So A<=RAW/A<=B is a STRONG negative (even a '
                             'label-informed prior does not help); A>B should be '
                             'read with this label-access advantage in mind. '
                             'FROZEN (B) uses week-16 with no such access.')))
    outp = ROOT / a.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    # ---- plain-verdict json (RAW FQ vs anchors) ---- #
    retrain = dict(
        arm='budget_matched_full_net_finetune_RAW_argmax',
        source_week=REF_WEEK, buy_mode='budget', fq_start=FQ_START,
        final_quarter_macro_f1=fq_raw_full,
        note='RAW argmax final-quarter macro-F1 on the vanilla subsample '
             '(P2 convention), from the SAME fine-tuned softmax used by the '
             'four-arm prior comparison; == the plain budget-matched retrain '
             'verdict.',
        per_week={str(w): per[w]['raw_full'] for w in per if w >= FQ_START},
        anchors=ANCHORS)
    routp = ROOT / a.retrain_out
    json.dump(retrain, open(routp, 'w'), indent=2)

    print('\n==== FQ (weeks %d-52) all-180 macro-F1 ====' % FQ_START)
    print(f"  RAW           {fq_mean['raw']:.4f}")
    print(f"  OUR-BBSE      {fq_mean['our_bbse']:.4f}")
    print(f"  OUR-RLLS      {fq_mean['our_rlls']:.4f}")
    print(f"  FROZEN-SOURCE {fq_mean['frozen']:.4f}")
    print(f"  RAW(full sub) {fq_raw_full:.4f}  [plain verdict]")
    print(f"\n  anchors: MEDIC-wide {ANCHORS['medic_wide']} / narrow "
          f"{ANCHORS['medic_narrow']} / deployed {ANCHORS['deployed']} / "
          f"oracle {ANCHORS['oracle']}")
    print(f"\n  A_best={A_best:.4f}  A-B={A_vs_B:+.4f}  A-RAW={A_vs_raw:+.4f}")
    print(f"  VERDICT: {verdict}")
    print(f"\n[json] -> {outp}\n[json] -> {routp}")


if __name__ == '__main__':
    main()
