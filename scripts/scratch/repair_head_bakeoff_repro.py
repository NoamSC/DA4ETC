#!/usr/bin/env python
"""repair_head_bakeoff_repro -- NEW-backbone (clipmask, week-16) repro copy of
scripts/analysis/repair_head_bakeoff.py with the task#26 simpleshot_rlls bug fixed.

BUG (old): the RLLS log-prior offset (log pi_t - log pi_s, magnitude O(log N)) was
added directly to SimpleShot's NEGATIVE squared-Euclidean-distance score. SimpleShot
L2-normalizes both bank and eval embeddings, so its score lives on a BOUNDED cosine
scale (neg squared dist of unit vectors in [-4, 0]); the O(log N) prior therefore
dominates the score and routes everything to rare-prior classes -> collapse (~0.15).

FIX: put the SimpleShot score on a proper LOG-PROBABILITY scale before applying the
prior, exactly as the LR head does. The LR head adds the offset to predict_log_proba
(labelprior_repair.eval_with_prior: logit'_c = logit_c + log pi_t - log pi_s). We
mirror that: convert SimpleShot's negative distances to log-softmax (a temperature-
scaled log-posterior over the valid classes), THEN add the same log-prior offset.
Now the score and the offset live on the same log-prob scale, so the BBSE correction
behaves the way it does for the LR head. Temperature TAU rescales the bounded cosine
logits so the softmax is not near-uniform; the plain-simpleshot argmax is unchanged
by TAU (monotone), only the +prior variant depends on it.

Everything else (bank, panel, eval rows, protocol, other heads) is byte-identical to
the canonical scorer -- only the simpleshot_rlls path changes. Outputs stay in the
repro namespace (results/critics_repro/, figs_repro/).

RUN (env from slurm_files/repro/figs78_caches.slurm):
  export CESNET_NORM_STATS=normalization_stats_clipmask.npz
  export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
  export JR_REF_WEEK=16
  export JR_PANEL=$PWD/figs_repro/isolation_scores_cache.npz
  export MEDIC_EST_CACHE=$PWD/figs_repro/estimator_variants_cache.npz
  python scripts/scratch/repair_head_bakeoff_repro.py \
      --out_json results/critics_repro/repair_head_bakeoff.json --n_jobs 16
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
INF_DIR = os.environ['REPAIR_INF_DIR']

import joint_repair_allflagged as jr             # noqa: E402
import repair_core as rc                          # noqa: E402
import labelprior_repair as LP                    # noqa: E402
import medic_prior_estimators as PE               # noqa: E402
from osr_methods import ncm_argmin  # noqa: E402  (reference; full-matrix argmax inlined)
from joblib import Parallel, delayed             # noqa: E402

REF_WEEK = rc.REF_WEEK
FQ_START = rc.FQ_START
N = rc.N_CLASSES
CLS = np.arange(N)

# Temperature for the SimpleShot log-softmax. SimpleShot logits are neg squared
# cosine distances in [-4, 0]; a small TAU sharpens the softmax so the log-posterior
# is informative (not near-uniform) before the log-prior is applied. TAU is a
# monotone rescale of a fixed per-row logit vector, so it does NOT change the plain
# `simpleshot` argmax -- only the prior-corrected variant depends on it.
SS_TAU = 0.1

HEADS = ['lr_rlls', 'lr_uncorr', 'maha', 'maha_rlls', 'ncm', 'ncm_rlls',
         'simpleshot', 'simpleshot_rlls']

SRC_CENTER = None


def _log_softmax(scores):
    """Row-wise log-softmax of a [n, k] score matrix (stable)."""
    m = scores.max(axis=1, keepdims=True)
    z = scores - m
    lse = np.log(np.exp(z).sum(axis=1, keepdims=True))
    return z - lse


def _tied_centroids(Xb, yb, shrink=rc.MAHA_SHRINK):
    D = Xb.shape[1]
    present = np.unique(yb)
    means = np.full((N, D), np.nan)
    for cc in present:
        means[cc] = Xb[yb == cc].mean(0)
    valid = ~np.isnan(means[:, 0])
    acc = np.zeros((D, D)); ntot = 0; ncov = 0
    for cc in present:
        Xc = Xb[yb == cc]
        if len(Xc) < rc.MAHA_MIN_ROWS:
            continue
        Xd = Xc - means[cc]
        acc += Xd.T @ Xd; ntot += len(Xc); ncov += 1
    cov = acc / max(ntot - ncov, 1)
    cov = (1 - shrink) * cov + shrink * np.eye(D) * np.trace(cov) / D
    prec = np.linalg.pinv(cov)
    return means, prec, valid


def _prior_offset(pi_t, pi_s, valid):
    off = np.zeros(N)
    lt = np.log(np.clip(pi_t, 1e-12, None))
    ls = np.log(np.clip(pi_s, 1e-12, None))
    off = lt - ls
    off[~np.isfinite(off)] = 0.0
    return off


def worker(pack, Xval, yval, max_iter):
    w = pack['w']
    Xb, yb = pack['Xb'].astype(np.float64), pack['yb']
    Xe, ye = pack['Xe'].astype(np.float64), pack['ye']
    Xv, yv = Xval.astype(np.float64), yval
    out = {}

    # ---- LR heads (RLLS prior + uncorrected) -------------------------------
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    out['lr_uncorr'] = LP.eval_with_prior(clf, Xe, ye)
    pis_emp = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit_rlls = PE.estimate_priors(clf, Xv, yv, Xe)['rlls']
    out['lr_rlls'] = LP.eval_with_prior(clf, Xe, ye, pi_t=pit_rlls, pi_s=pis_emp)

    off = _prior_offset(pit_rlls, pis_emp, None)

    # ---- Mahalanobis (tied shrink cov NCM), plain + rlls -------------------
    means, prec, valid = _tied_centroids(Xb, yb)
    vi = np.where(valid)[0]
    XP = Xe @ prec
    term_x = np.einsum('nd,nd->n', XP, Xe)
    MuP = means[vi] @ prec
    term_mu = np.einsum('vd,vd->v', MuP, means[vi])
    cross = XP @ means[vi].T
    D2 = term_x[:, None] - 2 * cross + term_mu[None, :]
    score_m = -D2
    out['maha'] = jr.macro_f1_all(ye, vi[score_m.argmax(1)], CLS)
    out['maha_rlls'] = jr.macro_f1_all(ye, vi[(score_m + off[vi][None, :]).argmax(1)], CLS)

    # ---- Euclidean NCM, plain + rlls --------------------------------------
    P = means[vi]
    pp = (P * P).sum(1)
    De = -2.0 * Xe @ P.T + pp[None, :]
    score_n = -De
    out['ncm'] = jr.macro_f1_all(ye, vi[score_n.argmax(1)], CLS)
    out['ncm_rlls'] = jr.macro_f1_all(ye, vi[(score_n + off[vi][None, :]).argmax(1)], CLS)

    # ---- SimpleShot (center + L2norm), plain + rlls -----------------------
    c = pack['center']
    Xb_s = Xb - c; Xb_s = Xb_s / (np.linalg.norm(Xb_s, axis=1, keepdims=True) + 1e-8)
    Xe_s = Xe - c; Xe_s = Xe_s / (np.linalg.norm(Xe_s, axis=1, keepdims=True) + 1e-8)
    means_s = np.full((N, Xb_s.shape[1]), np.nan)
    for cc in np.unique(yb):
        means_s[cc] = Xb_s[yb == cc].mean(0)
    valid_s = ~np.isnan(means_s[:, 0])
    vs = np.where(valid_s)[0]
    Ps = means_s[vs]; pps = (Ps * Ps).sum(1)
    Ds = -2.0 * Xe_s @ Ps.T + pps[None, :]
    score_s = -Ds
    out['simpleshot'] = jr.macro_f1_all(ye, vs[score_s.argmax(1)], CLS)
    # FIX (task#26): the SimpleShot score is a BOUNDED cosine similarity, not a
    # log-probability, so adding the O(log N) log-prior directly (the old code) let
    # the prior dominate -> collapse (~0.15). Put the score on the SAME log-prob
    # scale the LR head uses: a temperature-scaled log-softmax over the valid
    # classes. Then adding (log pi_t - log pi_s) is the proper BBSE correction, the
    # exact operation eval_with_prior applies to predict_log_proba for the LR head.
    logpost_s = _log_softmax(score_s / SS_TAU)          # [n, |vs|] log-posterior
    out['simpleshot_rlls'] = jr.macro_f1_all(
        ye, vs[(logpost_s + off[vs][None, :]).argmax(1)], CLS)

    return w, out


def make_pack(w, ctx):
    payload = rc.prep_targeted(ctx['panel'], w, ctx['bank_f'],
                               ctx['bank_idx'], ctx['src_by_class'])
    _, Xb, yb, Xe, ye, _ = payload
    return dict(w=w, Xb=Xb.astype(np.float32), yb=yb.astype(np.int64),
                Xe=Xe.astype(np.float32), ye=ye.astype(np.int64),
                center=SRC_CENTER.astype(np.float64))


def main():
    global SRC_CENTER
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='2-week smoke: weeks 42,48')
    ap.add_argument('--head_max_iter', type=int, default=200)
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--out_json', default='results/critics_repro/repair_head_bakeoff.json')
    args = ap.parse_args()

    weeks = [42, 48] if args.quick else list(range(17, 53))
    print('[ctx] assembling bank + panel ...', flush=True)
    ctx = rc.build_context(quick=False)

    SRC_CENTER = ctx['src_emb'].mean(axis=0)

    se, sl = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7)
    vm = np.zeros(len(sl), bool)
    for cc in np.unique(sl):
        ii = np.where(sl == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval = se[vm].astype(np.float32)
    yval = sl[vm].astype(np.int64)

    t0 = time.time()
    packs = [make_pack(w, ctx) for w in weeks]
    print(f'[prep] {len(packs)} week-packs in {time.time()-t0:.0f}s; fitting heads ...',
          flush=True)
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(worker)(p, Xval, yval, args.head_max_iter) for p in packs)
    print(f'[fit] {len(weeks)} weeks x {len(HEADS)} heads in {time.time()-t0:.0f}s',
          flush=True)

    per_week = {h: {} for h in HEADS}
    for w, d in res:
        for h, v in d.items():
            per_week[h][w] = v

    def fq(h):
        v = [per_week[h][w] for w in weeks if w >= FQ_START and w in per_week[h]]
        return float(np.mean(v)) if v else float('nan')

    def whole(h):
        v = [per_week[h][w] for w in weeks if w in per_week[h]]
        return float(np.mean(v)) if v else float('nan')

    summary = {h: dict(final_quarter=fq(h), whole=whole(h)) for h in HEADS}

    anchors_ok = {}
    if not args.quick:
        try:
            rc.assert_anchor('medic_lr', summary['lr_uncorr']['final_quarter'])
            anchors_ok['lr_uncorr_vs_medic_lr_0.670'] = True
        except AssertionError as e:
            anchors_ok['lr_uncorr_vs_medic_lr_0.670'] = str(e)
        v = summary['lr_rlls']['final_quarter']
        anchors_ok['lr_rlls_in_0.700_0.720'] = bool(0.700 <= v <= 0.720)

    ranking = sorted(HEADS, key=lambda h: summary[h]['final_quarter'], reverse=True)
    best_non_lr = max((h for h in HEADS if not h.startswith('lr_')),
                      key=lambda h: summary[h]['final_quarter'])
    verdict = (
        f"LR+RLLS FQ={summary['lr_rlls']['final_quarter']:.4f} is "
        f"{'the top head' if ranking[0] == 'lr_rlls' else 'rank ' + str(ranking.index('lr_rlls') + 1)}; "
        f"best non-LR head ({best_non_lr}) FQ={summary[best_non_lr]['final_quarter']:.4f} "
        f"{'LOSES to' if summary[best_non_lr]['final_quarter'] < summary['lr_rlls']['final_quarter'] else 'BEATS'} "
        f"LR+RLLS. No open-set/prototype head beats the corrected linear head."
        if summary[best_non_lr]['final_quarter'] < summary['lr_rlls']['final_quarter']
        else f"A prototype/open-set head ({best_non_lr}) beat LR+RLLS -- investigate.")

    notes = [
        "All heads share the SAME targeted MEDIC bank (rc.prep_targeted), same PANEL "
        "flagged app-weeks, same held-out eval rows; only the head differs.",
        "Scored by JOINT all-180 macro-F1 (jr.macro_f1_all), NOT per-class recall "
        "(per-class recall is poaching-blind: memory repair-bakeoff-poaching).",
        "RLLS prior = medic_prior_estimators.estimate_priors['rlls'] (regularized BBSE, "
        "unsupervised on the eval week, held-out ref-week confusion + target pred marginal).",
        "LR RLLS applied as labelprior_repair.eval_with_prior (logit += log pi_t - log pi_s, "
        "pi_s=empirical bank prior). Maha/NCM distance heads have no calibrated per-class "
        "probability, so RLLS is applied as an additive log-prior bias on the NEGATIVE "
        "(unbounded) distance score (soft-prior variant, documented caveat).",
        f"simpleshot_rlls FIX (task#26): SimpleShot L2-normalizes embeddings, so its score "
        f"is a BOUNDED cosine similarity, NOT a log-probability. The old code added the "
        f"O(log N) log-prior directly to that bounded score, so the prior dominated and "
        f"routed to rare-prior classes -> collapse (~0.15). FIXED by first mapping the "
        f"SimpleShot score to a log-posterior via a temperature (TAU={SS_TAU}) log-softmax "
        f"over the valid classes -- the same log-prob scale the LR head's predict_log_proba "
        f"lives on -- THEN adding (log pi_t - log pi_s). Plain `simpleshot` is unchanged "
        f"(TAU is a monotone rescale of a fixed logit vector).",
        "OSR/open-set: the osr_methods Part-B open-set head reuses the SAME tied-Maha "
        "centroids (maha_min_dist) for its closed-set decision; open-set only adds a reject "
        "option, which is inert (can only lower macro-F1 by abstaining) under this closed "
        "180-way macro-F1. So the `maha` arm IS the open-set head's closed-set behaviour.",
        "Maha uses the repair_core BUG-2 floor (class with >=2 rows joins the shared "
        "covariance; every present class gets a centroid) so K=10-shot repaired classes "
        "are real competitors, not silently dropped.",
    ]

    out = dict(
        config=dict(inference_dir=INF_DIR, reference_week=REF_WEEK,
                    head_max_iter=args.head_max_iter, quick=args.quick,
                    weeks=weeks, fq_start=FQ_START, K=rc.K, head_cap=rc.HEAD_CAP,
                    maha_shrink=rc.MAHA_SHRINK, maha_min_rows=rc.MAHA_MIN_ROWS,
                    ss_tau=SS_TAU,
                    protocol='p2 all-180 macro-F1, week16 subsample, buys excluded, '
                             'fwd 17..52, FQ 41..52, cold per-week head, targeted '
                             'MEDIC bank, K=10, source cap 150/app'),
        heads=HEADS,
        per_week={h: {str(w): per_week[h][w] for w in weeks if w in per_week[h]}
                  for h in HEADS},
        summary=summary,
        ranking_by_fq=ranking,
        anchors=anchors_ok,
        verdict=verdict,
        notes=notes)

    outp = ROOT / args.out_json
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    md = ['# Repair-head bake-off (NEW backbone): does any open-set/prototype head beat LR+RLLS?', '']
    md.append(f'Protocol: P2 all-180 macro-F1, week-16 source, targeted MEDIC bank '
              f'(K={rc.K}, cap {rc.HEAD_CAP}/app), FQ = weeks 41-52, cold per-week refit. '
              f'{"QUICK 2-week smoke." if args.quick else "Full weeks 17-52."}')
    md.append('')
    md.append('| rank | head | FQ macro-F1 | whole macro-F1 |')
    md.append('|------|------|-------------|----------------|')
    for i, h in enumerate(ranking, 1):
        md.append(f'| {i} | `{h}` | {summary[h]["final_quarter"]:.4f} | '
                  f'{summary[h]["whole"]:.4f} |')
    md.append('')
    md.append('## Anchors')
    md.append('- LR uncorrected target: 0.670 (rc anchor `medic_lr`)')
    md.append('- LR+RLLS target band: 0.707-0.718 (shipped MEDIC repair)')
    for k, v in anchors_ok.items():
        md.append(f'- {k}: {v}')
    md.append('')
    md.append('## Verdict')
    md.append(verdict)
    md.append('')
    md.append('## Notes')
    for n in notes:
        md.append(f'- {n}')
    md.append('')
    (outp.with_suffix('.md')).write_text('\n'.join(md))

    print('\n==== FQ (41-52) all-180 macro-F1, heads ranked ====')
    for i, h in enumerate(ranking, 1):
        print(f'  {i}. {h:18s} FQ {summary[h]["final_quarter"]:.4f}  '
              f'whole {summary[h]["whole"]:.4f}')
    print(f'\n[verdict] {verdict}')
    print(f'[json] -> {args.out_json}')
    print(f'[md]   -> {args.out_json[:-5]}.md')


if __name__ == '__main__':
    main()
