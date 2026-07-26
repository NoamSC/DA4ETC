#!/usr/bin/env python
"""
repair_head_bakeoff -- HEAD comparison now that the winning repair is a COLD LR
head + RLLS current-week label-prior correction. Confirm the fancier / open-set /
prototype heads still lose to the corrected linear head.  (Task #10)
====================================================================================

All heads run on the SAME targeted MEDIC bank (rc.prep_targeted): source cap 150/app
+ K=10 paid shots per previously-flagged (class,week) + current-week held shots. Same
flagged app-weeks (BBSE monitor PANEL), same held-out eval rows -> only the HEAD
differs. P2 protocol: all-180 macro-F1 (absent app -> 0), week-16 embedding 10%
subsample, buys excluded from eval, forward weeks 17..52, FQ = weeks 41..52, cold
per-week refit.

Memory lesson (repair-bakeoff-poaching): per-class recall is POACHING-BLIND ->
SimpleShot won per-class recall but FAILED joint validation (~= NCM). So EVERY head
is scored by the JOINT all-180 macro-F1 (jr.macro_f1_all), never per-class recall.

HEADS
  lr_rlls        LR (balanced) + RLLS current-week prior correction  [THE method; ~0.707-0.718]
  lr_uncorr      LR (balanced), no prior correction                  [~0.670 anchor]
  maha          tied shrinkage-covariance Mahalanobis nearest-centroid (rc.maha_predict, BUG-2 fixed)
  maha_rlls      maha + RLLS soft-prior bias on -distance score      (prototype-prior variant)
  ncm           Euclidean nearest-class-mean (osr_methods.ncm_argmin)
  ncm_rlls       ncm + RLLS soft-prior bias on -distance score
  simpleshot     center by source-week mean + L2-normalize, then NCM (joint_repair_simpleshot geometry)
  simpleshot_rlls simpleshot + RLLS soft-prior bias

RLLS prior: regularized BBSE (medic_prior_estimators.estimate_priors['rlls']),
unsupervised on the current eval week, estimated from a held-out source-week
confusion matrix + target prediction marginal (same estimator the shipped MEDIC
repair uses).  For the LR head we apply it exactly as labelprior_repair.eval_with_prior
(logit += log pi_t - log pi_s).  For the DISTANCE heads (maha/ncm/simpleshot) there is
no calibrated per-class probability, so we add the SAME log-prior offset to the
NEGATIVE distance score as a soft prior bias (documented caveat) -- if even that does
not lift them past LR+RLLS, the linear head's win is settled.

OSR / open-set head: the osr_methods Part-B open-set head reuses the SAME tied-Maha
centroids (maha_min_dist) as our `maha` arm for the closed-set decision (open-set only
adds a reject option, which is inert under the closed 180-way macro-F1 here). So `maha`
IS the readily-reusable open-set head's closed-set behaviour; a separate reject arm
would only lower macro-F1 by abstaining. Documented in the output notes.

OUTPUT: results/critics/repair_head_bakeoff.json + .md (heads ranked by FQ macro-F1).

RUN (CPU-only, slurm cpu-killable, NO gres)
  python scripts/analysis/repair_head_bakeoff.py            # full (weeks 17..52)
  python scripts/analysis/repair_head_bakeoff.py --quick    # 2-week smoke (42,48)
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

HEADS = ['lr_rlls', 'lr_uncorr', 'maha', 'maha_rlls', 'ncm', 'ncm_rlls',
         'simpleshot', 'simpleshot_rlls']

# SimpleShot centering vector: source-week (REF_WEEK) sample mean over ALL rows,
# computed ONCE in the main process (small D-vector, safe to ship to workers).
SRC_CENTER = None


def _tied_centroids(Xb, yb, shrink=rc.MAHA_SHRINK):
    """Per-class mean (every present class) + shared tied shrinkage precision, with
    the repair_core BUG-2 floor (a class with >=2 rows joins the covariance; every
    present class gets a centroid). Mirrors rc.maha_predict's fit."""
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
    """log pi_t(c) - log pi_s(c) as a length-N vector, 0 where a prior is missing.
    Used both as the LR logit adjust and as the distance-head soft-prior bias."""
    off = np.zeros(N)
    lt = np.log(np.clip(pi_t, 1e-12, None))
    ls = np.log(np.clip(pi_s, 1e-12, None))
    off = lt - ls
    off[~np.isfinite(off)] = 0.0
    return off


def worker(pack, Xval, yval, max_iter):
    """WORKER: only small arrays cross the loky boundary. Fits every head cold on the
    week's targeted bank and returns joint all-180 macro-F1 per head."""
    w = pack['w']
    Xb, yb = pack['Xb'].astype(np.float64), pack['yb']
    Xe, ye = pack['Xe'].astype(np.float64), pack['ye']
    Xv, yv = Xval.astype(np.float64), yval
    out = {}

    # ---- LR heads (RLLS prior + uncorrected) -------------------------------
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    out['lr_uncorr'] = LP.eval_with_prior(clf, Xe, ye)          # pi_s=uniform, no pi_t
    pis_emp = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit_rlls = PE.estimate_priors(clf, Xv, yv, Xe)['rlls']
    out['lr_rlls'] = LP.eval_with_prior(clf, Xe, ye, pi_t=pit_rlls, pi_s=pis_emp)

    # RLLS soft-prior offset for the distance heads (same pi_t; pi_s = empirical
    # bank prior over present classes -- the distance head's implicit "source").
    off = _prior_offset(pit_rlls, pis_emp, None)

    # ---- Mahalanobis (tied shrink cov NCM), plain + rlls -------------------
    means, prec, valid = _tied_centroids(Xb, yb)
    vi = np.where(valid)[0]
    # full distance matrix to valid classes, so we can add the prior bias. Plain
    # argmax reproduces osr_methods.maha_min_dist; +off gives the rlls variant.
    XP = Xe @ prec
    term_x = np.einsum('nd,nd->n', XP, Xe)
    MuP = means[vi] @ prec
    term_mu = np.einsum('vd,vd->v', MuP, means[vi])
    cross = XP @ means[vi].T
    D2 = term_x[:, None] - 2 * cross + term_mu[None, :]   # [n, |vi|] squared Maha dist
    score_m = -D2                                          # higher = closer
    out['maha'] = jr.macro_f1_all(ye, vi[score_m.argmax(1)], CLS)
    out['maha_rlls'] = jr.macro_f1_all(ye, vi[(score_m + off[vi][None, :]).argmax(1)], CLS)

    # ---- Euclidean NCM, plain + rlls --------------------------------------
    P = means[vi]
    pp = (P * P).sum(1)
    De = -2.0 * Xe @ P.T + pp[None, :]                     # squared euclid dist (up to +||x||^2)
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
    out['simpleshot_rlls'] = jr.macro_f1_all(
        ye, vs[(score_s + off[vs][None, :]).argmax(1)], CLS)

    return w, out


def make_pack(w, ctx):
    """MAIN process: build the small per-week payload (indexes the bank once)."""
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
    ap.add_argument('--out_json', default='results/critics/repair_head_bakeoff.json')
    args = ap.parse_args()

    weeks = [42, 48] if args.quick else list(range(17, 53))
    print('[ctx] assembling bank + panel ...', flush=True)
    ctx = rc.build_context(quick=False)

    # SimpleShot centering: source-week mean over the FULL ref-week embedding set.
    SRC_CENTER = ctx['src_emb'].mean(axis=0)

    # RLLS validation set = held-out ref-week rows (same construction as
    # medic_prior_estimators / labelprior_repair: 80/class, seed 7).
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

    # anchor gates (only meaningful on the full run)
    anchors_ok = {}
    if not args.quick:
        # lr_uncorr should reproduce the MEDIC LR anchor (0.670).
        try:
            rc.assert_anchor('medic_lr', summary['lr_uncorr']['final_quarter'])
            anchors_ok['lr_uncorr_vs_medic_lr_0.670'] = True
        except AssertionError as e:
            anchors_ok['lr_uncorr_vs_medic_lr_0.670'] = str(e)
        # lr_rlls should land in the shipped 0.707-0.718 band.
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
        "pi_s=empirical bank prior). Distance heads (maha/ncm/simpleshot) have no calibrated "
        "per-class probability, so RLLS is applied as an additive log-prior bias on the "
        "NEGATIVE distance score (soft-prior variant, documented caveat).",
        "OSR/open-set: the osr_methods Part-B open-set head reuses the SAME tied-Maha "
        "centroids (maha_min_dist) for its closed-set decision; open-set only adds a reject "
        "option, which is inert (can only lower macro-F1 by abstaining) under this closed "
        "180-way macro-F1. So the `maha` arm IS the open-set head's closed-set behaviour.",
        "Maha uses the repair_core BUG-2 floor (class with >=2 rows joins the shared "
        "covariance; every present class gets a centroid) so K=10-shot repaired classes "
        "are real competitors, not silently dropped.",
        "CAVEAT: simpleshot_rlls collapses (~0.17) because SimpleShot scores live on the "
        "unit hypersphere (cosine in [-1,1]) while the log-prior offset is O(log N)~large, "
        "so it dominates the score and routes to rare-prior classes -- the soft-prior "
        "trick is only sensible on unbounded (maha/euclid) distance scales, not on the "
        "L2-normalized cosine scale. It does not change the verdict (plain simpleshot "
        "already loses to LR+RLLS by a wide margin); reported as-is for transparency.",
    ]

    out = dict(
        config=dict(inference_dir=INF_DIR, reference_week=REF_WEEK,
                    head_max_iter=args.head_max_iter, quick=args.quick,
                    weeks=weeks, fq_start=FQ_START, K=rc.K, head_cap=rc.HEAD_CAP,
                    maha_shrink=rc.MAHA_SHRINK, maha_min_rows=rc.MAHA_MIN_ROWS,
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

    # ---- markdown ----
    md = ['# Repair-head bake-off: does any open-set/prototype head beat LR+RLLS?', '']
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
