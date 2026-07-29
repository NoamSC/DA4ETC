#!/usr/bin/env python
"""simpleshot_perapp_recall_repro -- NEW-backbone (clipmask, week-16) reproduction
of the paper appendix claim "Why Per-Application Recall Misleads" (~main.tex 1066):
SimpleShot gains ~+0.18 recall on the REPAIRED application ALONE (a misleadingly
large per-app gain) even though it does worse than a linear refit on the JOINT
all-180 macro-F1.

The existing bake-off (scripts/scratch/repair_head_bakeoff_repro.py) measures the
JOINT metric only. This script reuses the SAME machinery -- identical targeted MEDIC
bank (rc.prep_targeted), identical PANEL flag schedule, identical held-out eval rows
-- and instead measures PER-APPLICATION recall on the repaired application(s) for
each head, so the +0.18-style per-app gain can be recomputed on the new backbone.

"Repaired application" (per week w): the classes in `repairable` from rc.eval_split,
i.e. flagged-now-at-w AND >=15 present rows this week (so they got K=10 held paid
shots). These are exactly the applications MEDIC repairs that week; only these get
new labeled support, so only these have a meaningful per-app recall gain to measure.

Heads / baselines compared on the SAME eval rows (buys held out):
  - simpleshot  : center by source-week mean + L2norm, nearest-class-mean (the paper's
                  prototype rule that tops per-app recall).
  - ncm         : plain Euclidean nearest-class-mean ("nearest-mean baseline" in the
                  paper text and the fig:bakeoff caption).
  - static      : the FROZEN source model's argmax (pred_labels) on the same eval rows
                  -- the "static model" the paper says SimpleShot beats per-app but
                  loses to jointly. This is the true PRE-repair prediction (no bank).

Per-app recall GAIN reported two ways:
  simpleshot - ncm      (prototype-with-centering vs nearest-mean baseline)
  simpleshot - static   (repaired head vs pre-repair frozen model)
Recall on the repaired class c = TP/(TP+FN) over that week's eval rows with true==c.
Aggregated as the mean over all (week, repaired-class) episodes, and restricted to
the final quarter (weeks 41-52) to match the joint FQ the bake-off reports.

Joint all-180 macro-F1 (from the existing bake-off) is echoed for context so the
"large per-app gain WHILE losing jointly" contrast is visible in one file.

RUN (CPU-only; ~few min; slurm cpu-killable if needed):
  export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
  export JR_REF_WEEK=16
  export JR_PANEL=$PWD/figs_repro/isolation_scores_cache.npz
  python scripts/scratch/simpleshot_perapp_recall_repro.py \
      --out_json results/critics_repro/simpleshot_perapp_recall_repro.json --n_jobs 16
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

_DEFAULT_DIR = 'results/inference/cesnet_mm_repro_w16_vanilla'
INF_DIR = os.environ.get('REPAIR_INF_DIR', str(ROOT / _DEFAULT_DIR))
os.environ.setdefault('REPAIR_INF_DIR', INF_DIR)
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
INF_DIR = os.environ['REPAIR_INF_DIR']

import joint_repair_allflagged as jr             # noqa: E402
import repair_core as rc                          # noqa: E402
from joblib import Parallel, delayed             # noqa: E402

REF_WEEK = rc.REF_WEEK
FQ_START = rc.FQ_START
N = rc.N_CLASSES
CLS = np.arange(N)

SRC_CENTER = None


def _recall(true, pred, c):
    """Per-class recall TP/(TP+FN); nan if class c absent from eval (TP+FN==0)."""
    tp = int(np.sum((pred == c) & (true == c)))
    fn = int(np.sum((pred != c) & (true == c)))
    denom = tp + fn
    return (tp / denom) if denom else float('nan'), denom


def _simpleshot_pred(Xb, yb, Xe, center):
    """center + L2norm, then Euclidean nearest-class-mean. Byte-identical geometry to
    repair_head_bakeoff_repro.worker's simpleshot arm."""
    Xb_s = Xb - center
    Xb_s = Xb_s / (np.linalg.norm(Xb_s, axis=1, keepdims=True) + 1e-8)
    Xe_s = Xe - center
    Xe_s = Xe_s / (np.linalg.norm(Xe_s, axis=1, keepdims=True) + 1e-8)
    means_s = np.full((N, Xb_s.shape[1]), np.nan)
    for cc in np.unique(yb):
        means_s[cc] = Xb_s[yb == cc].mean(0)
    vs = np.where(~np.isnan(means_s[:, 0]))[0]
    Ps = means_s[vs]
    pps = (Ps * Ps).sum(1)
    Ds = -2.0 * Xe_s @ Ps.T + pps[None, :]
    return vs[(-Ds).argmax(1)]


def _ncm_pred(Xb, yb, Xe):
    """Plain Euclidean nearest-class-mean. Byte-identical to the bake-off `ncm` arm."""
    means = np.full((N, Xb.shape[1]), np.nan)
    for cc in np.unique(yb):
        means[cc] = Xb[yb == cc].mean(0)
    vi = np.where(~np.isnan(means[:, 0]))[0]
    P = means[vi]
    pp = (P * P).sum(1)
    De = -2.0 * Xe @ P.T + pp[None, :]
    return vi[(-De).argmax(1)]


def worker(pack):
    w = pack['w']
    Xb, yb = pack['Xb'].astype(np.float64), pack['yb']
    Xe, ye = pack['Xe'].astype(np.float64), pack['ye']
    static_e = pack['static_e']            # frozen-model argmax on the SAME eval rows
    repaired = pack['repaired']            # class ids repaired this week
    center = pack['center']

    ss = _simpleshot_pred(Xb, yb, Xe, center)
    nc = _ncm_pred(Xb, yb, Xe)

    rows = []
    for c in repaired:
        r_ss, n_c = _recall(ye, ss, c)
        r_nc, _ = _recall(ye, nc, c)
        r_st, _ = _recall(ye, static_e, c)
        rows.append(dict(week=int(w), cls=int(c), n_eval=int(n_c),
                         recall_simpleshot=r_ss, recall_ncm=r_nc,
                         recall_static=r_st))
    return rows


def make_pack(w, ctx, static_by_week):
    payload = rc.prep_targeted(ctx['panel'], w, ctx['bank_f'],
                               ctx['bank_idx'], ctx['src_by_class'])
    _, Xb, yb, Xe, ye, _ = payload
    # Recover the repaired-class list + held mask exactly as prep_targeted did
    # (same eval_split call, same K/seed) so we know which eval rows survive and
    # which classes were repaired, and can align the frozen static prediction.
    _, lab_e, held, repairable, _ = rc.eval_split(ctx['panel'], w)
    em = ~held
    static_full = static_by_week[w]            # aligned to embedded rows of week w
    static_e = static_full[em]
    assert len(static_e) == len(ye), (w, len(static_e), len(ye))
    assert np.array_equal(lab_e[em], ye), w    # sanity: eval labels line up
    return dict(w=w, Xb=Xb.astype(np.float32), yb=yb.astype(np.int64),
                Xe=Xe.astype(np.float32), ye=ye.astype(np.int64),
                static_e=static_e.astype(np.int64),
                repaired=[int(c) for c in repairable],
                center=SRC_CENTER.astype(np.float64))


def load_static_pred(week):
    """Frozen source-model argmax on the embedded (10% eval) rows of `week`, aligned
    row-for-row with jr.load_week(week)'s label order (d['pred_labels'][emb_idx])."""
    f = os.path.join(INF_DIR, f'WEEK-2022-{week:02d}.npz')
    d = np.load(f)
    return d['pred_labels'][d['embedding_indices']].astype(np.int64)


def _fq_mean(rows, key):
    v = [r[key] for r in rows if r['week'] >= FQ_START and np.isfinite(r[key])]
    return float(np.mean(v)) if v else float('nan')


def _all_mean(rows, key):
    v = [r[key] for r in rows if np.isfinite(r[key])]
    return float(np.mean(v)) if v else float('nan')


def main():
    global SRC_CENTER
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--out_json',
                    default='results/critics_repro/simpleshot_perapp_recall_repro.json')
    args = ap.parse_args()

    weeks = [42, 48] if args.quick else list(range(17, 53))
    print('[ctx] assembling bank + panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    SRC_CENTER = ctx['src_emb'].mean(axis=0)

    static_by_week = {w: load_static_pred(w) for w in weeks}

    t0 = time.time()
    packs = [make_pack(w, ctx, static_by_week) for w in weeks]
    n_ep = sum(len(p['repaired']) for p in packs)
    print(f'[prep] {len(packs)} week-packs, {n_ep} repaired (week,class) episodes '
          f'in {time.time()-t0:.0f}s; scoring heads ...', flush=True)
    res = Parallel(n_jobs=args.n_jobs, backend='loky')(
        delayed(worker)(p) for p in packs)
    rows = [r for sub in res for r in sub]
    print(f'[fit] {len(rows)} episodes in {time.time()-t0:.0f}s', flush=True)

    # Per-episode gains
    for r in rows:
        r['gain_vs_ncm'] = (r['recall_simpleshot'] - r['recall_ncm']
                            if np.isfinite(r['recall_simpleshot'])
                            and np.isfinite(r['recall_ncm']) else float('nan'))
        r['gain_vs_static'] = (r['recall_simpleshot'] - r['recall_static']
                               if np.isfinite(r['recall_simpleshot'])
                               and np.isfinite(r['recall_static']) else float('nan'))

    summary = dict(
        n_episodes=len(rows),
        n_episodes_fq=sum(1 for r in rows if r['week'] >= FQ_START),
        mean_recall=dict(
            simpleshot=dict(all=_all_mean(rows, 'recall_simpleshot'),
                            fq=_fq_mean(rows, 'recall_simpleshot')),
            ncm=dict(all=_all_mean(rows, 'recall_ncm'),
                     fq=_fq_mean(rows, 'recall_ncm')),
            static=dict(all=_all_mean(rows, 'recall_static'),
                        fq=_fq_mean(rows, 'recall_static'))),
        mean_perapp_gain=dict(
            simpleshot_minus_ncm=dict(all=_all_mean(rows, 'gain_vs_ncm'),
                                      fq=_fq_mean(rows, 'gain_vs_ncm')),
            simpleshot_minus_static=dict(all=_all_mean(rows, 'gain_vs_static'),
                                         fq=_fq_mean(rows, 'gain_vs_static'))),
    )

    # Echo the JOINT all-180 macro-F1 from the existing bake-off for the contrast.
    joint = {}
    bo = ROOT / 'results/critics_repro/repair_head_bakeoff.json'
    if bo.exists():
        bj = json.load(open(bo))['summary']
        for h in ('simpleshot', 'ncm', 'lr_rlls'):
            if h in bj:
                joint[h] = dict(final_quarter=bj[h]['final_quarter'],
                                whole=bj[h]['whole'])

    verdict = (
        f"SimpleShot per-app recall on the repaired app: FQ mean {summary['mean_recall']['simpleshot']['fq']:.3f}. "
        f"Per-app GAIN vs nearest-mean(ncm) FQ {summary['mean_perapp_gain']['simpleshot_minus_ncm']['fq']:+.3f}, "
        f"vs static-frozen FQ {summary['mean_perapp_gain']['simpleshot_minus_static']['fq']:+.3f}. "
        f"JOINT all-180 macro-F1 (bake-off): simpleshot FQ "
        f"{joint.get('simpleshot', {}).get('final_quarter', float('nan')):.3f} vs "
        f"ncm FQ {joint.get('ncm', {}).get('final_quarter', float('nan')):.3f} vs "
        f"lr_rlls FQ {joint.get('lr_rlls', {}).get('final_quarter', float('nan')):.3f}.")

    out = dict(
        config=dict(inference_dir=INF_DIR, reference_week=REF_WEEK,
                    weeks=weeks, fq_start=FQ_START, K=rc.K, head_cap=rc.HEAD_CAP,
                    repaired_app_def=('per week: rc.eval_split repairable list = '
                                      'flagged-now AND >=15 present rows (got K=10 '
                                      'held paid shots). Only these are repaired.'),
                    baseline_def=('ncm = plain Euclidean nearest-class-mean on the '
                                  'SAME targeted MEDIC bank; static = frozen source '
                                  'model argmax (pred_labels) on the same eval rows.'),
                    metric='per-class recall TP/(TP+FN) on the repaired class, over '
                           'held-out eval rows; buys excluded; mean over episodes.',
                    protocol='mirrors repair_head_bakeoff_repro (same bank/panel/'
                             'eval); per-app recall instead of joint macro-F1.'),
        summary=summary,
        joint_macro_f1_from_bakeoff=joint,
        verdict=verdict,
        per_episode=rows)

    outp = ROOT / args.out_json
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    print('\n==== Per-application recall on the REPAIRED app (new backbone) ====')
    print(f'  episodes: {summary["n_episodes"]} total, '
          f'{summary["n_episodes_fq"]} in FQ (weeks {FQ_START}-52)')
    for h in ('simpleshot', 'ncm', 'static'):
        mr = summary['mean_recall'][h]
        print(f'  recall {h:10s}  all {mr["all"]:.3f}  FQ {mr["fq"]:.3f}')
    g1 = summary['mean_perapp_gain']['simpleshot_minus_ncm']
    g2 = summary['mean_perapp_gain']['simpleshot_minus_static']
    print(f'  GAIN simpleshot - ncm     all {g1["all"]:+.3f}  FQ {g1["fq"]:+.3f}')
    print(f'  GAIN simpleshot - static  all {g2["all"]:+.3f}  FQ {g2["fq"]:+.3f}')
    print(f'\n[verdict] {verdict}')
    print(f'[json] -> {args.out_json}')


if __name__ == '__main__':
    main()
