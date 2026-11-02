#!/usr/bin/env python
"""Reproduce, on the NEW multimodal CESNET backbone (week-16 source), the two
MEDIC-wide ALLOCATION-ABLATION rows that are NaN in Table IV (tab:ablation):

  (1) "distribution held fixed at the reference week"  -> flat_src / flat_src_pred
      (buys allocated proportional to the REF-week (week 16) true label dist,
       frozen for every forward week -- no current-week estimate)
  (2) "equal weight per application"                   -> flat_perapp
      (uniform per-app allocation at the same total budget -- no prior at all)

Anchor (deployable MEDIC-wide, buys proportional to the BBSE ESTIMATE of the
current-week distribution) = flat_bbse_pred (pred-selected), must reproduce the
new-backbone FQ 0.727 (old-backbone flat_bbse_pred = 0.7269).

Reuses the EXACT machinery of scripts/analysis/flat_bbse_repair.py (which itself
reuses flat_perapp_repair.py + repair_core.py). Only the env (new-backbone
inference dir) and the OUTPUT PATH (results/critics_repro/) differ.

RUN (CPU-only; slurm cpu-killable, NO --gres):
  export CESNET_NORM_STATS=normalization_stats_clipmask.npz
  export REPAIR_INF_DIR=results/inference/cesnet_mm_repro_w16_vanilla
  export JR_REF_WEEK=16
  export JR_PANEL=$PWD/figs_repro/isolation_scores_cache.npz
  export MEDIC_EST_CACHE=$PWD/figs_repro/estimator_variants_cache.npz
  export RETRAIN_DIR=results/inference_repro/weekly_retrain_diagonal
  python scripts/scratch/wide_allocation_ablation_repro.py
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

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

# --- NEW-BACKBONE env MUST be set before importing the repair modules --------
os.environ['REPAIR_INF_DIR'] = os.environ.get(
    'REPAIR_INF_DIR', str(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK', '16')

import numpy as np                                   # noqa: E402
import flat_bbse_repair as FB                        # noqa: E402  (the machinery)
import flat_perapp_repair as FP                      # noqa: E402
import repair_core as rc                             # noqa: E402

REF_WEEK = rc.REF_WEEK
FQ_START = rc.FQ_START
N = rc.N_CLASSES
BUDGET = rc.BUDGET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--head_max_iter', type=int, default=rc.HEAD_MAX_ITER)
    args = ap.parse_args()
    weeks = [30, 36, 42, 48] if args.quick else list(range(17, 53))

    print(f'[cfg] REF={REF_WEEK} INF_DIR={FB.INF_DIR}', flush=True)
    print('[cache] loading weeks + frozen preds ...', flush=True)
    allw = sorted(set([REF_WEEK] + list(range(REF_WEEK, 53))))
    cache = FP.build_cache(allw)
    print(f'[cache] dim={cache[REF_WEEK][0].shape[1]}', flush=True)
    pred_by_week = {w: FB.frozen_preds(w) for w in allw}
    true_ref = cache[REF_WEEK][1]
    pred_ref = pred_by_week[REF_WEEK]

    # BBSE estimate of each forward week's true label distribution (current-week).
    pi_bbse = {w: FB.bbse_prior(true_ref, pred_ref, pred_by_week[w]) for w in allw}
    # Reference-week true distribution FROZEN for every week (stale source prior).
    pi_src = np.bincount(true_ref, minlength=N).astype(float)
    pi_src /= pi_src.sum()
    pi_src_by_week = {w: pi_src for w in allw}

    arms = [
        # anchor: deployable MEDIC-wide, buys prop. to BBSE ESTIMATE of current dist
        ('flat_bbse_pred', FB.make_bbse_buy(pi_bbse, True, pred_by_week)),
        ('flat_bbse',      FB.make_bbse_buy(pi_bbse, False, pred_by_week)),
        # variant 1: distribution held fixed at the reference week
        ('flat_src_pred',  FB.make_bbse_buy(pi_src_by_week, True, pred_by_week)),
        ('flat_src',       FB.make_bbse_buy(pi_src_by_week, False, pred_by_week)),
        # variant 2: equal weight per application (uniform per-app, no prior)
        ('flat_perapp',    FP._perapp_buy),
    ]

    out_arms = {}
    for name, bf in arms:
        curve, fqv, who = FB.run_arm(name, weeks, cache, bf, args.n_jobs,
                                     args.head_max_iter)
        out_arms[name] = {'fq': fqv, 'whole': who,
                          'per_week': {str(w): curve[w] for w in weeks}}

    anchor = out_arms['flat_bbse_pred']['fq']
    v1 = out_arms['flat_src_pred']['fq']       # matched selection mode to anchor
    v2 = out_arms['flat_perapp']['fq']

    out = {
        'protocol': ('P2 all-180 macro-F1, NEW multimodal CESNET backbone '
                     '(clip+mask, cosine LR), W16 source, FQ weeks 41-52; '
                     'reuses flat_bbse_repair.py machinery'),
        'backbone': 'multimodal_cesnet (repro)',
        'inference_dir': FB.INF_DIR,
        'retrain_dir': os.environ.get('RETRAIN_DIR',
                                      'results/inference_repro/weekly_retrain_diagonal'),
        'norm_stats': os.environ.get('CESNET_NORM_STATS'),
        'reference_week': int(REF_WEEK),
        'budget': BUDGET,
        'fq_start': FQ_START,
        'weeks': weeks,
        'quick': args.quick,
        'anchor': {
            'name': 'MEDIC-wide (deployable, buys prop. BBSE-estimated current dist)',
            'arm': 'flat_bbse_pred',
            'fq': anchor,
            'expected_old_backbone': 0.7269,
            'expected_new_backbone': 0.727,
        },
        'variants': {
            'distribution_held_fixed_at_reference_week': {
                'arm': 'flat_src_pred',
                'fq': v1,
                'delta_vs_medic_wide': round(v1 - anchor, 4),
                'old_backbone_fq': 0.721,
                'old_backbone_delta': -0.006,
            },
            'equal_weight_per_application': {
                'arm': 'flat_perapp',
                'fq': v2,
                'delta_vs_medic_wide': round(v2 - anchor, 4),
                'old_backbone_fq': 0.666,
                'old_backbone_delta': -0.061,
            },
        },
        'all_arms': out_arms,
    }
    op = ROOT / 'results/critics_repro/wide_allocation_ablation_repro.json'
    op.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(op, 'w'), indent=2)

    print('\n==== NEW-BACKBONE FQ (weeks 41-52, all-180 macro-F1) ====')
    print(f'  anchor  MEDIC-wide (buys prop. BBSE est.)  flat_bbse_pred  FQ={anchor:.4f}'
          f'  (expect ~0.727)')
    print(f'          flat_bbse (true-selected)                          FQ='
          f'{out_arms["flat_bbse"]["fq"]:.4f}')
    print(f'  var1    dist held fixed at ref week         flat_src_pred   FQ={v1:.4f}'
          f'  d={v1-anchor:+.4f}  (old -0.006)')
    print(f'          flat_src (true-selected)                           FQ='
          f'{out_arms["flat_src"]["fq"]:.4f}')
    print(f'  var2    equal weight per application        flat_perapp     FQ={v2:.4f}'
          f'  d={v2-anchor:+.4f}  (old -0.061)')
    print(f'[json] -> {op}', flush=True)


if __name__ == '__main__':
    main()
