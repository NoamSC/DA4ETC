#!/usr/bin/env python
"""MEDIC-wide (∝ BBSE-estimated current distribution = flat_bbse_pred) for the
WEEK-1 reference regime, so appendixE (Fig 8) plots the SAME wide definition as
Table III / fig5 instead of the uniform-random 'flat'. Reuses flat_bbse_repair.py
over w1's forward weeks. Writes results/critics_repro/w1_wide_bbse_repro.json.
"""
import os, sys, json, time
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v,'1')
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
for p in ('','scripts/analysis','scripts/scratch'): sys.path.insert(0,str(ROOT/p) if p else str(ROOT))
# W1 env MUST be set before importing the repair modules
os.environ['REPAIR_INF_DIR'] = str(ROOT / 'results/inference_repro/week_1_vanilla')
os.environ['JR_REF_WEEK'] = '1'
os.environ.setdefault('JR_PANEL', str(ROOT/'figs_repro/isolation_w1/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT/'figs_repro/isolation_w1/estimator_variants_cache.npz'))
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import flat_bbse_repair as FB
import flat_perapp_repair as FP
import repair_core as rc

N = rc.N_CLASSES; REF = rc.REF_WEEK  # =1 from env
weeks = list(range(REF+1, 53))       # forward weeks 2..52
allw = sorted(set([REF] + list(range(REF, 53))))
print(f'[cfg] REF={REF} INF_DIR={FB.INF_DIR}', flush=True)
cache = FP.build_cache(allw)
pred_by_week = {w: FB.frozen_preds(w) for w in allw}
true_ref = cache[REF][1]; pred_ref = pred_by_week[REF]
pi_bbse = {w: FB.bbse_prior(true_ref, pred_ref, pred_by_week[w]) for w in allw}

t0 = time.time()
buyf = FB.make_bbse_buy(pi_bbse, True, pred_by_week)     # ∝ BBSE-estimated dist, pred-selected
curve, fqv, who = FB.run_arm('flat_bbse_pred', weeks, cache, buyf, 14, rc.HEAD_MAX_ITER)
print(f'[flat_bbse_pred w1] FQ={fqv:.4f} whole={who:.4f} ({time.time()-t0:.0f}s)', flush=True)
out = {'arm': 'flat_bbse_pred (∝ BBSE-estimated dist)', 'reference_week': REF,
       'fq': fqv, 'whole': who, 'per_week': {str(w): curve[w] for w in weeks}}
json.dump(out, open(ROOT/'results/critics_repro/w1_wide_bbse_repro.json','w'), indent=2)
print('wrote w1_wide_bbse_repro.json')
