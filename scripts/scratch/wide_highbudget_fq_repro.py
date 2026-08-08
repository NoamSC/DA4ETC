#!/usr/bin/env python
"""Extend the MEDIC-wide curve to the RIGHT: compute final-quarter macro-F1 for
the high budgets that so far had apps-per-week but no FQ (1800..9000), using the
exact shipped flat_bbse_pred (propto-BBSE) machinery from wide_bbse_kcurve_repro.
Fills the fq field of the matching rows in wide_apps_per_budget_repro.json (and
appends any budget not already present). CPU-only; run via SLURM cpu-killable.
"""
import os, sys, json, time
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
os.environ['REPAIR_INF_DIR'] = os.environ.get('REPAIR_INF_DIR', str(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK', '16')
import numpy as np
from joblib import Parallel, delayed
import flat_bbse_repair as FB
import flat_perapp_repair as FP
import repair_core as rc

REF = rc.REF_WEEK; FQ = rc.FQ_START
HEAD_CAP = rc.HEAD_CAP; SEL_SEED = rc.SEL_SEED; HEAD_SEED = rc.HEAD_SEED
NJ = 16
# lbfgs needs many more iterations to CONVERGE on the large high-budget design
# matrices; the default 200 underfits (spurious FQ dip at B>=4000). Bump it.
MAXIT = int(os.environ.get('MEDIC_HEAD_MAXIT', '3000'))
BUDGETS = [1800, 2600, 4000, 6000, 9000]   # the apps-only high budgets, now with FQ
weeks = list(range(17, 53))
CR = ROOT / 'results/critics_repro'

print('[cache] loading ...', flush=True); t0 = time.time()
allw = sorted(set([REF] + list(range(REF, 53))))
cache = FP.build_cache(allw)
pred_by_week = {w: FB.frozen_preds(w) for w in allw}
true_ref = cache[REF][1]; pred_ref = pred_by_week[REF]
pi_bbse = {w: FB.bbse_prior(true_ref, pred_ref, pred_by_week[w]) for w in allw}
buy_fn = FB.make_bbse_buy(pi_bbse, True, pred_by_week)
print(f'[cache] {len(cache)} weeks in {time.time()-t0:.0f}s', flush=True)

fq_by_budget = {}
for B in BUDGETS:
    tb = time.time()
    prepped = [FP.prep(cache, w, buy_fn, B, HEAD_CAP, SEL_SEED, HEAD_SEED) for w in weeks]
    payloads = [pl for pl, _ in prepped]; nbuy = {pl[0]: nb for pl, nb in prepped}
    res = Parallel(n_jobs=NJ, backend='loky')(delayed(rc.fit_eval_lr)(pl, MAXIT) for pl in payloads)
    curve = {w: v for w, v, _ in res}
    fq = float(np.mean([curve[w] for w in weeks if w >= FQ]))
    lwk = float(np.mean([nbuy[w] for w in weeks]))
    fq_by_budget[B] = fq
    print(f'  B={B:5d} labels/wk={lwk:7.1f} FQ={fq:.4f} ({time.time()-tb:.0f}s)', flush=True)

# merge into wide_apps_per_budget_repro.json (fill fq for matching budgets)
p = CR / 'wide_apps_per_budget_repro.json'
d = json.load(open(p))
for r in d['rows']:
    if r['budget'] in fq_by_budget:
        r['fq'] = fq_by_budget[r['budget']]
json.dump(d, open(p, 'w'), indent=2)
print('updated', p)
print('FQ by budget:', {k: round(v, 4) for k, v in fq_by_budget.items()})
