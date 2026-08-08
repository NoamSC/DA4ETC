#!/usr/bin/env python
"""Compute MEDIC-wide apps-updated-per-week as a function of BUDGET, to turn the
wide operating point into a CURVE parallel to the narrow threshold sweep.

For each budget in the shipped wide sweep (medic_k_crossover_bbse_repro.json) plus
a few larger budgets, replay the per-week propto-BBSE buy (NO LR refit) and count
the mean number of distinct true apps it touches. FQ for the shipped budgets comes
from the crossover JSON; larger budgets get apps only (to show wide approaching --
but never reaching -- all ~180 apps, because propto-BBSE never funds the smallest-
mass apps). Writes results/critics_repro/wide_apps_per_budget_repro.json.
"""
import os, sys, json, time
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK', '16')
import numpy as np
import flat_bbse_repair as FB
import flat_perapp_repair as FP
import repair_core as rc

CR = ROOT / 'results/critics_repro'
REF = rc.REF_WEEK
WEEKS = list(range(17, 53))

print('[cache] loading weeks ...', flush=True); t0 = time.time()
allw = sorted(set([REF] + list(range(REF, 53))))
cache = FP.build_cache(allw)
pred_by_week = {w: FB.frozen_preds(w) for w in allw}
pi_bbse = {w: FB.bbse_prior(cache[REF][1], pred_by_week[REF], pred_by_week[w]) for w in allw}
buy_fn = FB.make_bbse_buy(pi_bbse, True, pred_by_week)
print(f'[cache] {len(cache)} weeks in {time.time()-t0:.0f}s', flush=True)

def apps_per_week_wide(B):
    return float(np.mean([len(np.unique(cache[w][1][buy_fn(cache, w, B, rc.SEL_SEED)]))
                          for w in WEEKS]))

ALL_APPS = float(np.mean([len(np.unique(cache[w][1])) for w in WEEKS]))
print(f'all-apps (mean distinct present/wk) = {ALL_APPS:.1f}', flush=True)

# shipped wide sweep (budget -> FQ) from the crossover JSON
cx = json.load(open(CR / 'medic_k_crossover_bbse_repro.json'))['wide']
budgets = list(cx['budget']); fqs = list(cx['fq_f1'])
# larger budgets: apps-only, to show wide asymptoting BELOW all-apps
extra = [1800, 2600, 4000, 6000, 9000]

rows = []
for B, fqv in zip(budgets, fqs):
    a = apps_per_week_wide(B)
    rows.append({'budget': B, 'apps_per_week': a, 'fq': fqv})
    print(f'  B={B:>5} apps/wk={a:6.1f} FQ={fqv:.4f}', flush=True)
for B in extra:
    a = apps_per_week_wide(B)
    rows.append({'budget': B, 'apps_per_week': a, 'fq': None})
    print(f'  B={B:>5} apps/wk={a:6.1f} FQ=  (apps only)', flush=True)

out = {'arm': cx['arm'], 'all_apps': ALL_APPS,
       'note': 'propto-BBSE buy; apps/wk = mean distinct true apps touched (weeks 17-52)',
       'rows': rows}
json.dump(out, open(CR / 'wide_apps_per_budget_repro.json', 'w'), indent=2)
print('\nwrote results/critics_repro/wide_apps_per_budget_repro.json')
