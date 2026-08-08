#!/usr/bin/env python
"""MEDIC-wide as a family of K-per-app lines (user request for the apps-updated
figure). Instead of the shipped propto-BBSE *budget* sweep, allocate a FIXED K
labels to each of the top-N apps ranked by BBSE-estimated mass, and sweep N.
One line per K in {1,2,5,10}; x = apps updated/week, y = final-quarter macro-F1.

This mirrors MEDIC-narrow (K labels per app) EXCEPT the apps are chosen by BBSE
rank rather than by the drift detector -- so the two families are directly
comparable on the same axes. Labels are selected by PREDICTED class (by_pred),
identical to the shipped wide (flat_bbse_pred). Accumulates prior weeks' buys and
holds the current-week buy out of eval, exactly like flat_perapp_repair.prep.

CPU-only; run via SLURM cpu-killable, sharded by K (--k-index -> part file).
Writes results/critics_repro/wide_kranked_parts/k_XX.json (aggregate separately).
"""
import os, sys, json, time, argparse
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

REF = rc.REF_WEEK; FQ = rc.FQ_START; N = rc.N_CLASSES
HEAD_CAP = rc.HEAD_CAP; SEL_SEED = rc.SEL_SEED; HEAD_SEED = rc.HEAD_SEED
NJ = 16; MAXIT = rc.HEAD_MAX_ITER          # 200 -- matches the shipped wide budget curve
K_LIST = [1, 2, 5, 10]
N_LIST = [5, 10, 20, 40, 60, 90, 120, 150, 180]
weeks = list(range(17, 53))
CR = ROOT / 'results/critics_repro'
PARTS = CR / 'wide_kranked_parts'

_ap = argparse.ArgumentParser()
_ap.add_argument('--k-index', type=int, default=None, help='SLURM array: run only K_LIST[i]')
_args = _ap.parse_args()

print('[cache] loading ...', flush=True); t0 = time.time()
allw = sorted(set([REF] + list(range(REF, 53))))
cache = FP.build_cache(allw)
pred_by_week = {w: FB.frozen_preds(w) for w in allw}
true_ref = cache[REF][1]; pred_ref = pred_by_week[REF]
pi_bbse = {w: FB.bbse_prior(true_ref, pred_ref, pred_by_week[w]) for w in allw}
print(f'[cache] {len(cache)} weeks in {time.time()-t0:.0f}s', flush=True)


def make_topN_K_buy(K, Ntop):
    """K predicted-as-c labels for each of the top-Ntop present classes by BBSE mass."""
    def buy(cache, u, budget, sel_seed):        # budget arg unused (kept for FP.prep API)
        e_u, l_u = cache[u]
        rng = np.random.default_rng(sel_seed * 100000 + u + 700)
        present = np.bincount(l_u, minlength=N) > 0
        pi = pi_bbse[u].astype(float).copy(); pi[~present] = -1.0
        top = [c for c in np.argsort(pi)[::-1][:Ntop] if present[c] and pi[c] > 0]
        pred = pred_by_week[u]; picks = []
        for c in top:
            ci = np.where(pred == c)[0]
            if len(ci) == 0:
                continue
            take = min(K, len(ci))
            picks.append(ci[rng.choice(len(ci), take, replace=False)])
        return np.concatenate(picks) if picks else np.empty(0, int)
    return buy


def apps_per_week(buy_fn):
    return float(np.mean([len(np.unique(cache[w][1][buy_fn(cache, w, 0, SEL_SEED)]))
                          for w in weeks]))


def run_one(K, Ntop):
    tb = time.time()
    buy_fn = make_topN_K_buy(K, Ntop)
    appw = apps_per_week(buy_fn)
    prepped = [FP.prep(cache, w, buy_fn, 0, HEAD_CAP, SEL_SEED, HEAD_SEED) for w in weeks]
    payloads = [pl for pl, _ in prepped]; nbuy = {pl[0]: nb for pl, nb in prepped}
    res = Parallel(n_jobs=NJ, backend='loky')(delayed(rc.fit_eval_lr)(pl, MAXIT) for pl in payloads)
    curve = {w: v for w, v, _ in res}
    fq = float(np.mean([curve[w] for w in weeks if w >= FQ]))
    lwk = float(np.mean([nbuy[w] for w in weeks]))
    row = {'K': K, 'N': Ntop, 'apps_per_week': appw, 'fq': fq, 'labels_wk': lwk}
    print(f'  K={K:2d} N={Ntop:3d} apps/wk={appw:5.1f} labels/wk={lwk:6.1f} '
          f'FQ={fq:.4f} ({time.time()-tb:.0f}s)', flush=True)
    return row


def run_K(K):
    return [run_one(K, Ntop) for Ntop in N_LIST]


if _args.k_index is not None:
    K = K_LIST[_args.k_index]
    rows = run_K(K)
    PARTS.mkdir(parents=True, exist_ok=True)
    json.dump({'K': K, 'rows': rows}, open(PARTS / f'k_{_args.k_index:02d}.json', 'w'), indent=2)
    print(f'wrote {PARTS}/k_{_args.k_index:02d}.json')
else:
    out = {'note': 'MEDIC-wide K-per-app on top-N BBSE-ranked apps; one line per K',
           'K_list': K_LIST, 'N_list': N_LIST,
           'lines': {str(K): run_K(K) for K in K_LIST}}
    json.dump(out, open(CR / 'wide_kranked_sweep_repro.json', 'w'), indent=2)
    print('wrote results/critics_repro/wide_kranked_sweep_repro.json')
