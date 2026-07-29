#!/usr/bin/env python
"""MEDIC-wide budget curve for fig8, allocated PROPORTIONAL TO THE BBSE-ESTIMATED
current-week distribution (flat_bbse_pred), the shipped wide definition -- so the
fig8 wide line matches Table III (0.786) instead of the leftover uniform-random
sweep. Reuses the exact flat_bbse_repair machinery, swept over the same budget
grid as the old uniform wide. Updates the 'wide' key of
results/critics_repro/medic_k_crossover_bbse_repro.json (narrow key preserved).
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
import flat_bbse_repair as FB
import flat_perapp_repair as FP
import repair_core as rc

REF=rc.REF_WEEK; FQ=rc.FQ_START; N=rc.N_CLASSES
HEAD_CAP=rc.HEAD_CAP; SEL_SEED=rc.SEL_SEED; HEAD_SEED=rc.HEAD_SEED
NJ=16; MAXIT=rc.HEAD_MAX_ITER
BUDGETS=[50,100,150,250,400,550,700,850,1000,1300]   # same grid as uniform wide
weeks=list(range(17,53))

print('[cache] loading ...', flush=True)
allw=sorted(set([REF]+list(range(REF,53))))
cache=FP.build_cache(allw)
pred_by_week={w:FB.frozen_preds(w) for w in allw}
true_ref=cache[REF][1]; pred_ref=pred_by_week[REF]
pi_bbse={w:FB.bbse_prior(true_ref,pred_ref,pred_by_week[w]) for w in allw}
buy_fn=FB.make_bbse_buy(pi_bbse, True, pred_by_week)   # flat_bbse_pred (pred-selected)

lw=[]; fqs=[]
for B in BUDGETS:
    t0=time.time()
    prepped=[FP.prep(cache,w,buy_fn,B,HEAD_CAP,SEL_SEED,HEAD_SEED) for w in weeks]
    payloads=[pl for pl,_ in prepped]; nbuy={pl[0]:nb for pl,nb in prepped}
    from joblib import Parallel, delayed
    res=Parallel(n_jobs=NJ, backend='loky')(delayed(rc.fit_eval_lr)(pl, MAXIT) for pl in payloads)
    curve={w:v for w,v,_ in res}
    fq=float(np.mean([curve[w] for w in weeks if w>=FQ]))
    lwk=float(np.mean([nbuy[w] for w in weeks]))
    lw.append(lwk); fqs.append(fq)
    print(f'  B={B:5d} labels/wk={lwk:6.1f} FQ={fq:.4f} ({time.time()-t0:.0f}s)', flush=True)

p=ROOT/'results/critics_repro/medic_k_crossover_bbse_repro.json'
d=json.load(open(p))
d['wide']={'budget':BUDGETS,'labels_wk':lw,'fq_f1':fqs,'arm':'flat_bbse_pred (∝ BBSE-estimated dist)'}
json.dump(d, open(p,'w'), indent=2)
print('updated wide key in', p)
