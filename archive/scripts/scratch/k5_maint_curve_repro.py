#!/usr/bin/env python
"""Per-week degraded-apps curve at K=5 (shipped BBSE both-stages) for the
maintenance figure fig:maint. Same arm as the gate / Table III (bpanel BBSE
count-matched + medic_worker_bbseprior), K=5. Emits {week: macro-F1 all-180}
in the same shape as k2_config_decision_repro.json['per_week']['BBSE+accum'].
Writes results/critics_k5/k5_maint_curve_repro.json.
"""
import os, sys, json, time
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v,'1')
import numpy as np
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts/analysis')); sys.path.insert(0, str(ROOT/'scripts/scratch'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT/'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK','16')
os.environ.setdefault('JR_PANEL', str(ROOT/'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT/'figs_repro/estimator_variants_cache.npz'))
import warnings; warnings.filterwarnings('ignore')
import repair_core as rc
import tau0p22_K2_ablation_repro as AB

TAU=0.22; K=5; NJ=16; MAXIT=200
weeks=list(range(17,53)); eval_weeks=list(range(rc.FQ_START,53))
print('[ctx]',flush=True); t0=time.time()
ctx=rc.build_context(quick=False); bbse=ctx['panel']
rpanel,nrlls=AB.build_rlls_tau_panel(bbse,TAU)
bpanel,nbm,bthr=AB.build_bbse_countmatched_panel(bbse,nrlls)
src,slab=ctx['src_emb'],ctx['src_lab']
rng=np.random.default_rng(7); vm=np.zeros(len(slab),bool)
for c in np.unique(slab):
    ii=np.where(slab==c)[0]; vm[ii[rng.choice(len(ii),min(80,len(ii)),replace=False)]]=True
Xval,yval=src[vm].astype(np.float32),slab[vm].astype(np.int64)
import medic_fullrlls_maintenance as MF
bpk=[MF.pack_of(rc.prep_targeted(bpanel,w,ctx['bank_f'],ctx['bank_idx'],ctx['src_by_class'],K=K,seed=rc.SEL_SEED)) for w in weeks]
cur=AB.run_parallel(AB.medic_worker_bbseprior,bpk,NJ,Xval,yval,MAXIT)
per_week={str(w): float(cur[w]) for w in weeks if w in cur}
fq=float(np.mean([cur[w] for w in eval_weeks if w in cur]))
json.dump({'K':K,'tau':TAU,'fq':fq,'per_week':per_week},
          open(ROOT/'results/critics_k5/k5_maint_curve_repro.json','w'),indent=2)
print(f'FQ(41-52)={fq:.4f}  weeks={len(per_week)}  ({time.time()-t0:.0f}s)',flush=True)
print('wrote results/critics_k5/k5_maint_curve_repro.json')
