#!/usr/bin/env python
"""Detection-table FQ column at the shipped config (BBSE both stages, accumulate,
K=2) for each threshold tau. tau is on the RLLS residual (defines flags/recall);
BBSE detection is count-matched to those flags; FQ uses the BBSE prior. Writes
results/critics_repro/k2_bbse_tausweep_repro.json.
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
import medic_fullrlls_maintenance as MF
import tau0p22_K2_ablation_repro as AB

N=rc.N_CLASSES; FQ=rc.FQ_START; K=2
weeks=list(range(17,53)); eval_weeks=list(range(FQ,53)); NJ=16; MAXIT=200
def fq(cur): return float(np.mean([cur[w] for w in eval_weeks if w in cur]))

ctx=rc.build_context(quick=False); bbse=ctx['panel']
src,slab=ctx['src_emb'],ctx['src_lab']
rng=np.random.default_rng(7); vm=np.zeros(len(slab),bool)
for c in np.unique(slab):
    ii=np.where(slab==c)[0]; vm[ii[rng.choice(len(ii),min(80,len(ii)),replace=False)]]=True
Xval,yval=src[vm].astype(np.float32),slab[vm].astype(np.int64)

res={}
for tau in [0.05,0.10,0.15,0.22]:
    t0=time.time()
    rpanel,nrlls=AB.build_rlls_tau_panel(bbse,tau)
    bpanel,nbm,bthr=AB.build_bbse_countmatched_panel(bbse,nrlls)
    packs=[MF.pack_of(rc.prep_targeted(bpanel,w,ctx['bank_f'],ctx['bank_idx'],ctx['src_by_class'],K=K,seed=rc.SEL_SEED)) for w in weeks]
    cur=AB.run_parallel(AB.medic_worker_bbseprior,packs,NJ,Xval,yval,MAXIT)
    res[str(tau)]={'fq':fq(cur),'n_flags_rlls':int(nrlls)}
    print(f'  tau={tau}: FQ={fq(cur):.4f} flags={nrlls} ({time.time()-t0:.0f}s)',flush=True)
json.dump({'K':K,'config':'BBSE both stages + accumulate','per_tau':res},
          open(ROOT/'results/critics_repro/k2_bbse_tausweep_repro.json','w'),indent=2)
print('done')
