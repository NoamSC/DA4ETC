#!/usr/bin/env python
"""BBSE narrow budget curve (K=1,2,5,10,25) at tau=0.22 for fig8, so the fig8
narrow line matches the shipped BBSE config (Table III K=2 = 0.735) instead of
the older RLLS medic_k_crossover. Writes results/critics_repro/medic_k_crossover_bbse_repro.json
with narrow K / labels_wk / fq_f1 (wide is unchanged, copied from medic_k_crossover.json).
"""
import os, sys, json, time
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v,'1')
import numpy as np
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
for p in ('','scripts/analysis','scripts/scratch'): sys.path.insert(0,str(ROOT/p) if p else str(ROOT))
os.environ.setdefault('REPAIR_INF_DIR',str(ROOT/'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK','16'); os.environ.setdefault('JR_PANEL',str(ROOT/'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE',str(ROOT/'figs_repro/estimator_variants_cache.npz'))
import warnings; warnings.filterwarnings('ignore')
import repair_core as rc, medic_fullrlls_maintenance as MF, tau0p22_K2_ablation_repro as AB

N=rc.N_CLASSES; FQ=rc.FQ_START; TAU=0.22
weeks=list(range(17,53)); ev=list(range(FQ,53)); fwd=list(range(rc.REF_WEEK+1,53)); NJ=16
def fq(c): return float(np.mean([c[w] for w in ev if w in c]))

ctx=rc.build_context(quick=False); bbse=ctx['panel']
rpanel,nr=AB.build_rlls_tau_panel(bbse,TAU); bp,nbm,bthr=AB.build_bbse_countmatched_panel(bbse,nr)
src,slab=ctx['src_emb'],ctx['src_lab']; rng=np.random.default_rng(7); vm=np.zeros(len(slab),bool)
for c in np.unique(slab):
    ii=np.where(slab==c)[0]; vm[ii[rng.choice(len(ii),min(80,len(ii)),replace=False)]]=True
Xv,yv=src[vm].astype(np.float32),slab[vm].astype(np.int64)

Ks=[1,2,5,10,25]; fqs=[]; lw=[]
for K in Ks:
    t0=time.time()
    pk=[MF.pack_of(rc.prep_targeted(bp,w,ctx['bank_f'],ctx['bank_idx'],ctx['src_by_class'],K=K,seed=rc.SEL_SEED)) for w in weeks]
    cur=AB.run_parallel(AB.medic_worker_bbseprior,pk,NJ,Xv,yv,200)
    perwk=AB.targeted_labels_per_week(bp,fwd,K); lwk=sum(perwk.values())/len(fwd)
    fqs.append(fq(cur)); lw.append(lwk)
    print(f'  K={K:>2} labels/wk={lwk:6.1f} FQ={fq(cur):.4f} ({time.time()-t0:.0f}s)',flush=True)

wide=json.load(open(ROOT/'results/critics_repro/medic_k_crossover.json'))['wide']
out={'narrow':{'K':Ks,'labels_wk':lw,'fq_f1':fqs},'wide':wide,
     'config':'BBSE both stages + accumulate, tau=0.22'}
json.dump(out,open(ROOT/'results/critics_repro/medic_k_crossover_bbse_repro.json','w'),indent=2)
print('wrote medic_k_crossover_bbse_repro.json')
