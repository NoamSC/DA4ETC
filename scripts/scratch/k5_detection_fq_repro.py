#!/usr/bin/env python
"""Detection-table (tab:detection) final-quarter column at K=5. The column is the
FQ that each detector operating point produces at the deployed budget, repaired
with the BBSE prior on a BBSE panel count-matched to that operating point's flag
count (the tau=0.22 / 2522-flag row reproduces the shipped degraded-apps FQ).
Recomputes it at K=5 for every row so the whole table is K=5-consistent.

Flag counts per row are the RLLS@tau counts already in the paper table:
  tau=0.10 -> 3556, tau=0.15 -> 3079, tau=0.22 -> 2522, label-free(0.018) -> 4774.
Writes results/critics_k5/k5_detection_fq_repro.json. CPU-only; SLURM cpu-killable.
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

N=rc.N_CLASSES; FQ=rc.FQ_START; K=5; NJ=16; MAXIT=200
weeks=list(range(17,53)); eval_weeks=list(range(FQ,53))
ROWS={'0.10':3556,'0.15':3079,'0.22':2522,'label-free':4774}   # tau -> RLLS flag count

print('[ctx] building ...',flush=True); t0=time.time()
ctx=rc.build_context(quick=False); bbse=ctx['panel']
src,slab=ctx['src_emb'],ctx['src_lab']
rng=np.random.default_rng(7); vm=np.zeros(len(slab),bool)
for c in np.unique(slab):
    ii=np.where(slab==c)[0]; vm[ii[rng.choice(len(ii),min(80,len(ii)),replace=False)]]=True
Xval,yval=src[vm].astype(np.float32),slab[vm].astype(np.int64)
print(f'[ctx] ({time.time()-t0:.0f}s)',flush=True)

def m(cur): return float(np.mean([cur[w] for w in eval_weeks if w in cur]))
out={}
for tau,cnt in ROWS.items():
    t0=time.time()
    panel,nfl,thr=AB.build_bbse_countmatched_panel(bbse,cnt)
    bpk=[MF.pack_of(rc.prep_targeted(panel,w,ctx['bank_f'],ctx['bank_idx'],ctx['src_by_class'],K=K,seed=rc.SEL_SEED)) for w in weeks]
    fq=m(AB.run_parallel(AB.medic_worker_bbseprior,bpk,NJ,Xval,yval,MAXIT))
    out[tau]={'target_flags':cnt,'actual_flags':int(nfl),'thr':float(thr),'fq':fq}
    print(f'[tau={tau:>10} flags~{cnt}] actual={nfl} fq={fq:.4f} ({time.time()-t0:.0f}s)',flush=True)

json.dump({'K':K,'note':'tab:detection FQ column at K=5 (BBSE count-matched per row)','rows':out},
          open(ROOT/'results/critics_k5/k5_detection_fq_repro.json','w'),indent=2)
print('\nwrote results/critics_k5/k5_detection_fq_repro.json')
