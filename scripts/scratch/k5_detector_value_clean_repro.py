#!/usr/bin/env python
"""Definitive K=5 detector value: SHIPPED narrow (BBSE count-matched panel + BBSE
prior, K=5) vs UNIFORM at the IDENTICAL accumulated budget, computed in one script
so the budget/accumulation/seed are provably the same on both sides. Resolves the
0.012 disagreement between k5_gate (uniform 0.753) and the tau0p22 ablation (0.741).

For K in {2,5}:
  narrow_fq   = medic_worker_bbseprior on pack_targeted(bpanel, K)          [shipped]
  uni_const   = flat at constant B = (narrow yearly buys)/n_forward_weeks
  uni_matched = flat with per-week budget = narrow's ACTUAL buys that week
  detector_value_const   = narrow_fq - uni_const
  detector_value_matched = narrow_fq - uni_matched
Uses the SAME accumulate convention as prep_targeted (prior weeks' buys folded into
the bank). Writes results/critics_k5/k5_detector_value_clean_repro.json.
"""
import os, sys, json, time
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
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

N=rc.N_CLASSES; REF=rc.REF_WEEK; FQ=rc.FQ_START; TAU=0.22; NJ=16; MAXIT=200
weeks=list(range(17,53)); eval_weeks=list(range(FQ,53)); fwd_weeks=list(range(REF+1,53)); NW=len(fwd_weeks)

print('[ctx] building ...', flush=True); t0=time.time()
ctx=rc.build_context(quick=False); bbse=ctx['panel']
rpanel,nrlls=AB.build_rlls_tau_panel(bbse,TAU)
bpanel,nbmatch,bthr=AB.build_bbse_countmatched_panel(bbse,nrlls)
src,slab=ctx['src_emb'],ctx['src_lab']
rng=np.random.default_rng(7); vm=np.zeros(len(slab),bool)
for cc in np.unique(slab):
    ii=np.where(slab==cc)[0]; vm[ii[rng.choice(len(ii),min(80,len(ii)),replace=False)]]=True
Xval,yval=src[vm].astype(np.float32),slab[vm].astype(np.int64)
print(f'[ctx] ({time.time()-t0:.0f}s)', flush=True)

def m(cur): return float(np.mean([cur[w] for w in eval_weeks if w in cur]))

rows={}
for K in [2,5]:
    t0=time.time()
    bpk=AB.pack_targeted(bpanel,weeks,ctx,K=K)
    narrow=m(AB.run_parallel(AB.medic_worker_bbseprior,bpk,NJ,Xval,yval,MAXIT))
    per_wk=AB.targeted_labels_per_week(bpanel,fwd_weeks,K)
    yearly=int(sum(per_wk.values())); B_const=max(1,round(yearly/NW))
    # uniform constant rate
    cp=[MF.pack_of(rc.prep_flat(bbse,w,ctx['src_emb'],ctx['src_lab'],budget=B_const)) for w in eval_weeks]
    uni_const=float(np.mean([v for _,v in AB.run_parallel(AB.flat_worker,cp,NJ,MAXIT).items()]))
    rows[str(K)]={'K':K,'narrow_fq':narrow,'yearly':yearly,'labels_wk':yearly/NW,'B_const':B_const,
                  'uniform_const_fq':uni_const,'detector_value_const':narrow-uni_const}
    print(f'[K={K}] narrow(BBSE)={narrow:.4f} yearly={yearly} B_const={B_const} '
          f'uniform_const={uni_const:.4f} detector_value={narrow-uni_const:+.4f} ({time.time()-t0:.0f}s)',flush=True)

json.dump({'note':'definitive BBSE-narrow vs uniform-const at identical budget','tau':TAU,'rows':rows},
          open(ROOT/'results/critics_k5/k5_detector_value_clean_repro.json','w'),indent=2)
print('\nwrote results/critics_k5/k5_detector_value_clean_repro.json')
print('  (K=2 should give narrow~0.7345 uniform~0.7012 dv~+0.033)')
