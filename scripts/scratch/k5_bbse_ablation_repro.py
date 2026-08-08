#!/usr/bin/env python
"""Table IV at K=5, re-anchored to the SHIPPED config (BBSE both stages + accumulate
+ cold + prior + detector, tau=0.22). Mirrors k2_bbse_ablation_repro exactly but at
K=5, and takes the no-detector uniform baseline from the CLEAN detector-value run
(k5_detector_value_clean_repro.json; the tau0p22 const was buggy at K=5). Adds the
windowed-5wk arm. Writes results/critics_k5/k5_bbse_ablation_repro.json.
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

N=rc.N_CLASSES; REF=rc.REF_WEEK; FQ=rc.FQ_START; TAU=0.22; K=5
weeks=list(range(17,53)); eval_weeks=list(range(FQ,53)); NJ=16; MAXIT=200
def fq(cur): return float(np.mean([cur[w] for w in eval_weeks if w in cur]))
def whole(cur): return float(np.mean([cur[w] for w in weeks if w in cur]))

print('[ctx]',flush=True); t0=time.time()
ctx=rc.build_context(quick=False); bbse=ctx['panel']
rpanel,nrlls=AB.build_rlls_tau_panel(bbse,TAU)
bpanel,nbm,bthr=AB.build_bbse_countmatched_panel(bbse,nrlls)
src,slab=ctx['src_emb'],ctx['src_lab']
rng=np.random.default_rng(7); vm=np.zeros(len(slab),bool)
for c in np.unique(slab):
    ii=np.where(slab==c)[0]; vm[ii[rng.choice(len(ii),min(80,len(ii)),replace=False)]]=True
Xval,yval=src[vm].astype(np.float32),slab[vm].astype(np.int64)
print(f'[flags] RLLS={nrlls} BBSE-cm={nbm} ({time.time()-t0:.0f}s)',flush=True)

def packs(panel,Kv):
    return [MF.pack_of(rc.prep_targeted(panel,w,ctx['bank_f'],ctx['bank_idx'],ctx['src_by_class'],K=Kv,seed=rc.SEL_SEED)) for w in weeks]
bpk=packs(bpanel,K); rpk=packs(rpanel,K); bpk1=packs(bpanel,1)
wpk=AB.pack_targeted_windowed(bpanel,weeks,ctx,5)
M=AB.src_means(ctx)

arms={}
arms['full (BBSE+accum, K=5)'] = AB.run_parallel(AB.medic_worker_bbseprior, bpk, NJ, Xval, yval, MAXIT)
arms['RLLS instead of BBSE']   = AB.run_parallel(AB.medic_worker, rpk, NJ, Xval, yval, MAXIT, True)
arms['no prior correction']    = AB.run_parallel(AB.medic_worker, bpk, NJ, Xval, yval, MAXIT, False)
arms['labels windowed 5wk']    = AB.run_parallel(AB.medic_worker_bbseprior, wpk, NJ, Xval, yval, MAXIT)
arms['K=1 (vs K=5)']           = AB.run_parallel(AB.medic_worker_bbseprior, bpk1, NJ, Xval, yval, MAXIT)
arms['warm refit (not cold)']  = AB.run_warm(bpk, M, Xval, yval, 30)
full=fq(arms['full (BBSE+accum, K=5)'])

UNI=json.load(open(ROOT/'results/critics_k5/k5_detector_value_clean_repro.json'))['rows']['5']['uniform_const_fq']
out={'tau':TAU,'K':K,'config':'BBSE both stages + accumulate + cold + prior + detector',
     'no_detector_uniform_const_fq':UNI,
     'arms':{k:{'fq':fq(v),'whole':whole(v),'delta_vs_full':fq(v)-full} for k,v in arms.items()},
     'per_week':{k:{str(w):v[w] for w in weeks if w in v} for k,v in arms.items()}}
out['arms']['no detector (uniform, same budget)']={'fq':UNI,'delta_vs_full':UNI-full}
json.dump(out,open(ROOT/'results/critics_k5/k5_bbse_ablation_repro.json','w'),indent=2)
print('\n=== Table IV (BBSE-anchored, K=5) ===')
for k,v in out['arms'].items(): print(f"  {k:34s} FQ={v['fq']:.4f} d={v['delta_vs_full']:+.4f}")
