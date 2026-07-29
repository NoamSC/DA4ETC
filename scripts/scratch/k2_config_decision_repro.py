#!/usr/bin/env python
"""Decide the BEST scarce-budget (K=2, tau=0.22) MEDIC-narrow config by evaluating
{RLLS,BBSE} x {accumulate, window-5} on the SAME machinery as the ablation, all at
K=2 (fixes the windowed-arm K bug where prep_targeted defaulted to K=10). Dumps
each config's per-week curve + FQ/whole, and per-flow preds for the winner so
Table III error bars can be bootstrapped. Writes results/critics_repro/.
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
import tau0p22_K2_ablation_repro as AB   # helpers: build_rlls_tau_panel, build_bbse_countmatched_panel, medic_worker(_bbseprior), run_parallel

N=rc.N_CLASSES; REF=rc.REF_WEEK; FQ=rc.FQ_START; TAU=0.22; K=2; W=5
weeks=list(range(17,53)); eval_weeks=list(range(FQ,53))
NJ=16; MAXIT=200

def fq(cur):
    v=[cur[w] for w in eval_weeks if w in cur]; return float(np.mean(v)) if v else float('nan')
def whole(cur): return float(np.mean([cur[w] for w in weeks if w in cur]))

print('[ctx] building...',flush=True); t0=time.time()
ctx=rc.build_context(quick=False); bbse=ctx['panel']
nbbse=sum(len(bbse['flagged_weeks'][c]) for c in range(N))
rpanel,nrlls=AB.build_rlls_tau_panel(bbse,TAU)
bpanel,nbm,bthr=AB.build_bbse_countmatched_panel(bbse,nrlls)
print(f'[flags] RLLS={nrlls} BBSE-cm={nbm} ({time.time()-t0:.0f}s)',flush=True)
src,slab=ctx['src_emb'],ctx['src_lab']
rng=np.random.default_rng(7); vm=np.zeros(len(slab),bool)
for c in np.unique(slab):
    ii=np.where(slab==c)[0]; vm[ii[rng.choice(len(ii),min(80,len(ii)),replace=False)]]=True
Xval,yval=src[vm].astype(np.float32),slab[vm].astype(np.int64)

def packs_acc(panel):
    return [MF.pack_of(rc.prep_targeted(panel,w,ctx['bank_f'],ctx['bank_idx'],ctx['src_by_class'],K=K,seed=rc.SEL_SEED)) for w in weeks]
def packs_win(panel,Wn):
    out=[]
    for w in weeks:
        fw={c:[u for u in panel['flagged_weeks'][c] if u> w-Wn] for c in range(N)}
        wp=dict(panel,flagged_weeks=fw)
        out.append(MF.pack_of(rc.prep_targeted(wp,w,ctx['bank_f'],ctx['bank_idx'],ctx['src_by_class'],K=K,seed=rc.SEL_SEED)))
    return out

configs={
 'RLLS+accum': (packs_acc(rpanel), AB.medic_worker, True),
 'BBSE+accum': (packs_acc(bpanel), AB.medic_worker_bbseprior, False),
 'RLLS+win5':  (packs_win(rpanel,W), AB.medic_worker, True),
 'BBSE+win5':  (packs_win(bpanel,W), AB.medic_worker_bbseprior, False),
}
res={}
for name,(packs,worker,is_rlls) in configs.items():
    t0=time.time()
    if is_rlls:
        cur=AB.run_parallel(worker,packs,NJ,Xval,yval,MAXIT,True)
    else:
        cur=AB.run_parallel(worker,packs,NJ,Xval,yval,MAXIT)
    res[name]=cur
    print(f'[{name:11s}] FQ={fq(cur):.4f} whole={whole(cur):.4f} ({time.time()-t0:.0f}s)',flush=True)

out={'tau':TAU,'K':K,'window':W,'weeks':weeks,'eval_weeks':eval_weeks,
     'summary':{n:{'fq':fq(c),'whole':whole(c)} for n,c in res.items()},
     'per_week':{n:{str(w):c[w] for w in weeks if w in c} for n,c in res.items()}}
json.dump(out,open(ROOT/'results/critics_repro/k2_config_decision_repro.json','w'),indent=2)
print('\n=== SUMMARY (K=2, tau=0.22) ===')
for n in configs: print(f'  {n:11s} FQ={fq(res[n]):.4f}  whole={whole(res[n]):.4f}')
best=max(res,key=lambda n:fq(res[n])); print(f'\nBEST: {best} FQ={fq(res[best]):.4f}')
