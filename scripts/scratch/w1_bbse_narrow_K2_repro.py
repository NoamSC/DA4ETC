#!/usr/bin/env python
"""appendixE bottom-panel: wk1 MEDIC-narrow at the SHIPPED config (BBSE both stages
+ accumulate, K=2, tau=0.22-analogue hindsight THR) over forward weeks 2..52.
Reuses the w16 ablation machinery under a wk1 environment (set via the slurm
before python starts, so the module-level os.environ.setdefault keeps wk1).
flat/deployed/retrain for the panel come from the existing wk1 K=2 RLLS json
(config-agnostic: uniform no-prior / static / oracle). Writes critics_repro/.
"""
import os, sys, json, time
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v,'1')
import numpy as np
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts/analysis')); sys.path.insert(0, str(ROOT/'scripts/scratch'))
# wk1 env MUST already be exported by the slurm (REPAIR_INF_DIR/JR_REF_WEEK/JR_PANEL/JR_THR/MEDIC_EST_CACHE)
import warnings; warnings.filterwarnings('ignore')
import repair_core as rc
import medic_fullrlls_maintenance as MF
import tau0p22_K2_ablation_repro as AB

N=rc.N_CLASSES; REF=rc.REF_WEEK; K=int(os.environ.get('W1_K','2'))
assert REF == 1, f'expected wk1 env (REF=1), got REF={REF}'
weeks=list(range(REF+1,53))
print(f'[cfg] REF={REF} weeks {weeks[0]}..{weeks[-1]} inf={os.environ.get("REPAIR_INF_DIR")}',flush=True)

t0=time.time()
ctx=rc.build_context(quick=False); bbse=ctx['panel']
# tau=0.22 analogue = hindsight THR operating point (same as the default maintenance run)
THR=rc.THR
rpanel=dict(bbse)  # flags at hindsight THR are the default BBSE panel; count-match BBSE below
nrlls=sum(len(bbse['flagged_weeks'][c]) for c in range(N))
bpanel,nbm,bthr=AB.build_bbse_countmatched_panel(bbse,nrlls)
print(f'[flags] default={nrlls} BBSE-cm={nbm} ({time.time()-t0:.0f}s)',flush=True)
src,slab=ctx['src_emb'],ctx['src_lab']
rng=np.random.default_rng(7); vm=np.zeros(len(slab),bool)
for c in np.unique(slab):
    ii=np.where(slab==c)[0]; vm[ii[rng.choice(len(ii),min(80,len(ii)),replace=False)]]=True
Xval,yval=src[vm].astype(np.float32),slab[vm].astype(np.int64)

packs=[MF.pack_of(rc.prep_targeted(bpanel,w,ctx['bank_f'],ctx['bank_idx'],ctx['src_by_class'],K=K,seed=rc.SEL_SEED)) for w in weeks]
cur=AB.run_parallel(AB.medic_worker_bbseprior,packs,16,Xval,yval,200)
def fq(c,lo):
    v=[c[w] for w in weeks if w in c and w>=lo]; return float(np.mean(v)) if v else float('nan')
out={'tag':'w1','config':'BBSE both stages + accumulate, K=2','reference_week':REF,'weeks':weeks,
     'per_week':{'medic':{str(w):cur[w] for w in weeks if w in cur}},
     'fq_last12':fq(cur,41),'whole':float(np.mean([cur[w] for w in weeks if w in cur]))}
json.dump(out,open(ROOT/f'results/critics_repro/w1_bbse_narrow_K{K}_repro.json','w'),indent=2)
print(f'[done] wk1 BBSE narrow K=2: whole={out["whole"]:.4f} fq(41-52)={out["fq_last12"]:.4f}',flush=True)
