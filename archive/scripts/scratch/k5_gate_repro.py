#!/usr/bin/env python
"""K=5 SHIP GATE: recompute the shipped MEDIC-degraded-apps operating point at
K=2 (anchor) and K=5, plus the DECISIVE detector-value number (targeting minus
uniform at the same budget). The paper's appendix claims the targeting advantage
"vanishes near five labels per flag" -- this quantifies it before any paper edit.

Shipped arm = BBSE count-matched panel + medic_worker_bbseprior (identical to
tau0p22_K2_ablation_repro's 'bbse_both' arm and the narrow threshold sweep at
mult=1.0). For each K we report:
  fq            final-quarter macro-F1 (weeks 41-52)   <- Table III cell
  whole         whole-year macro-F1 (weeks 17-52)      <- Table III cell
  labels_wk     mean targeted labels bought per week   <- Table III cell
  labels_year   cumulative labels over fwd weeks       <- Table III / appendix
  uniform_fq    uniform (flat) at the SAME yearly budget, constant rate
  detector_val  fq - uniform_fq  (the ablation's headline; +0.033 at K=2)
Writes results/critics_repro/k5_gate_repro.json. CPU-only; SLURM cpu-killable.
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

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; TAU = 0.22; NJ = 16; MAXIT = 200
weeks = list(range(17, 53)); eval_weeks = list(range(FQ, 53)); fwd_weeks = list(range(REF + 1, 53))
NW = len(fwd_weeks); K_LIST = [2, 5]

print('[ctx] building ...', flush=True); t0 = time.time()
ctx = rc.build_context(quick=False); bbse = ctx['panel']
rpanel, nrlls = AB.build_rlls_tau_panel(bbse, TAU)
bpanel, nbmatch, bthr = AB.build_bbse_countmatched_panel(bbse, nrlls)
print(f'[ctx] RLLS@{TAU}={nrlls} BBSE-countmatched={nbmatch} thr={bthr:.4f} ({time.time()-t0:.0f}s)', flush=True)

src, slab = ctx['src_emb'], ctx['src_lab']
rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
for cc in np.unique(slab):
    ii = np.where(slab == cc)[0]; vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

def mean_over(cur, ws):
    v = [cur[w] for w in ws if w in cur]; return float(np.mean(v)) if v else float('nan')

rows = {}
for K in K_LIST:
    t0 = time.time()
    bpacks = AB.pack_targeted(bpanel, weeks, ctx, K=K)
    cur = AB.run_parallel(AB.medic_worker_bbseprior, bpacks, NJ, Xval, yval, MAXIT)
    fq = mean_over(cur, eval_weeks); whole = mean_over(cur, weeks)
    per_wk = AB.targeted_labels_per_week(bpanel, fwd_weeks, K)
    yearly = int(sum(per_wk.values())); lwk = yearly / NW
    B_const = max(1, round(lwk))
    cmpacks = [MF.pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab'], budget=B_const))
               for w in eval_weeks]
    uni = float(np.mean([v for _, v in AB.run_parallel(AB.flat_worker, cmpacks, NJ, MAXIT).items()]))
    rows[str(K)] = {'K': K, 'fq': fq, 'whole': whole, 'labels_wk': lwk,
                    'labels_year': yearly, 'B_const': B_const,
                    'uniform_fq': uni, 'detector_val': fq - uni}
    print(f'[K={K}] fq={fq:.4f} whole={whole:.4f} lab/wk={lwk:.1f} lab/yr={yearly} '
          f'uniform={uni:.4f} detector_val={fq-uni:+.4f} ({time.time()-t0:.0f}s)', flush=True)

out = {'tau': TAU, 'nrlls': nrlls, 'bbse_thr': float(bthr), 'weeks': weeks,
       'eval_weeks': eval_weeks, 'fwd_weeks': [fwd_weeks[0], fwd_weeks[-1]], 'rows': rows}
json.dump(out, open(ROOT/'results/critics_repro/k5_gate_repro.json', 'w'), indent=2)
print('\nwrote results/critics_repro/k5_gate_repro.json')
print('  (K=2 anchor should reproduce fq~0.735, detector_val~+0.033)')
