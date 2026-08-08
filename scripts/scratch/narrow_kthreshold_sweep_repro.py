#!/usr/bin/env python
"""MEDIC-narrow as a FAMILY of K-per-app lines (user request for the apps-updated
figure). For each K in {1,2,5,10}, sweep the BBSE DETECTION THRESHOLD (same MULTS
grid as narrow_threshold_sweep_repro) and record (apps updated/week, final-quarter
macro-F1). One line per K -- the narrow analogue of the wide K-family.

Key: the threshold sets WHICH apps are flagged (-> apps-per-week); K only sets how
many labels each flagged app buys (prep_targeted K). So apps-per-week is shared
across K at a given threshold, and only FQ changes. We therefore build the
count-matched panel ONCE per threshold and fit all four K on it.

Sharded by threshold (--mult-index -> narrow_kthr_parts/mult_XX.json holding one
row per K). CPU-only; run via SLURM cpu-killable.
"""
import os, sys, json, time, argparse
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
import joint_repair_allflagged as jr
import medic_fullrlls_maintenance as MF
import tau0p22_K2_ablation_repro as AB

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; NMIN = rc.N_MIN; BASE_THR = rc.THR
TAU = 0.22; NJ = 16; MAXIT = 200
K_LIST = [1, 2, 5, 10]
weeks = list(range(17, 53)); eval_weeks = list(range(FQ, 53))
MULTS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
_ap = argparse.ArgumentParser()
_ap.add_argument('--mult-index', type=int, default=None, help='SLURM array: run only MULTS[i]')
_args = _ap.parse_args()
PARTS = ROOT / 'results/critics_repro/narrow_kthr_parts'

def fq(cur):
    v = [cur[w] for w in eval_weeks if w in cur]; return float(np.mean(v)) if v else float('nan')

print('[ctx] building context ...', flush=True); t0 = time.time()
ctx = rc.build_context(quick=False); bbse = ctx['panel']
rpanel, nrlls = AB.build_rlls_tau_panel(bbse, TAU)
print(f'[ctx] RLLS@{TAU} flags = {nrlls} ({time.time()-t0:.0f}s)', flush=True)

src, slab = ctx['src_emb'], ctx['src_lab']
rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
for c in np.unique(slab):
    ii = np.where(slab == c)[0]; vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

lab_by_w = {w: jr.load_week(w)[1] for w in weeks}

def apps_per_week(panel):
    per = []
    for w in weeks:
        lab = lab_by_w[w]
        per.append(sum(1 for c in range(N)
                       if (w in panel['flagged_weeks'][c]) and (lab == c).sum() >= 15))
    return float(np.mean(per))

def packs_acc(panel, K):
    return [MF.pack_of(rc.prep_targeted(panel, w, ctx['bank_f'], ctx['bank_idx'],
                                        ctx['src_by_class'], K=K, seed=rc.SEL_SEED))
            for w in weeks]

def run_mult(m):
    t0 = time.time()
    target = max(1, int(round(m * nrlls)))
    panel, nfl, thr = AB.build_bbse_countmatched_panel(bbse, target)
    appw = apps_per_week(panel)
    rows = []
    for K in K_LIST:
        cur = AB.run_parallel(AB.medic_worker_bbseprior, packs_acc(panel, K), NJ, Xval, yval, MAXIT)
        rows.append({'mult': m, 'K': K, 'target_flags': target, 'actual_flags': nfl,
                     'thr': float(thr), 'apps_per_week': appw, 'fq': fq(cur)})
        print(f'  mult={m:>4} K={K:2d} flags={nfl:5d} thr={thr:.4f} apps/wk={appw:5.1f} '
              f'FQ={rows[-1]["fq"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
    return rows

if _args.mult_index is not None:
    m = MULTS[_args.mult_index]
    rows = run_mult(m)
    PARTS.mkdir(parents=True, exist_ok=True)
    json.dump({'mult': m, 'rows': rows}, open(PARTS / f'mult_{_args.mult_index:02d}.json', 'w'), indent=2)
    print(f'wrote {PARTS}/mult_{_args.mult_index:02d}.json')
else:
    allr = [r for m in MULTS for r in run_mult(m)]
    json.dump({'K_list': K_LIST, 'tau': TAU, 'rows': allr},
              open(ROOT/'results/critics_repro/narrow_kthreshold_sweep_repro.json', 'w'), indent=2)
    print('\nwrote results/critics_repro/narrow_kthreshold_sweep_repro.json')
