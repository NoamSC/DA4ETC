#!/usr/bin/env python
"""MEDIC-narrow DETECTION-THRESHOLD sweep on the SHIPPED narrow version
(BBSE+accumulate, K=2, tau-anchored BBSE panel, medic_worker_bbseprior -- the
exact BBSE+accum config from k2_config_decision_repro.py, FQ 0.7345 at 1.0x).

Sweeping the BBSE flag threshold trades apps-corrected-per-week for FQ:
  higher threshold -> fewer (week, app) flags -> fewer apps corrected each week.
We parameterize the threshold by TARGET FLAG COUNT = mult * (RLLS@tau=0.22 count),
so mult=1.0 reproduces the shipped operating point. For each threshold we run the
real narrow pipeline (prep_targeted accumulate, K=2, BBSE prior) and record:
  - fq            : final-quarter (weeks 41-52) macro-F1 over all 180 apps
  - apps_per_week : mean over weeks 17-52 of |{apps flagged at w and >=15 present}|

Writes results/critics_repro/narrow_threshold_sweep_repro.json.
CPU-only (sklearn LR); run via SLURM cpu-killable.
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
TAU = 0.22; K = 2; NJ = 16; MAXIT = 200
weeks = list(range(17, 53)); eval_weeks = list(range(FQ, 53))
# x shipped flag count (1.0 = shipped operating point). Low mults = HIGHER
# detection threshold = fewer apps flagged, reaching down to ~1 app/week.
MULTS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
_ap = argparse.ArgumentParser()
_ap.add_argument('--mult-index', type=int, default=None,
                 help='SLURM array: run only MULTS[i], write a part file')
_args = _ap.parse_args()
PARTS = ROOT / 'results/critics_repro/narrow_thr_parts'

def fq(cur):
    v = [cur[w] for w in eval_weeks if w in cur]; return float(np.mean(v)) if v else float('nan')
def whole(cur): return float(np.mean([cur[w] for w in weeks if w in cur]))

print('[ctx] building context ...', flush=True); t0 = time.time()
ctx = rc.build_context(quick=False); bbse = ctx['panel']
rpanel, nrlls = AB.build_rlls_tau_panel(bbse, TAU)     # anchors the shipped flag count
print(f'[ctx] RLLS@{TAU} flags = {nrlls} ({time.time()-t0:.0f}s)', flush=True)

# validation anchors for the BBSE prior estimator (identical to k2_config_decision)
src, slab = ctx['src_emb'], ctx['src_lab']
rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
for c in np.unique(slab):
    ii = np.where(slab == c)[0]; vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

# per-week true labels (for the >=15-present gate used by apps_per_week)
lab_by_w = {w: jr.load_week(w)[1] for w in weeks}

def apps_per_week(panel):
    per = []
    for w in weeks:
        lab = lab_by_w[w]
        per.append(sum(1 for c in range(N)
                       if (w in panel['flagged_weeks'][c]) and (lab == c).sum() >= 15))
    return float(np.mean(per)), per

def packs_acc(panel):
    return [MF.pack_of(rc.prep_targeted(panel, w, ctx['bank_f'], ctx['bank_idx'],
                                        ctx['src_by_class'], K=K, seed=rc.SEL_SEED))
            for w in weeks]

def run_one(m):
    t0 = time.time()
    target = max(1, int(round(m * nrlls)))
    panel, nfl, thr = AB.build_bbse_countmatched_panel(bbse, target)
    appw, appw_series = apps_per_week(panel)
    cur = AB.run_parallel(AB.medic_worker_bbseprior, packs_acc(panel), NJ, Xval, yval, MAXIT)
    row = {'mult': m, 'target_flags': target, 'actual_flags': nfl, 'thr': float(thr),
           'apps_per_week': appw, 'fq': fq(cur), 'whole': whole(cur),
           'apps_per_week_byweek': appw_series}
    print(f'  mult={m:>4} flags={nfl:5d} thr={thr:.4f} apps/wk={appw:5.1f} '
          f'FQ={row["fq"]:.4f} whole={row["whole"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
    return row

if _args.mult_index is not None:                       # SLURM array: one mult -> part file
    m = MULTS[_args.mult_index]
    row = run_one(m)
    PARTS.mkdir(parents=True, exist_ok=True)
    json.dump(row, open(PARTS / f'mult_{_args.mult_index:02d}.json', 'w'), indent=2)
    print(f'wrote {PARTS}/mult_{_args.mult_index:02d}.json')
else:                                                   # sequential fallback
    rows = [run_one(m) for m in MULTS]
    out = {'shipped': 'BBSE+accum, K=2, tau=0.22 (BBSE both stages)',
           'base_thr': float(BASE_THR), 'rlls_flag_count_at_tau': nrlls,
           'K': K, 'tau': TAU, 'weeks': weeks, 'eval_weeks': eval_weeks, 'rows': rows}
    json.dump(out, open(ROOT/'results/critics_repro/narrow_threshold_sweep_repro.json', 'w'), indent=2)
    print('\nwrote results/critics_repro/narrow_threshold_sweep_repro.json')
    print('  (mult=1.0 row should reproduce shipped narrow FQ ~0.7345)')
