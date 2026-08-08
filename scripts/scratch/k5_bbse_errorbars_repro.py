#!/usr/bin/env python
"""Correct K=5 error bars for the SHIPPED degraded-apps arm = BBSE both stages
(BBSE count-matched detector panel + BBSE current-week prior), matching the gate's
0.757 point estimate. The medic_fullrlls 'medic' arm hardcodes the RLLS prior
(estimate_priors[...]['rlls']) -- a different arm that coincides with BBSE at K=2
but gives 0.707 at K=5 -- so its seeds/preds are the WRONG source at K=5.

Here we run the BBSE-both arm for seeds {1,2,3,4,42} (reseeding the K-shot buy) and
report:
  fq / whole            seed-42 point estimate (macro-F1 all-180, weeks 41-52 / 17-52)
  fq_seed_std           std over the 5 seeds
  fq_boot_std           eval-bootstrap (resample each week's flows, B=1000) on seed 42
Runs at K=2 (anchor) and K=5. Writes results/critics_k5/k5_bbse_errorbars_repro.json.
CPU-only; SLURM cpu-killable.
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
import labelprior_repair as LP
import medic_fullrlls_maintenance as MF
import joint_repair_allflagged as jr
import tau0p22_K2_ablation_repro as AB

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; TAU = 0.22; NJ = 16; MAXIT = 200
weeks = list(range(17, 53)); eval_weeks = list(range(FQ, 53))
SEEDS = [1, 2, 3, 4, 42]; K_LIST = [2, 5]; B_BOOT = 1000

print('[ctx] building ...', flush=True); t0 = time.time()
ctx = rc.build_context(quick=False); bbse = ctx['panel']
rpanel, nrlls = AB.build_rlls_tau_panel(bbse, TAU)
bpanel, nbmatch, bthr = AB.build_bbse_countmatched_panel(bbse, nrlls)
src, slab = ctx['src_emb'], ctx['src_lab']
rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
for cc in np.unique(slab):
    ii = np.where(slab == cc)[0]; vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)
print(f'[ctx] BBSE-countmatched={nbmatch} thr={bthr:.4f} ({time.time()-t0:.0f}s)', flush=True)

def bbse_preds_worker(pack, Xval, yval, max_iter):
    w, Xb, yb, Xe, ye = pack['w'], pack['Xb'], pack['yb'], pack['Xe'], pack['ye']
    clf = LP.fit_lr(Xb, yb, balanced=True, max_iter=max_iter)
    pis = LP._prior_from_counts(np.bincount(yb, minlength=N), eps=1e-6)
    pit = LP.bbse_target_prior(clf, Xval, yval, Xe, clf.classes_.astype(int))
    _, yt, pr, _ = LP.eval_with_prior(clf, Xe, ye, pi_t=pit, pi_s=pis,
                                      return_preds=True, return_proba=True)
    return w, (np.asarray(yt, int), np.asarray(pr, int))

CLS = np.arange(N)
def wk_f1(yt, pr): return jr.macro_f1_all(yt, pr, CLS)

def boot_std(preds_by_w):
    rs = np.random.default_rng(12345)
    fqs, whs = [], []
    for _ in range(B_BOOT):
        pw = {}
        for w, (yt, pr) in preds_by_w.items():
            idx = rs.integers(0, len(yt), len(yt))
            pw[w] = wk_f1(yt[idx], pr[idx])
        fqs.append(np.mean([pw[w] for w in eval_weeks if w in pw]))
        whs.append(np.mean([pw[w] for w in weeks if w in pw]))
    return float(np.std(fqs, ddof=1)), float(np.std(whs, ddof=1))

rows = {}
for K in K_LIST:
    seed_fq, seed_wh = [], []; preds42 = None
    for s in SEEDS:
        t0 = time.time(); rc.SEL_SEED = s
        packs = AB.pack_targeted(bpanel, weeks, ctx, K=K)
        res = AB.run_parallel(bbse_preds_worker, packs, NJ, Xval, yval, MAXIT)
        f1w = {w: wk_f1(*res[w]) for w in res}
        fq = float(np.mean([f1w[w] for w in eval_weeks if w in f1w]))
        wh = float(np.mean([f1w[w] for w in weeks if w in f1w]))
        seed_fq.append(fq); seed_wh.append(wh)
        if s == 42: preds42 = res
        print(f'[K={K} seed={s}] fq={fq:.4f} whole={wh:.4f} ({time.time()-t0:.0f}s)', flush=True)
    bfq, bwh = boot_std(preds42)
    rows[str(K)] = {'K': K, 'fq': seed_fq[-1], 'whole': seed_wh[-1],
                    'fq_seed_std': float(np.std(seed_fq, ddof=1)),
                    'whole_seed_std': float(np.std(seed_wh, ddof=1)),
                    'fq_seed_mean': float(np.mean(seed_fq)),
                    'whole_seed_mean': float(np.mean(seed_wh)),
                    'fq_boot_std': bfq, 'whole_boot_std': bwh,
                    'seed_fq': seed_fq, 'seed_whole': seed_wh}
    r = rows[str(K)]
    print(f'[K={K}] fq={r["fq"]:.4f}±{r["fq_boot_std"]:.4f}(boot) ±{r["fq_seed_std"]:.4f}(seed) '
          f'whole={r["whole"]:.4f}±{r["whole_boot_std"]:.4f} ±{r["whole_seed_std"]:.4f}', flush=True)

json.dump({'arm': 'BBSE both stages (shipped degraded-apps)', 'tau': TAU,
           'bbse_thr': float(bthr), 'B_boot': B_BOOT, 'seeds': SEEDS, 'rows': rows},
          open(ROOT/'results/critics_k5/k5_bbse_errorbars_repro.json', 'w'), indent=2)
print('\nwrote results/critics_k5/k5_bbse_errorbars_repro.json')
