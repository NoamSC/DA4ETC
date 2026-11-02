#!/usr/bin/env python
"""SINGLE-CELL worker for the (tau x K) RLLS-vs-BBSE estimator sweep (SLURM-array form).

Companion of the detector-help sweep. Instead of asking "does the detector help?"
this asks "WHERE does the RLLS estimator beat BBSE for MEDIC repair?" across the same
(tau, K) grid, on the new multimodal CESNET backbone (clip+mask, wk16 source).

Both arms are the "both stages" arms already defined in
scripts/scratch/tau0p10_ablation_detector_repro.py (nothing reimplemented):

  rlls_fq : RLLS both stages  -- medic_worker (RLLS current-week prior) on rpanel,
            where rpanel = RLLS detection panel at operating point tau (Rsh=R-tau+THR),
            K paid shots per flagged (class,week).
  bbse_fq : BBSE both stages  -- medic_worker_bbseprior (BBSE-hard current-week prior)
            on bpanel, where bpanel = BBSE detection panel thresholded to fire the SAME
            number of flags as rpanel (count-matched), K paid shots per flag.

The two arms differ ONLY in the estimator used for BOTH the detection threshold and the
repair prior (RLLS vs BBSE). Same K, same protocol (FQ 41-52, all-180 macro-F1, cold
balanced LR head, buys held out of eval). At tau=0.10, K=10 this reproduces
bbse_both=0.785 vs full/RLLS=0.773 (rlls_minus_bbse = -0.012), matching the tau=0.10
ablation driver.

Per-cell record:
  rlls_fq, bbse_fq, rlls_minus_bbse (=rlls_fq-bbse_fq; positive => RLLS wins),
  labels_per_week, n_flags_rlls, n_flags_bbse_countmatched.

Cell indexing: idx = ti*len(K_GRID) + ki (row-major over tau then K). Same shape as the
detector-help sweep.

Skip-existing: if cell_<idx>.json already exists, exit 0 (resumable).

RUN (one cell; CPU-only, cpu-killable NO gres):
  python scripts/scratch/rlls_vs_bbse_sweep_cell_repro.py --cell 0 --n_jobs 6
  # or via SLURM: --cell $SLURM_ARRAY_TASK_ID
"""
import argparse, json, os, sys, time
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

INFDIR = 'results/inference/cesnet_mm_repro_w16_vanilla'
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / INFDIR))
os.environ.setdefault('JR_REF_WEEK', '16')
os.environ.setdefault('JR_PANEL', str(ROOT / 'figs_repro/isolation_scores_cache.npz'))
os.environ.setdefault('MEDIC_EST_CACHE', str(ROOT / 'figs_repro/estimator_variants_cache.npz'))

import warnings; warnings.filterwarnings('ignore')
import repair_core as rc                        # noqa: E402

# reuse the panel builders + both-stage workers from the tau=0.10 driver so the two
# arms are byte-for-byte the same computation as the shipped ablation.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    'tau0p10_ablation_detector_repro',
    str(ROOT / 'scripts/scratch/tau0p10_ablation_detector_repro.py'))
_t010 = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_t010)  # noqa: E402
build_rlls_tau_panel = _t010.build_rlls_tau_panel
build_bbse_countmatched_panel = _t010.build_bbse_countmatched_panel
medic_worker = _t010.medic_worker                    # RLLS both stages
medic_worker_bbseprior = _t010.medic_worker_bbseprior  # BBSE both stages
run_parallel = _t010.run_parallel
pack_targeted = _t010.pack_targeted
targeted_labels_per_week = _t010.targeted_labels_per_week

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START

# Grid identical shape to the detector-help sweep.
TAU_GRID = [0.05, 0.10, 0.15, 0.22, 0.30, 0.40]
K_GRID = [1, 2, 5, 10]
N_CELLS = len(TAU_GRID) * len(K_GRID)   # 24

OUT_DIR = ROOT / 'results/critics_repro/rlls_vs_bbse_sweep'


def cell_to_tau_K(idx):
    if not (0 <= idx < N_CELLS):
        raise ValueError(f'cell idx {idx} out of range [0,{N_CELLS})')
    ti, ki = divmod(idx, len(K_GRID))
    return TAU_GRID[ti], K_GRID[ki]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', type=int, default=None,
                    help='cell index 0..23; defaults to $SLURM_ARRAY_TASK_ID')
    ap.add_argument('--n_jobs', type=int, default=6)
    ap.add_argument('--head_max_iter', type=int, default=200)
    args = ap.parse_args()

    idx = args.cell
    if idx is None:
        env = os.environ.get('SLURM_ARRAY_TASK_ID')
        if env is None:
            print('[FATAL] no --cell and no $SLURM_ARRAY_TASK_ID', flush=True)
            sys.exit(2)
        idx = int(env)
    tau, K = cell_to_tau_K(idx)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f'cell_{idx}.json'
    if out_path.exists():
        print(f'[skip] {out_path} already exists (resumable) -> exit 0', flush=True)
        return

    weeks = list(range(17, 53))
    eval_weeks = list(range(FQ, 53))
    fwd_weeks = list(range(REF + 1, 53))
    NW = len(fwd_weeks)

    print(f'[cfg] cell={idx} tau={tau} K={K} REF={REF} FQ {FQ}..52 '
          f'weeks {weeks[0]}..{weeks[-1]} n_jobs={args.n_jobs} inf={INFDIR}', flush=True)
    print('[ctx] bank + BBSE panel ...', flush=True)
    ctx = rc.build_context(quick=False)
    bbse = ctx['panel']

    # RLLS validation split (rng 7, <=80/class) -- identical recipe everywhere.
    src, slab = ctx['src_emb'], ctx['src_lab']
    rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
    for cc in np.unique(slab):
        ii = np.where(slab == cc)[0]
        vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
    Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

    def fqm(cur):
        v = [cur[w] for w in eval_weeks if w in cur]
        return float(np.mean(v)) if v else float('nan')

    # ----- per-cell computation -------------------------------------------- #
    t0 = time.time()
    # RLLS detection panel at operating point tau
    rpanel, nrlls = build_rlls_tau_panel(bbse, tau)
    # BBSE detection panel count-matched to RLLS flag count at this tau
    bpanel, nbmatch, bthr = build_bbse_countmatched_panel(bbse, nrlls)

    # RLLS both stages
    rlls_packs = pack_targeted(rpanel, weeks, ctx, K=K)
    rlls_cur = run_parallel(medic_worker, rlls_packs, args.n_jobs, Xval, yval,
                            args.head_max_iter, True)
    rlls_fq = fqm(rlls_cur)
    del rlls_packs

    # BBSE both stages (BBSE-countmatched detection + BBSE-hard prior)
    bbse_packs = pack_targeted(bpanel, weeks, ctx, K=K)
    bbse_cur = run_parallel(medic_worker_bbseprior, bbse_packs, args.n_jobs,
                            Xval, yval, args.head_max_iter)
    bbse_fq = fqm(bbse_cur)
    del bbse_packs

    rlls_minus_bbse = rlls_fq - bbse_fq

    # labels/week bookkeeping on the RLLS panel (the "ours" arm's real budget)
    per_wk = targeted_labels_per_week(rpanel, fwd_weeks, K)
    yearly = int(sum(per_wk.values()))

    rec = dict(
        cell=int(idx),
        tau=float(tau), K=int(K),
        n_flags_rlls=int(nrlls), n_flags_bbse_countmatched=int(nbmatch),
        bbse_countmatch_thr=float(bthr),
        rlls_fq=rlls_fq, bbse_fq=bbse_fq, rlls_minus_bbse=rlls_minus_bbse,
        yearly_total=yearly, labels_per_week=yearly / NW,
        per_week_labels={str(u): int(per_wk.get(u, 0)) for u in fwd_weeks},
        n_forward_weeks=NW, ref_week=REF, eval_weeks=eval_weeks,
        elapsed_sec=time.time() - t0,
    )
    tmp = out_path.with_suffix('.json.tmp')
    json.dump(rec, open(tmp, 'w'), indent=2)
    os.replace(tmp, out_path)   # atomic; partial writes never look complete

    print(f'[cell={idx} tau={tau:.2f} K={K:2d}] flags_rlls={nrlls:4d} '
          f'flags_bbse={nbmatch:4d} lbl/wk={yearly/NW:7.1f} '
          f'rlls={rlls_fq:.4f} bbse={bbse_fq:.4f} '
          f'| rlls-bbse={rlls_minus_bbse:+.4f} ({time.time()-t0:.0f}s)', flush=True)
    print(f'[json] -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
