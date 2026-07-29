#!/usr/bin/env python
"""SINGLE-CELL worker for the (tau x K) detector-help sweep (SLURM-array form).

This is the parallel-decomposed sibling of scripts/scratch/detector_help_sweep_repro.py.
That driver ran all 24 (tau, K) cells SEQUENTIALLY in one process (only the inner FQ
eval was parallel). The 24 cells are independent, so we split them across a SLURM
array: each task computes ONE cell and writes ONE partial file

  results/critics_repro/detector_help_sweep/cell_<idx>.json

The aggregation step (scripts/scratch/detector_help_sweep_aggregate_repro.py) merges
all cell_*.json into the full-grid detector_help_sweep_repro.json + the figure, using
the exact same crossover-summary logic as the original driver.

DEFINITIONS / PROTOCOL ARE IDENTICAL to detector_help_sweep_repro.py: the per-cell
computation below is copied verbatim from that driver's inner loop body (narrow_fq,
uniform_const_fq, uniform_matched_fq + decomposition + labels/week), and it imports
the SAME workers from tau0p10_ablation_detector_repro.py. Nothing is reimplemented.

Cell indexing: idx = ti * len(K_GRID) + ki  where ti indexes TAU_GRID and ki indexes
K_GRID (row-major over tau then K), matching the nested-loop order of the original.

Skip-existing: if the target cell_<idx>.json already exists, the task exits 0 (resumable).

RUN (one cell; CPU-only, cpu-killable NO gres):
  python scripts/scratch/detector_help_sweep_cell_repro.py --cell 0 --n_jobs 6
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
import labelprior_repair as LP                  # noqa: E402
import medic_prior_estimators as PE             # noqa: E402
import medic_fullrlls_maintenance as MF         # noqa: E402
from joblib import Parallel, delayed            # noqa: E402

# reuse the panel builder + workers from the tau=0.10 driver so definitions match.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    'tau0p10_ablation_detector_repro',
    str(ROOT / 'scripts/scratch/tau0p10_ablation_detector_repro.py'))
_t010 = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_t010)  # noqa: E402
build_rlls_tau_panel = _t010.build_rlls_tau_panel
medic_worker = _t010.medic_worker
flat_worker = _t010.flat_worker
run_parallel = _t010.run_parallel
pack_targeted = _t010.pack_targeted
prep_flat_sched = _t010.prep_flat_sched
targeted_labels_per_week = _t010.targeted_labels_per_week

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START; THR = rc.THR

# Grid identical to detector_help_sweep_repro.py.
TAU_GRID = [0.05, 0.10, 0.15, 0.22, 0.30, 0.40]
K_GRID = [1, 2, 5, 10]
N_CELLS = len(TAU_GRID) * len(K_GRID)   # 24

OUT_DIR = ROOT / 'results/critics_repro/detector_help_sweep'


def cell_to_tau_K(idx):
    """Row-major over (tau, K): idx = ti*len(K_GRID) + ki. Matches the nested loop."""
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

    # ----- per-cell computation (verbatim from detector_help_sweep_repro.py) ----
    t0 = time.time()
    rpanel, nfl = build_rlls_tau_panel(bbse, tau)

    # narrow: targeted repair, K labels/flag
    mpacks = pack_targeted(rpanel, weeks, ctx, K=K)
    narrow = run_parallel(medic_worker, mpacks, args.n_jobs, Xval, yval,
                          args.head_max_iter, True)
    narrow_fq = fqm(narrow)

    # per-week narrow labels over the FULL forward horizon (budget book-keeping)
    per_wk = targeted_labels_per_week(rpanel, fwd_weeks, K)
    yearly = int(sum(per_wk.values()))
    B_const = max(1, round(yearly / NW))

    # uniform timing-matched: per-week budget = narrow's actual buys that week
    sched = {u: per_wk.get(u, 0) for u in fwd_weeks}
    smpacks = [MF.pack_of(prep_flat_sched(bbse, w, ctx['src_emb'], ctx['src_lab'], sched))
               for w in eval_weeks]
    matched_fq = float(np.mean(list(
        run_parallel(flat_worker, smpacks, args.n_jobs, args.head_max_iter).values())))

    # uniform constant rate at the SAME total
    up = [MF.pack_of(rc.prep_flat(bbse, w, ctx['src_emb'], ctx['src_lab'], budget=int(B_const)))
          for w in eval_weeks]
    const_fq = float(np.mean(list(
        run_parallel(flat_worker, up, args.n_jobs, args.head_max_iter).values())))

    total_val = narrow_fq - const_fq
    temporal_val = matched_fq - const_fq
    within_val = narrow_fq - matched_fq

    rec = dict(
        cell=int(idx),
        tau=float(tau), K=int(K), n_flags=int(nfl),
        yearly_total=yearly, labels_per_week=yearly / NW, B_const=int(B_const),
        narrow_fq=narrow_fq, uniform_matched_fq=matched_fq, uniform_const_fq=const_fq,
        total_detector_value=total_val,
        temporal_gating_value=temporal_val,
        within_week_alloc_value=within_val,
        per_week_labels={str(u): int(per_wk.get(u, 0)) for u in fwd_weeks},
        n_forward_weeks=NW, ref_week=REF, eval_weeks=eval_weeks,
        elapsed_sec=time.time() - t0,
    )
    tmp = out_path.with_suffix('.json.tmp')
    json.dump(rec, open(tmp, 'w'), indent=2)
    os.replace(tmp, out_path)   # atomic; partial writes never look complete

    print(f'[cell={idx} tau={tau:.2f} K={K:2d}] flags={nfl:4d} lbl/wk={yearly/NW:7.1f} '
          f'narrow={narrow_fq:.4f} matched={matched_fq:.4f} const={const_fq:.4f} '
          f'| total={total_val:+.4f} temporal={temporal_val:+.4f} within={within_val:+.4f} '
          f'({time.time()-t0:.0f}s)', flush=True)
    print(f'[json] -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
