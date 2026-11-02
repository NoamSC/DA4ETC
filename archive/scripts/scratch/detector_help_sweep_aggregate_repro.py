#!/usr/bin/env python
"""AGGREGATE the SLURM-array (tau x K) detector-help sweep cells into the full-grid
output + crossover summary + figure.

Merges all results/critics_repro/detector_help_sweep/cell_<idx>.json (written by
scripts/scratch/detector_help_sweep_cell_repro.py, one per array task) into

  results/critics_repro/detector_help_sweep_repro.json   (full grid + summary)
  figs_repro/fig_detector_help_sweep.png                 (detector value vs labels/week)

The crossover-summary logic (linear_crossover, crossover_by_K, crossover_by_tau,
detector_wins_cells) and the figure are IDENTICAL to the sequential driver
scripts/scratch/detector_help_sweep_repro.py -- only the per-cell records now come
from disk instead of an in-process loop.

RUN (CPU-only, 1 CPU):
  python scripts/scratch/detector_help_sweep_aggregate_repro.py
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')

INFDIR = 'results/inference/cesnet_mm_repro_w16_vanilla'
CELL_DIR = ROOT / 'results/critics_repro/detector_help_sweep'
OUT_JSON = ROOT / 'results/critics_repro/detector_help_sweep_repro.json'
OUT_FIG = ROOT / 'figs_repro/fig_detector_help_sweep.png'

TAU_GRID = [0.05, 0.10, 0.15, 0.22, 0.30, 0.40]
K_GRID = [1, 2, 5, 10]
N_CELLS = len(TAU_GRID) * len(K_GRID)


def linear_crossover(pairs, target=0.0):
    """Given [(x, y), ...], find x where y crosses `target`. Returns list of
    (x_cross, direction). Identical to detector_help_sweep_repro.py."""
    pairs = sorted(pairs)
    out = []
    for (x0, y0), (x1, y1) in zip(pairs, pairs[1:]):
        if (y0 - target) == 0:
            out.append((float(x0), 'zero'))
        if (y0 - target) < 0 <= (y1 - target) or (y0 - target) <= 0 < (y1 - target):
            frac = (target - y0) / (y1 - y0) if y1 != y0 else 0.0
            out.append((float(x0 + frac * (x1 - x0)), 'up'))
        elif (y0 - target) > 0 >= (y1 - target) or (y0 - target) >= 0 > (y1 - target):
            frac = (target - y0) / (y1 - y0) if y1 != y0 else 0.0
            out.append((float(x0 + frac * (x1 - x0)), 'down'))
    return out


def main():
    # ---- load all cells ---------------------------------------------------- #
    cells = []
    grid = {}          # (tau, K) -> record
    missing = []
    for idx in range(N_CELLS):
        p = CELL_DIR / f'cell_{idx}.json'
        if not p.exists():
            missing.append(idx)
            continue
        r = json.load(open(p))
        cells.append(r)
        grid[(float(r['tau']), int(r['K']))] = r
    if missing:
        print(f'[FATAL] {len(missing)} cell file(s) missing: {missing}', flush=True)
        print(f'        expected {N_CELLS} files under {CELL_DIR}', flush=True)
        sys.exit(1)
    cells.sort(key=lambda r: (r['tau'], r['K']))
    NW = cells[0]['n_forward_weeks']
    REF = cells[0]['ref_week']
    eval_weeks = cells[0]['eval_weeks']
    print(f'[agg] loaded {len(cells)}/{N_CELLS} cells from {CELL_DIR}', flush=True)

    # ---- crossover summaries (verbatim logic from the sequential driver) ---- #
    xover_by_K = {}
    for K in K_GRID:
        pts = [(grid[(t, K)]['tau'], grid[(t, K)]['total_detector_value']) for t in TAU_GRID]
        xover_by_K[str(K)] = dict(
            vs_tau=linear_crossover(pts, 0.0),
            vs_labels_per_week=linear_crossover(
                [(grid[(t, K)]['labels_per_week'], grid[(t, K)]['total_detector_value'])
                 for t in TAU_GRID], 0.0),
            total_by_tau={f'{t:.2f}': grid[(t, K)]['total_detector_value'] for t in TAU_GRID},
            best_tau_for_detector=max(
                TAU_GRID, key=lambda t: grid[(t, K)]['total_detector_value']),
            best_total=max(grid[(t, K)]['total_detector_value'] for t in TAU_GRID),
        )
    xover_by_tau = {}
    for tau in TAU_GRID:
        pts = [(grid[(tau, K)]['K'], grid[(tau, K)]['total_detector_value']) for K in K_GRID]
        xover_by_tau[f'{tau:.2f}'] = dict(
            vs_K=linear_crossover(pts, 0.0),
            total_by_K={str(K): grid[(tau, K)]['total_detector_value'] for K in K_GRID},
            best_K_for_detector=max(K_GRID, key=lambda K: grid[(tau, K)]['total_detector_value']),
            best_total=max(grid[(tau, K)]['total_detector_value'] for K in K_GRID),
        )

    winners = sorted(
        [dict(tau=r['tau'], K=r['K'], labels_per_week=r['labels_per_week'],
              total_detector_value=r['total_detector_value']) for r in cells
         if r['total_detector_value'] > 0],
        key=lambda d: d['total_detector_value'], reverse=True)

    out = dict(
        protocol='FQ 41-52, all-180 macro-F1, W16 source, cold balanced LR head, RLLS '
                 'current-week prior (narrow); buys held out of eval. Detector-value '
                 'decomposition per (tau,K): narrow (K labels/flag) vs budget-matched '
                 'no-detector uniform (both constant-rate and timing-matched, same total '
                 'labels/week). NEW wk16 backbone (clip+mask), inf=%s. '
                 'Computed as a SLURM array (one cell/task), aggregated here.' % INFDIR,
        tau_grid=TAU_GRID, K_grid=K_GRID, eval_weeks=eval_weeks,
        n_forward_weeks=NW, ref_week=REF,
        definitions=dict(
            total_detector_value='narrow_fq - uniform_const_fq (does detecting + targeting '
                                 'beat spending the same labels uniformly at constant rate?)',
            temporal_gating_value='uniform_matched_fq - uniform_const_fq (value of WHEN to '
                                  'spend: same labels, narrow timing, uniform within-week)',
            within_week_alloc_value='narrow_fq - uniform_matched_fq (value of targeting the '
                                     'flagged classes within a week vs uniform that week)'),
        grid=cells,
        summary=dict(
            crossover_by_K=xover_by_K,
            crossover_by_tau=xover_by_tau,
            detector_wins_cells=winners,
            note='total_detector_value>0 => detector-gated targeting beats budget-matched '
                 'uniform. Crossovers are linear-interpolated on the swept grid.'),
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT_JSON, 'w'), indent=2)
    print(f'[json] -> {OUT_JSON}', flush=True)

    # ---- figure: detector value vs labels/week, one line per K ------------- #
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        for K in K_GRID:
            xs = [grid[(t, K)]['labels_per_week'] for t in TAU_GRID]
            ys = [grid[(t, K)]['total_detector_value'] for t in TAU_GRID]
            order = np.argsort(xs)
            xs = np.array(xs)[order]; ys = np.array(ys)[order]
            ax.plot(xs, ys, marker='o', label=f'K={K}')
        ax.axhline(0.0, color='k', lw=1, ls='--', alpha=0.7)
        ax.set_xlabel('labels / week (budget)')
        ax.set_ylabel('total detector value  (narrow − uniform_const)')
        ax.set_title('When does the detector help? (wk16, clip+mask)\n'
                     '>0 = detector-gated targeting beats budget-matched uniform')
        ax.legend(title='labels/flag'); ax.grid(alpha=0.3)
        fig.tight_layout()
        OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_FIG, dpi=140)
        print(f'[fig]  -> {OUT_FIG}', flush=True)
    except Exception as e:
        print(f'[fig]  SKIPPED ({e})', flush=True)

    # ---- console summary --------------------------------------------------- #
    print('\n==== detector-value grid (total = narrow - uniform_const) ====')
    print('tau\\K   ' + '   '.join(f'K={K:<2d}' for K in K_GRID))
    for tau in TAU_GRID:
        print(f'{tau:.2f}  ' + '  '.join(
            f'{grid[(tau, K)]["total_detector_value"]:+.4f}' for K in K_GRID))
    print('\ndetector-wins cells (total>0):', winners if winners else 'NONE in swept grid')


if __name__ == '__main__':
    main()
