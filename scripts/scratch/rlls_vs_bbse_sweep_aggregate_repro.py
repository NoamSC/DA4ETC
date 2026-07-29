#!/usr/bin/env python
"""AGGREGATE the SLURM-array (tau x K) RLLS-vs-BBSE estimator sweep cells into the
full-grid output + crossover summary + figure.

Merges all results/critics_repro/rlls_vs_bbse_sweep/cell_<idx>.json (written by
scripts/scratch/rlls_vs_bbse_sweep_cell_repro.py, one per array task) into

  results/critics_repro/rlls_vs_bbse_sweep_repro.json   (full grid + summary)
  figs_repro/fig_rlls_vs_bbse_sweep.png                 (rlls-bbse vs labels/week)

Summary per K: the tau where rlls_minus_bbse crosses zero (linear-interpolated on the
swept grid) and the list of cells where RLLS wins (rlls_minus_bbse > 0). Mirrors the
detector-help aggregator's structure; here the crossed quantity is the estimator gap.

RUN (CPU-only, 1 CPU):
  python scripts/scratch/rlls_vs_bbse_sweep_aggregate_repro.py
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')

INFDIR = 'results/inference/cesnet_mm_repro_w16_vanilla'
CELL_DIR = ROOT / 'results/critics_repro/rlls_vs_bbse_sweep'
OUT_JSON = ROOT / 'results/critics_repro/rlls_vs_bbse_sweep_repro.json'
OUT_FIG = ROOT / 'figs_repro/fig_rlls_vs_bbse_sweep.png'

TAU_GRID = [0.05, 0.10, 0.15, 0.22, 0.30, 0.40]
K_GRID = [1, 2, 5, 10]
N_CELLS = len(TAU_GRID) * len(K_GRID)


def linear_crossover(pairs, target=0.0):
    """Given [(x, y), ...], find x where y crosses `target`. Returns list of
    (x_cross, direction). Same routine as the detector-help aggregator."""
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

    # ---- per-K crossover of rlls_minus_bbse vs tau ------------------------- #
    xover_by_K = {}
    for K in K_GRID:
        pts_tau = [(grid[(t, K)]['tau'], grid[(t, K)]['rlls_minus_bbse']) for t in TAU_GRID]
        pts_lbl = [(grid[(t, K)]['labels_per_week'], grid[(t, K)]['rlls_minus_bbse'])
                   for t in TAU_GRID]
        gap_by_tau = {f'{t:.2f}': grid[(t, K)]['rlls_minus_bbse'] for t in TAU_GRID}
        rlls_wins_taus = [t for t in TAU_GRID if grid[(t, K)]['rlls_minus_bbse'] > 0]
        xover_by_K[str(K)] = dict(
            zero_crossing_vs_tau=linear_crossover(pts_tau, 0.0),
            zero_crossing_vs_labels_per_week=linear_crossover(pts_lbl, 0.0),
            gap_by_tau=gap_by_tau,
            best_tau_for_rlls=max(TAU_GRID, key=lambda t: grid[(t, K)]['rlls_minus_bbse']),
            best_gap=max(grid[(t, K)]['rlls_minus_bbse'] for t in TAU_GRID),
            rlls_wins_taus=rlls_wins_taus,
        )

    # ---- per-tau crossover of rlls_minus_bbse vs K ------------------------- #
    xover_by_tau = {}
    for tau in TAU_GRID:
        pts_K = [(grid[(tau, K)]['K'], grid[(tau, K)]['rlls_minus_bbse']) for K in K_GRID]
        gap_by_K = {str(K): grid[(tau, K)]['rlls_minus_bbse'] for K in K_GRID}
        rlls_wins_Ks = [K for K in K_GRID if grid[(tau, K)]['rlls_minus_bbse'] > 0]
        xover_by_tau[f'{tau:.2f}'] = dict(
            zero_crossing_vs_K=linear_crossover(pts_K, 0.0),
            gap_by_K=gap_by_K,
            best_K_for_rlls=max(K_GRID, key=lambda K: grid[(tau, K)]['rlls_minus_bbse']),
            best_gap=max(grid[(tau, K)]['rlls_minus_bbse'] for K in K_GRID),
            rlls_wins_Ks=rlls_wins_Ks,
        )

    rlls_wins = sorted(
        [dict(tau=r['tau'], K=r['K'], labels_per_week=r['labels_per_week'],
              rlls_fq=r['rlls_fq'], bbse_fq=r['bbse_fq'],
              rlls_minus_bbse=r['rlls_minus_bbse']) for r in cells
         if r['rlls_minus_bbse'] > 0],
        key=lambda d: d['rlls_minus_bbse'], reverse=True)

    out = dict(
        protocol='FQ 41-52, all-180 macro-F1, W16 source, cold balanced LR head, '
                 'buys held out. Per (tau,K): rlls_fq = RLLS both stages (RLLS detection '
                 'panel at tau + RLLS current-week prior, K labels/flag) vs bbse_fq = BBSE '
                 'both stages (BBSE detection panel count-matched to RLLS flag count + '
                 'BBSE-hard prior, same K). rlls_minus_bbse>0 => RLLS wins. Reproduces '
                 'tau=0.10,K=10: rlls=0.773 bbse=0.785 (-0.012). NEW wk16 backbone '
                 '(clip+mask), inf=%s. Computed as a SLURM array (one cell/task), '
                 'aggregated here.' % INFDIR,
        tau_grid=TAU_GRID, K_grid=K_GRID, eval_weeks=eval_weeks,
        n_forward_weeks=NW, ref_week=REF,
        definitions=dict(
            rlls_fq='RLLS both stages: RLLS detection @tau + RLLS current-week prior',
            bbse_fq='BBSE both stages: BBSE detection count-matched to RLLS flags + '
                    'BBSE-hard current-week prior',
            rlls_minus_bbse='rlls_fq - bbse_fq (positive => RLLS estimator wins the cell)'),
        grid=cells,
        summary=dict(
            crossover_by_K=xover_by_K,
            crossover_by_tau=xover_by_tau,
            rlls_wins_cells=rlls_wins,
            note='rlls_minus_bbse>0 => RLLS beats BBSE for MEDIC repair at that (tau,K). '
                 'Crossovers linear-interpolated on the swept grid. Companion to the '
                 'detector-help sweep.'),
    )
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT_JSON, 'w'), indent=2)
    print(f'[json] -> {OUT_JSON}', flush=True)

    # ---- figure: rlls_minus_bbse vs labels/week, one line per K ------------ #
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        for K in K_GRID:
            xs = [grid[(t, K)]['labels_per_week'] for t in TAU_GRID]
            ys = [grid[(t, K)]['rlls_minus_bbse'] for t in TAU_GRID]
            order = np.argsort(xs)
            xs = np.array(xs)[order]; ys = np.array(ys)[order]
            ax.plot(xs, ys, marker='o', label=f'K={K}')
        ax.axhline(0.0, color='k', lw=1, ls='--', alpha=0.7)
        ax.set_xlabel('labels / week (budget)')
        ax.set_ylabel('rlls_fq − bbse_fq  (>0 = RLLS wins)')
        ax.set_title('Where does RLLS beat BBSE for MEDIC repair? (wk16, clip+mask)\n'
                     '>0 = RLLS both-stages beats BBSE both-stages')
        ax.legend(title='labels/flag'); ax.grid(alpha=0.3)
        fig.tight_layout()
        OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_FIG, dpi=140)
        print(f'[fig]  -> {OUT_FIG}', flush=True)
    except Exception as e:
        print(f'[fig]  SKIPPED ({e})', flush=True)

    # ---- console summary --------------------------------------------------- #
    print('\n==== rlls_minus_bbse grid (rlls_fq - bbse_fq; >0 = RLLS wins) ====')
    print('tau\\K   ' + '   '.join(f'K={K:<2d}' for K in K_GRID))
    for tau in TAU_GRID:
        print(f'{tau:.2f}  ' + '  '.join(
            f'{grid[(tau, K)]["rlls_minus_bbse"]:+.4f}' for K in K_GRID))
    print('\nRLLS-wins cells (rlls_minus_bbse>0):',
          rlls_wins if rlls_wins else 'NONE in swept grid')


if __name__ == '__main__':
    main()
