#!/usr/bin/env python
"""Section III-B "Per-Application Jumps" figure: discrete STEP vs gradual RAMP.

For a handful of representative degraded applications, plot the per-application
F1 trajectory over the year (Week-16 source, forward weeks 17-52) and overlay:
  - the fitted piecewise-constant STEP (solid)   [k=3: changepoint, pre, post]
  - the fitted linear RAMP (dashed)               [k=2: OLS line]
Both fits are REUSED verbatim from the stored BIC selection in
results/critics/step_vs_ramp_fits.json (produced/validated by
scripts/analysis/e4_step_vs_ramp_sweep.py). The figure shows BOTH outcomes of
the per-application BIC selection: four step-winning apps and two ramp-winning
apps (avast, hicloud-logservice), so the comparison is not one-sided. Across
all 133 degraded apps, step-like ones carry ~80% (0.799) of the lost
macro-F1 mass; 31/133 apps are BIC-selected as ramps.

Panel data: figs/isolation_w16/isolation_scores_cache.npz
Outputs:    figs/finding/fig_step_vs_ramp.{png,pdf}
"""
import json
import os
import sys
from pathlib import Path

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data_utils.cesnet_labels import load_label_mapping

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
OUT = f'{ROOT}/figs_repro'  # REPRO: new-backbone output dir
OFFSET = 15  # remap absolute week 16 (source) -> relative week 1 on the x-axis

# representative degraded apps; onsets spread across the year.
#  First four: step-winning (3 named in the paper: eset-edtd, docker-registry,
#  skype; + alza-logapi as a late-onset step). Last two: ramp-winning
#  (avast, hicloud-logservice) so both BIC outcomes are shown.
# 4 step-winners + 2 ramp-winners, chosen for decisive BIC separation.
APPS = ['docker-registry', 'sukl-erecept', 'airbank-ib',
        'firefox-settings', 'avast', 'apple-weather']


def fit_lin(x, y):
    A = np.vstack([x, np.ones(len(x))]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef  # slope, intercept


def main():
    os.makedirs(OUT, exist_ok=True)
    name2idx, _ = load_label_mapping(Path(DATASET))

    cache = np.load(f'{ROOT}/figs_repro/isolation_scores_cache.npz',
                    allow_pickle=True)
    wk = cache['week_nums']
    F1 = cache['F1_true']
    N = cache['Ntrue']
    ref = cache['f1_ref']
    # per-class sample count at the Week-16 reference (for the x=16 point's color)
    _r16 = np.where(wk == 16)[0]
    Nref = N[_r16[0]] if len(_r16) else np.full(F1.shape[1], np.nan)
    fwd = wk >= 17
    weeks = wk[fwd].astype(float)
    F1f = F1[fwd]
    Nf = N[fwd]
    present = (Nf >= 30) & np.isfinite(F1f)

    fits = {r['cls']: r for r in
            json.load(open(f'{ROOT}/figs_repro/step_vs_ramp_fits.json'))}

    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8,
                         'legend.fontsize': 6.5, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7})

    fig, axes = plt.subplots(3, 2, figsize=(5.4, 6.0), sharey=True)
    C_OBS = '#333333'
    C_STEP = '#2ca02c'   # solid step (green)
    C_RAMP = '#2e6f95'   # dashed ramp

    for ax, app in zip(axes.ravel(), APPS):
        cls = name2idx[app]
        r = fits[cls]
        m = present[:, cls]
        x = weeks[m]
        y = F1f[m, cls]

        # observed (include the Week-16 reference point at x=16 for context);
        # dots colored by each week's sample count RELATIVE to this app's
        # busiest week (1.0 = most flows that year for this app).
        xs_all = np.r_[16, x] - OFFSET
        ys_all = np.r_[ref[cls], y]
        cnts = np.r_[Nref[cls], Nf[m, cls]].astype(float)
        mx = np.nanmax(cnts)
        rel = cnts / mx if mx and np.isfinite(mx) else cnts
        ax.plot(xs_all, ys_all, '-', color=C_OBS, lw=0.8, alpha=0.4,
                zorder=1, label='observed $F_1$')
        # points on top (highest zorder); step/ramp fit lines sit behind them.
        sc = ax.scatter(xs_all, ys_all, c=rel, cmap='magma', s=18,
                        vmin=0, vmax=1, zorder=6,
                        edgecolors='k', linewidths=0.2)

        step_wins = r['step_wins']

        # STEP fit (reused): piecewise-constant pre/post about step_week
        sw = r['step_week']
        pre, post = r['step_pre'], r['step_post']
        xs = np.array([x.min(), sw, sw, x.max()]) - OFFSET
        ys = np.array([pre, pre, post, post])
        # Uniform green step-line width across every panel; the selected fit is
        # conveyed by the ramp-line emphasis and the "... selected" text, not by
        # a thicker/thinner green line.
        ax.plot(xs, ys, '-', color=C_STEP,
                lw=1.9, alpha=0.9,
                zorder=4, label='step fit')

        # RAMP fit (reused parameterization): OLS line over the same weeks
        slope, intercept = fit_lin(x, y)
        xr = np.array([x.min(), x.max()])
        ax.plot(xr - OFFSET, slope * xr + intercept, '--', color=C_RAMP,
                lw=1.1 if step_wins else 1.9,
                alpha=0.65 if step_wins else 1.0,
                zorder=3 if step_wins else 4, label='ramp fit')

        # BIC selection is shown as a single word in each panel title (no
        # in-axes "... selected" annotation).
        if step_wins:
            ax.axvline(sw - OFFSET, color=C_STEP, lw=0.6, ls=':', alpha=0.6, zorder=0)
            title = f'{app} - step fit'
        else:
            title = f'{app} - ramp fit'
        ax.set_title(title, fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(0, 38)
        ax.grid(True, alpha=0.25, lw=0.4)

    for ax in axes[-1, :]:
        ax.set_xlabel('week')
    for ax in axes[:, 0]:
        ax.set_ylabel('per-application $F_1$', fontsize=10)

    axes[2, 0].legend(loc='lower left', frameon=True, framealpha=0.9,
                      handlelength=1.6, borderpad=0.3)

    fig.tight_layout(pad=0.4)
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.030,
                        pad=0.035)
    cbar.set_label('relative flow count', fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    import shutil
    png = f'{OUT}/fig_step_vs_ramp.png'
    fig.savefig(png, dpi=300, bbox_inches='tight')   # PNG-only (no .pdf twin)
    dst = f'{ROOT}/paper/figs/fig_step_vs_ramp.png'
    shutil.copyfile(png, dst)
    print('wrote', png)
    print('copied', dst)
    for app in APPS:
        cls = name2idx[app]
        r = fits[cls]
        m = present[:, cls]
        slope, _ = fit_lin(weeks[m], F1f[m, cls])
        print(f'  {app}: onset week {r["step_week"] - OFFSET}, slope {slope:+.4f}/week, '
              f'step_wins={r["step_wins"]}, drop={r["drop"]:.2f}, '
              f'BIC_gap(lin-step)={r["bic_lin"]-r["bic_step"]:.1f}')


if __name__ == '__main__':
    main()
