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

# representative degraded apps; onsets spread across the year.
#  First four: step-winning (3 named in the paper: eset-edtd, docker-registry,
#  skype; + alza-logapi as a late-onset step). Last two: ramp-winning
#  (avast, hicloud-logservice) so both BIC outcomes are shown.
APPS = ['eset-edtd', 'docker-registry', 'skype',
        'alza-logapi', 'avast', 'hicloud-logservice']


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

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.6), sharey=True)
    C_OBS = '#333333'
    C_STEP = '#d1495b'   # solid step
    C_RAMP = '#2e6f95'   # dashed ramp

    for ax, app in zip(axes.ravel(), APPS):
        cls = name2idx[app]
        r = fits[cls]
        m = present[:, cls]
        x = weeks[m]
        y = F1f[m, cls]

        # observed (include the Week-16 reference point at x=16 for context)
        ax.plot(np.r_[16, x], np.r_[ref[cls], y], '-', color=C_OBS,
                lw=0.8, alpha=0.5, zorder=1)
        ax.plot(np.r_[16, x], np.r_[ref[cls], y], 'o', color=C_OBS,
                ms=2.4, zorder=2, label='observed $F_1$')

        step_wins = r['step_wins']

        # STEP fit (reused): piecewise-constant pre/post about step_week
        sw = r['step_week']
        pre, post = r['step_pre'], r['step_post']
        xs = np.array([x.min(), sw, sw, x.max()])
        ys = np.array([pre, pre, post, post])
        ax.plot(xs, ys, '-', color=C_STEP,
                lw=1.9 if step_wins else 1.1,
                alpha=1.0 if step_wins else 0.65,
                zorder=4 if step_wins else 3, label='step fit')

        # RAMP fit (reused parameterization): OLS line over the same weeks
        slope, intercept = fit_lin(x, y)
        xr = np.array([x.min(), x.max()])
        ax.plot(xr, slope * xr + intercept, '--', color=C_RAMP,
                lw=1.1 if step_wins else 1.9,
                alpha=0.65 if step_wins else 1.0,
                zorder=3 if step_wins else 4, label='ramp fit')

        if step_wins:
            ax.axvline(sw, color=C_STEP, lw=0.6, ls=':', alpha=0.6, zorder=0)
            title = f'{app} (jump wk {sw})'
            sel, c_sel = 'step fit selected', C_STEP
        else:
            title = f'{app} (slope {slope:+.3f}/wk)'
            sel, c_sel = 'ramp fit selected', C_RAMP
        ax.set_title(title)
        ax.text(0.97, 0.95, sel, transform=ax.transAxes, ha='right',
                va='top', fontsize=6.2, color=c_sel, style='italic')
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(15, 53)
        ax.grid(True, alpha=0.25, lw=0.4)

    for ax in axes[-1, :]:
        ax.set_xlabel('time [weeks]')
    for ax in axes[:, 0]:
        ax.set_ylabel('per-application $F_1$')

    axes[0, 0].legend(loc='lower left', frameon=True, framealpha=0.9,
                      handlelength=1.6, borderpad=0.3)

    fig.tight_layout(pad=0.4)
    png = f'{OUT}/fig_step_vs_ramp.png'
    pdf = f'{OUT}/fig_step_vs_ramp.pdf'
    fig.savefig(png, dpi=300, bbox_inches='tight')
    fig.savefig(pdf, bbox_inches='tight')
    print('wrote', png)
    print('wrote', pdf)
    for app in APPS:
        cls = name2idx[app]
        r = fits[cls]
        m = present[:, cls]
        slope, _ = fit_lin(weeks[m], F1f[m, cls])
        print(f'  {app}: onset wk {r["step_week"]}, slope {slope:+.4f}/wk, '
              f'step_wins={r["step_wins"]}, drop={r["drop"]:.2f}, '
              f'BIC_gap(lin-step)={r["bic_lin"]-r["bic_step"]:.1f}')


if __name__ == '__main__':
    main()
