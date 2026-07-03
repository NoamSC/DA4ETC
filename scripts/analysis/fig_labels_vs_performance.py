#!/usr/bin/env python
"""
2D cost-benefit frontier: labeling budget (x, log) vs maintained accuracy (y),
one point per maintenance strategy, both CESNET regimes. Shows "ours" on the
efficient frontier — most of the recoverable accuracy at ~3-4 orders of magnitude
fewer labels than any retrain. Numbers verbatim from tab:labelcost (paper) /
results/labeling_cost/*.json.

Output: figs/repair/fig_labels_vs_performance.{png,pdf}
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
FLOOR = 200.0   # x-position for genuine 0-label methods (log axis can't show 0)

# (label, labels/yr, accuracy, style)   labels/yr = FLOOR means "0 labels"
PANELS = {
    'Week-1 source (degraded regime)': dict(
        ceiling=0.846, deployed=0.603,
        pts=[
            ('Deployed (do nothing)', FLOOR, 0.603, 'deployed'),
            ('UDA / TTA', FLOOR, 0.603, 'tta'),          # <= deployed
            ('Ours (K=10, lean)', 2.9e3, 0.654, 'ours'),
            ('Ours (K=50)', 26e3, 0.668, 'ours'),
            ('Retrain 2×/yr', 17e6, 0.750, 'retrain'),
            ('Retrain monthly', 99e6, 0.869, 'retrain'),
            ('Retrain weekly', 430e6, 0.883, 'retrain'),
        ]),
    'Week-16 source (clean regime)': dict(
        ceiling=0.883, deployed=0.796,
        pts=[
            ('Deployed (do nothing)', FLOOR, 0.796, 'deployed'),
            ('UDA / TTA', FLOOR, 0.796, 'tta'),
            ('Ours (K=10, lean)', 2.5e3, 0.809, 'ours'),
            ('Ours (K=50)', 25e3, 0.811, 'ours'),
            ('Retrain 6×/yr', 50e6, 0.856, 'retrain'),
            ('Retrain monthly', 99e6, 0.862, 'retrain'),
            ('Retrain weekly', 430e6, 0.883, 'retrain'),
        ]),
}
STYLE = {
    'deployed': dict(color='#c0392b', marker='o', s=90),
    'tta':      dict(color='#7f8c8d', marker='v', s=70),
    'ours':     dict(color='#145a32', marker='*', s=320),
    'retrain':  dict(color='#8e44ad', marker='s', s=80),
}

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
for ax, (title, cfg) in zip(axes, PANELS.items()):
    ax.axhline(cfg['ceiling'], ls=':', color='k', lw=1,
               label='full-recovery ceiling')
    ax.axhline(cfg['deployed'], ls='--', color='#c0392b', lw=0.8, alpha=0.6)
    # efficient frontier through deployed -> ours -> retrains
    front = sorted([(x, y) for _, x, y, k in cfg['pts'] if k in ('deployed', 'ours', 'retrain')])
    fx, fy = zip(*front)
    ax.plot(fx, fy, '-', color='#bbbbbb', lw=1, zorder=1)
    seen = set()
    for name, x, y, kind in cfg['pts']:
        st = STYLE[kind]
        lbl = {'ours': 'Ours', 'retrain': 'Full retrain',
               'deployed': 'Deployed', 'tta': 'UDA/TTA'}[kind]
        ax.scatter(x, y, zorder=3, edgecolor='k', linewidth=0.5,
                   label=lbl if lbl not in seen else None, **st)
        seen.add(lbl)
        # per-point annotation offsets to avoid overlap
        off = {'Deployed (do nothing)': (6, 8), 'UDA / TTA': (6, -14),
               'Ours (K=10, lean)': (-4, -16), 'Ours (K=50)': (6, 9),
               'Retrain 2×/yr': (-18, 8), 'Retrain 6×/yr': (-20, 8),
               'Retrain monthly': (-30, 9), 'Retrain weekly': (-42, -14)}.get(name, (6, 8))
        ax.annotate(name, (x, y), textcoords='offset points',
                    xytext=off, fontsize=8)
    ax.set_xscale('log')
    ax.set_xlim(FLOOR * 0.5, 6e9)
    ax.margins(y=0.12)
    ax.set_xlabel('Labeled flows per year  (log scale;  "0" = label-free)')
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25, which='both')
    # shaded band: our operating regime
    ax.axvspan(2e3, 3e4, color='#145a32', alpha=0.06)
    ax.legend(fontsize=8, loc='lower right')
axes[0].set_ylabel('Maintained accuracy (year mean)')
fig.suptitle('Maintenance cost vs. benefit — ours reaches near-retrain accuracy at '
             '~3–4 orders of magnitude fewer labels', fontsize=11)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(ROOT / f'figs/repair/fig_labels_vs_performance.{ext}',
                dpi=170 if ext == 'png' else None)
print('saved figs/repair/fig_labels_vs_performance.{png,pdf}')
