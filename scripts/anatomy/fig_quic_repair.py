#!/usr/bin/env python
"""QUICEXT-25 repair, final quarter: per-week 50-app macro-F1 on the repair pool rows.
Repairs (best prior per head, as in b1_repair_summary.md) in categorical colours; the static model and
the weekly retrains are reference lines (neutral ink), not upper bounds. Net heads use the
mean-per-app-recall stopping rule (the rule the class-balanced anchor uses); the accuracy rule is
in the table. Output: figs/anatomy/fig_quic_repair.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
RP = f'{ROOT}/results/anatomy/quic/repair'
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
SER = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']        # categorical slots 1-4, fixed order
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK})


def per_week(files, prior):
    rs = [json.load(open(f'{RP}/{f}')) for f in files if os.path.exists(f'{RP}/{f}')]
    if not rs or any('fq_by_prior' not in r for r in rs):
        return None
    return {w: float(np.mean([r['per_week'][w]['f1'][prior] for r in rs])) for w in rs[0]['per_week']}


def main():
    an = json.load(open(f'{RP}/anchors.json'))
    fq = an['fq_weeks']
    x = np.arange(len(fq))
    series = [('last-layer refit, K = 5', [f'refit_K5_S1_seed{s}_v2.json' for s in range(3)], 'src_frozen'),
              ('last-layer refit, K = max', ['refit_K1000000_S1_seed0_v2.json'], 'src_frozen_unif_s'),
              ('full fine-tune, K = max', ['ft_K1000000_S1_seed0_stopbalacc.json'], 'src_frozen_unif_s'),
              ('scratch, K = max, lr 1e-3', ['scratch_K1000000_S1_seed0_stopbalacc_lr1e-3.json'], 'src_frozen_unif_s')]
    refs = [('weekly retrain, class-balanced + source prior', 'retrainbal_srcprior_pool', (0, (4, 2))),
            ('weekly retrain, unbalanced', 'retrain_pool', (0, (1, 1.5))),
            ('static (source 2024-W41)', 'static_pool', 'solid')]
    fig, ax = plt.subplots(figsize=(6.2, 3.0), facecolor=SURF)
    ax.set_facecolor(SURF)
    for lab, key, ls in refs:
        ax.plot(x, [an['per_week'][w][key] for w in fq], color=INK2 if key != 'static_pool' else INK, lw=1.2, ls=ls,
                label=lab, zorder=2)
    for (lab, files, prior), c in zip(series, SER):
        pw = per_week(files, prior)
        if pw is None:
            continue
        ax.plot(x, [pw[w] for w in fq], color=c, lw=2, marker='o', ms=4, mec=SURF, mew=1, label=lab, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([w.replace('2025-', '') for w in fq])
    ax.set_xlabel('final-quarter week (2025)')
    ax.set_ylabel('50-app macro-F1')
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22), labelcolor=INK)
    fig.tight_layout()
    os.makedirs(f'{ROOT}/figs/anatomy', exist_ok=True)
    fig.savefig(f'{ROOT}/figs/anatomy/fig_quic_repair.png', dpi=300, facecolor=SURF)
    print('wrote figs/anatomy/fig_quic_repair.png')


if __name__ == '__main__':
    main()
