#!/usr/bin/env python
"""Appendix figure: full two-mode distribution of 10-90% transition widths on the paper
backbone (new MM, week-16 source, degraded apps drop > 0.15), split by the per-app BIC
choice (step vs ramp). PNG only. Output: figs/anatomy/fig_width_distribution.png"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
r = json.load(open(f'{ROOT}/figs_repro/step_vs_ramp_fits.json'))
t = np.array([x['trans_weeks_10_90'] for x in r], float)
s = np.array([x['step_wins'] for x in r])
LO, HI = 0.05, 200.0
tc = np.clip(t, LO, HI)
bins = np.logspace(np.log10(LO), np.log10(HI), 25)
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
C = {'step': '#2a78d6', 'ramp': '#eb6834'}
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.1), sharex=True, sharey=True, facecolor=SURF)
for ax, key, sel in ((axes[0], 'step', s), (axes[1], 'ramp', ~s)):
    ax.set_facecolor(SURF)
    h, e = np.histogram(tc[sel], bins=bins)
    ax.bar(e[:-1], h, width=np.diff(e) * 0.85, align='edge', color=C[key], edgecolor=SURF, linewidth=0.5)
    med = float(np.median(t[sel]))
    ax.axvline(med, color=INK, lw=1, ls=(0, (3, 2)))
    lab = 'Step-like' if key == 'step' else 'Ramp-like'
    ax.set_title(f'{lab} apps (n={int(sel.sum())})', loc='left', fontsize=7.5, color=INK, pad=2)
    ax.text(med * 1.12, 17, f'median\n{med:.1f} wk', color=INK2, fontsize=7, va='top')
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_ylabel('apps')
axes[1].set_xscale('log')
axes[1].set_xlabel('10-90% transition width (weeks, log scale)')
axes[1].set_xticks([0.1, 1, 10, 100])
axes[1].set_xticklabels(['0.1', '1', '10', '100'])
fig.tight_layout(h_pad=0.4)
os.makedirs(f'{ROOT}/figs/anatomy', exist_ok=True)
fig.savefig(f'{ROOT}/figs/anatomy/fig_width_distribution.png', dpi=300, facecolor=SURF)
print('n', len(t), 'step median', np.median(t[s]), 'ramp median', np.median(t[~s]),
      'clipped low', int((t < LO).sum()), 'clipped high', int((t > HI).sum()))
