#!/usr/bin/env python
"""Re-plot the MEDIC-narrow vs MEDIC-wide K-crossover figure (Appendix C,
fig:kchoice) from the tracked sweep results, with the paper's "family" legend.

IN : results/critics/medic_k_crossover.json  (produced by
     scripts/analysis/medic_k_crossover.py; the expensive sweep lives there)
OUT: figs/critics/fig_medic_k_crossover_family.png
     paper/figs/appendix/fig_medic_k_crossover_family.png

This is plotting-only: it reproduces the figure from the committed JSON, so it
does not re-run the maintenance sweep. x-axis is the weekly label budget
(= K * mean flagged apps/week, stored per-K as ``flat_budget``); MEDIC-wide is
handed that same budget at each point.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'results/critics/medic_k_crossover.json')

d = json.load(open(SRC))
Ks = d['Ks']
r = d['results']
budget = [r[str(k)]['flat_budget'] for k in Ks]       # weekly label budget
narrow = [r[str(k)]['medic'] for k in Ks]             # MEDIC-narrow (targeted)
wide = [r[str(k)]['flat'] for k in Ks]                # MEDIC-wide (budget-matched)
xover = r[str(d['crossover_K'])]['flat_budget'] if d.get('crossover_K') else None

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(budget, narrow, '-o', color='#145a32', lw=2.0, label='MEDIC-narrow (ours)')
ax.plot(budget, wide, '-s', color='#16a085', lw=1.8, label='MEDIC-wide (ours)')
if xover:
    ax.axvline(xover, ls=':', color='#7f8c8d', lw=1.2,
               label=f'crossover $\\approx${xover} labels/wk')
ax.set_xscale('log')
ax.set_xlabel('Weekly label budget')
ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps)')
ax.set_title('W16 source: MEDIC-narrow vs. budget-matched MEDIC-wide')
ax.grid(alpha=0.3, which='both')
ax.legend(fontsize=9, loc='lower left')
plt.tight_layout()

outs = [os.path.join(ROOT, 'figs/critics/fig_medic_k_crossover_family.png'),
        os.path.join(ROOT, 'paper/figs/appendix/fig_medic_k_crossover_family.png')]
for o in outs:
    os.makedirs(os.path.dirname(o), exist_ok=True)
    fig.savefig(o, dpi=200)
    print('[fig] ->', os.path.relpath(o, ROOT))
