#!/usr/bin/env python
"""Appendix figure: from-scratch retrain macro-F1 vs labeled flows per application
(log x), with both MEDIC operating points as references. Same 5 FQ weeks, same
p2 protocol, so retrain and MEDIC are directly comparable.
OUT: figs/critics/fig_retrain_cost_curve.{png,pdf}
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
d = json.load(open(ROOT / 'results/critics/retrain_budget_curve.json'))
pb = d['per_budget']
Ns = sorted(int(k) for k in pb)
x = [int(k) for k in map(str, Ns)]                      # labeled flows per application
y = [pb[str(k)]['fq_macro_f1'] for k in Ns]
ref = d['refs_subset']
mn, mw, dep, orc = ref['medic_narrow'], ref['medic_wide'], ref['deployed'], ref['oracle']

fig, ax = plt.subplots(figsize=(6.6, 4.4))
# reference levels
ax.axhline(orc, color='#95a5a6', ls='--', lw=1.3, label=f'Retrain, full week (oracle) {orc:.3f}')
ax.axhline(mw, color='#16a085', ls='-', lw=1.6, label=f'MEDIC-wide {mw:.3f}')
ax.axhline(mn, color='#145a32', ls='-', lw=1.6, label=f'MEDIC-narrow {mn:.3f}')
ax.axhline(dep, color='#c0392b', ls=':', lw=1.3, label=f'Untouched model {dep:.3f}')
# retrain-from-scratch curve
ax.plot(x, y, '-o', color='#8e44ad', lw=2.2, ms=7, zorder=5,
        label='Retrain from scratch')
for xi, yi in zip(x, y):
    ax.annotate(f'{yi:.3f}', (xi, yi), textcoords='offset points',
                xytext=(0, 8), ha='center', fontsize=8, color='#5b2c6f')

ax.set_xscale('log')
ax.set_xticks(x); ax.set_xticklabels([str(n) for n in x])
ax.set_xlabel('Labeled flows per application')
ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps)')
ax.set_ylim(0.53, 0.83)
ax.grid(alpha=0.3, which='both')
ax.legend(fontsize=8, loc='lower right', framealpha=0.92)
plt.tight_layout()
for ext in ('png', 'pdf'):
    p = ROOT / f'figs/critics/fig_retrain_cost_curve.{ext}'
    fig.savefig(p, dpi=200); print('->', p)
