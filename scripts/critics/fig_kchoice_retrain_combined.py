#!/usr/bin/env python
"""Combined appendix figure: the budget knob (K-crossover) and the cost of
retraining, overlaid on ONE common axis -- labeled flows per week. MEDIC's
budget is per-week; the from-scratch retrain is a WEEKLY retrain (each week
trained on its own week), so its per-event flows are per-week flows too, and
both sit on the same axis. Shows MEDIC reaching ~0.72 at a few hundred flows/wk
while retraining from scratch needs ~86k/wk to match and full data (~5.3M/wk,
the oracle) to top out.

MEDIC curves: medic_k_crossover.json (full 12-wk FQ). Retrain curve + oracle:
retrain_budget_curve.json (5-wk FQ subset, ~0.01 below full FQ). Weekly retrain
is the most favorable cadence for retraining (freshest possible model).
OUT: figs/critics/fig_kchoice_retrain_combined.{png,pdf}
     paper/figs/appendix/fig_kchoice_retrain_combined.png
"""
import json, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

# single IEEE column: wide aspect + readable fonts; legend goes BELOW the axes
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 9, 'legend.fontsize': 7,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')

# ---- budget knob (K-crossover), MEDIC per-week budget ---------------------- #
kc = json.load(open(ROOT / 'results/critics/medic_k_crossover.json'))
Ks = [1, 2, 5, 10, 25, 50, 100]                 # K>=250 hits the availability cap
r = kc['results']
budget = [r[str(k)]['flat_budget'] for k in Ks]
narrow = [r[str(k)]['medic'] for k in Ks]
wide = [r[str(k)]['flat'] for k in Ks]
UNTOUCHED = 0.573                                # full-FQ untouched anchor

# ---- retrain-from-scratch, weekly cadence (flows/event == flows/week) ------ #
rc = json.load(open(ROOT / 'results/critics/retrain_budget_curve.json'))
pb = rc['per_budget']; Ns = sorted(int(k) for k in pb)
rx = [pb[str(k)]['mean_train_rows_per_event'] for k in Ns]   # weekly labeled flows
ry = [pb[str(k)]['fq_macro_f1'] for k in Ns]
ORACLE_X, ORACLE_Y = 5_317_227, rc['refs_subset']['oracle']  # full week ~5.3M/wk

fig, ax = plt.subplots(figsize=(4.8, 3.1))
ax.axhline(UNTOUCHED, color='#c0392b', ls=':', lw=1.2, label=f'Static {UNTOUCHED:.3f}')
# MEDIC family (the budget knob)
ax.plot(budget, narrow, '-o', color='#145a32', lw=1.6, ms=4, label='MEDIC-narrow (ours)')
ax.plot(budget, wide, '-s', color='#16a085', lw=1.4, ms=4, label='MEDIC-wide (ours)')
for k, b, yv in zip(Ks, budget, narrow):          # label endpoints + operating point only
    if k in (1, 10, 100):
        ax.annotate(f'K={k}', (b, yv), textcoords='offset points', xytext=(0, 6),
                    ha='center', fontsize=5.6, color='#145a32')
# retrain from scratch + full-data oracle endpoint
ax.plot(rx, ry, '-o', color='#8e44ad', lw=1.8, ms=5, zorder=5, label='Retrain from scratch (weekly)')
ax.plot([rx[-1], ORACLE_X], [ry[-1], ORACLE_Y], '--', color='#8e44ad', lw=1.2, alpha=0.7)
ax.plot([ORACLE_X], [ORACLE_Y], '*', color='#7f8c8d', ms=12, zorder=6,
        label=f'Retrain, full week (oracle) {ORACLE_Y:.3f}')
for xi, yi, n in zip(rx, ry, Ns):                 # label endpoints + crossover only
    if n in (500, 2000):
        ax.annotate(f'{n}/app', (xi, yi), textcoords='offset points', xytext=(3, -11),
                    ha='left', fontsize=5.6, color='#5b2c6f')

ax.set_xscale('log')
ax.set_xlabel('Labeled flows per week (log scale)')
ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps)')
ax.set_ylim(0.54, 0.83)
ax.grid(alpha=0.3, which='both')
# legend below the axes so it never covers the curves
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.20), ncol=2,
          frameon=False, handlelength=1.8, columnspacing=1.4)
plt.tight_layout()
for p in (ROOT / 'figs/critics/fig_kchoice_retrain_combined.png',
          ROOT / 'figs/critics/fig_kchoice_retrain_combined.pdf',
          ROOT / 'paper/figs/appendix/fig_kchoice_retrain_combined.png'):
    os.makedirs(p.parent, exist_ok=True)
    fig.savefig(p, dpi=200, bbox_inches='tight'); print('->', os.path.relpath(p, ROOT))
