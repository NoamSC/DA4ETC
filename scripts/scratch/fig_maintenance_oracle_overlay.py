#!/usr/bin/env python
"""Updated maintenance figure: the oracle detection/repair ceilings (R1/R2/R3)
overlaid on the canonical maintenance lines. R1/R2/R3 + untouched/retrain/flat
come from the fork's internally-consistent run (results/critics/oracle_ceiling_dar.json);
MEDIC (ours) is grafted from the canonical maintenance metrics (same protocol).
Interim: only weeks with oracle data are plotted. New file, distinct output path."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
orc = json.load(open(ROOT / 'results/critics/oracle_ceiling_dar.json'))
can = json.load(open(ROOT / 'figs/repair/maintenance_p2_metrics.json'))['per_week']

wk = sorted(int(w) for w in orc['R1_oracle_oracle'])
def series(d):
    return [d.get(str(w), np.nan) for w in wk]

def can_series(name):
    dd = can[name]
    return [dd.get(str(w), np.nan) for w in wk]

def last5(y):
    v = [x for x in y[-5:] if x == x]
    return np.mean(v) if v else np.nan

# (label, y, color, linestyle, linewidth, zorder)
lines = [
    ('Retrain weekly',                 series(orc['retrain']),           '#8a8a8a', '--', 2.0, 3),
    ('R1  oracle det + oracle repair', series(orc['R1_oracle_oracle']),  '#8e44ad', '--', 2.4, 5),
    ('Flat weekly labeling',           series(orc['flat']),              '#16a085', '-',  2.0, 4),
    ('MEDIC (ours)',                   can_series('MEDIC (ours)'),       '#145a32', ':',  2.6, 5),
    ('R3  our det + oracle repair',    series(orc['R3_ourdet_oracle']),  '#e08214', '-',  1.8, 4),
    ('R2  oracle det + our K-shot',    series(orc['R2_oracle_ourrepair']),'#8c510a', '-', 1.8, 4),
    ('Untouched model',                series(orc['untouched']),         '#c0392b', '-',  1.8, 3),
]

fig, ax = plt.subplots(figsize=(9.2, 5.6))
for lab, y, c, ls, lw, z in lines:
    ax.plot(wk, y, ls, color=c, lw=lw, zorder=z,
            marker='o' if lab.startswith(('R1', 'R2', 'R3')) else None, ms=3,
            label=f'{lab}   (last-5wk {last5(y):.3f})')

ax.axvspan(41, wk[-1] + 0.4, color='#f4d03f', alpha=0.10, zorder=0)
ax.text(41.1, ax.get_ylim()[0] + 0.01, 'final quarter\n(incomplete)', fontsize=7.5,
        color='#7d6608', va='bottom')
ax.set_xlabel('Week of 2022')
ax.set_ylabel('Macro-$F_1$ (180 applications)')
ax.set_title('Maintenance with oracle detection / repair ceilings  '
             f'(interim: weeks {wk[0]}–{wk[-1]})', fontsize=12, fontweight='bold')
ax.grid(alpha=0.3)
ax.legend(fontsize=8.2, loc='lower left', framealpha=0.92, ncol=1)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(ROOT / f'figs/repair/fig_maintenance_oracle_ceilings_interim.{ext}',
                dpi=200 if ext == 'png' else None)
print('weeks:', wk[0], '-', wk[-1], f'({len(wk)})')
for lab, y, *_ in lines:
    print(f'{lab:34s} last5={last5(y):.4f}')
print('saved -> figs/repair/fig_maintenance_oracle_ceilings_interim.png|pdf')
