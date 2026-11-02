#!/usr/bin/env python
"""Collision vs open-space fraction of drifted flows: ArcFace vs CE.

The decisive Part-1 figure. If the ArcFace angular margin pushed drifted flows
out of other applications' regions into open space, the collision bar would
shrink and the open-space bar would grow markedly. It does not: under both
embedders the overwhelming majority of drifted flows land INSIDE another
application's density (a collision, invisible to open-set recognition)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = Path('/home/anatbr/students/noamshakedc/da4etc')
ce = json.load(open(R / 'results/critics/collision_openspace_w16ce.json'))
arc = json.load(open(R / 'results/critics/collision_openspace_w16arc.json'))

labels = ['CE embedder', 'ArcFace embedder']
coll = [ce['micro']['collision_frac'], arc['micro']['collision_frac']]
opn = [ce['micro']['open_frac'], arc['micro']['open_frac']]

fig, ax = plt.subplots(figsize=(7.2, 4.8))
x = np.arange(2)
b1 = ax.bar(x, np.array(coll) * 100, color='#d62728',
            label='collision (inside another application density)')
b2 = ax.bar(x, np.array(opn) * 100, bottom=np.array(coll) * 100, color='#2ca02c',
            label='open space (margin gap, catchable by OSR)')
for i in range(2):
    ax.text(i, coll[i] * 100 / 2, f'{coll[i]*100:.1f}%', ha='center',
            va='center', color='white', fontweight='bold', fontsize=11)
    ax.text(i, coll[i] * 100 + max(opn[i] * 100, 1.5) + 1.0,
            f'open {opn[i]*100:.1f}%', ha='center', va='bottom', fontsize=9,
            color='#2ca02c', fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
ax.set_ylabel('fraction of drifted flows (%)')
ax.set_ylim(0, 108)
ax.set_title('Where drifted flows land: collision vs open space\n'
             'the angular margin does NOT open the space '
             f'(open {opn[0]*100:.1f}% -> {opn[1]*100:.1f}%)')
ax.legend(fontsize=9, loc='lower center')
ax.grid(alpha=0.2, axis='y')
plt.tight_layout()
outdir = R / 'figs/critics'; outdir.mkdir(parents=True, exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(outdir / f'fig_collision_arcface_vs_ce.{ext}', dpi=200,
                bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'[fig] -> {outdir}/fig_collision_arcface_vs_ce.png')
print(f'  CE   collision {coll[0]*100:.1f}%  open {opn[0]*100:.1f}%')
print(f'  Arc  collision {coll[1]*100:.1f}%  open {opn[1]*100:.1f}%')
