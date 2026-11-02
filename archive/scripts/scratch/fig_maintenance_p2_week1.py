#!/usr/bin/env python
"""Appendix-E single-panel maintenance figure for the WEEK-1 reference regime
(evaluation weeks cross the documented week-10 exporter change). The MEDIC
family (deployed / MEDIC-narrow / MEDIC-wide / weekly retrain) is taken from the
CANONICAL json results/critics/medic_fullrlls_maintenance_w1.json (same P2
all-180 macro-F1 protocol as Fig. 5, whose w16 summary reproduces the paper
headline numbers). DANN and CoTTA are computed on the same vanilla subsample.
Output: figs/repair/fig_maintenance_p2_week1.{png,pdf}."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
N = 180
VAN = 'results/inference_auditfix/week_1_vanilla_bs64'
REF = 1


def p2(t, p):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = t == c, p == c
        tp = int(np.sum(tm & pm)); d = 2 * tp + int(np.sum(~tm & pm)) + int(np.sum(tm & ~pm))
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


# ---- canonical MEDIC-family curves (deployed / narrow / wide / retrain) ----
cj = json.load(open(ROOT / 'results/critics/medic_fullrlls_maintenance_w1.json'))['per_week']
def jcurve(key):
    return {int(w): cj[key][w] for w in cj[key]}
canon = {'Untouched model': jcurve('deployed'),
         'MEDIC-narrow (ours)': jcurve('medic'),
         'MEDIC-wide (ours)': jcurve('flat'),
         'Retrain weekly': jcurve('retrain')}

# ---- DANN / CoTTA on the same vanilla subsample ----
van_dir = ROOT / VAN
weeks = sorted(int(f.name[10:12]) for f in van_dir.glob('WEEK-2022-*.npz')
               if int(f.name[10:12]) > REF)
subs = {}
for w in weeks:
    v = np.load(van_dir / f'WEEK-2022-{w:02d}.npz')
    subs[w] = (v['true_labels'], v['embedding_indices'] if 'embedding_indices' in v.files else None)


def cdir(d):
    out = {}
    for w in weeks:
        p = ROOT / d / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        z = np.load(p); t_v, sub = subs[w]
        t, pr = z['true_labels'], z['pred_labels']
        if sub is not None and len(t) == len(t_v) and np.array_equal(t, t_v):
            t, pr = t[sub], pr[sub]
        out[w] = p2(t, pr)
    return out


curves = dict(canon)
curves['DANN'] = cdir('results/inference/dann_fwd_w01_diagonal')
curves['CoTTA'] = cdir('results/inference_auditfix/week_1_cotta_bs256')

STYLE = {'Retrain weekly': dict(ls='--', color='#95a5a6', lw=1.4),
         'DANN': dict(ls='-', color='#2980b9', lw=1.6),
         'CoTTA': dict(ls='-', color='#e67e22', lw=1.3),
         'Untouched model': dict(ls='-', color='#c0392b', lw=1.9),
         'MEDIC-wide (ours)': dict(ls='-', color='#16a085', lw=1.8),
         'MEDIC-narrow (ours)': dict(ls='-', color='#145a32', lw=2.3, marker='o', ms=3)}
ORDER = ['Retrain weekly', 'MEDIC-narrow (ours)', 'MEDIC-wide (ours)',
         'DANN', 'CoTTA', 'Untouched model']

fig, ax = plt.subplots(figsize=(6.4, 3.9))
for name in ORDER:
    c = curves[name]
    ws = sorted(w for w in c if np.isfinite(c[w]))
    if ws:
        ax.plot(ws, [c[w] for w in ws], label=name, **STYLE[name])
ax.axvline(10, color='0.4', ls=':', lw=1.0)
ax.annotate('week-10\nexporter change', xy=(10.3, 0.47), xytext=(14.5, 0.44),
            fontsize=8, color='0.35', ha='left', va='center',
            arrowprops=dict(arrowstyle='->', color='0.5', lw=0.8))
ax.set_xlabel('Week of 2022')
ax.set_ylabel('Macro-$F_1$ (180 applications)')
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc='lower left', framealpha=0.9, ncol=2)
plt.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(ROOT / f'figs/repair/fig_maintenance_p2_week1.{ext}',
                dpi=200 if ext == 'png' else None)
print('saved fig_maintenance_p2_week1 with MEDIC-wide; FQ narrow/wide:',
      round(np.mean([curves['MEDIC-narrow (ours)'][w] for w in range(40, 53) if w in curves['MEDIC-narrow (ours)']]), 3),
      round(np.mean([curves['MEDIC-wide (ours)'][w] for w in range(40, 53) if w in curves['MEDIC-wide (ours)']]), 3))
