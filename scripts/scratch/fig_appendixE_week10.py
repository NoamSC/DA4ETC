#!/usr/bin/env python
"""Appendix-E combined figure for the week-1 reference regime (crosses the
week-10 exporter change), TWO stacked panels sharing one x-axis so the week
ticks line up:
  top    = feature-vs-application-distribution decomposition (from the ref-1
           metrics cache: macro=real, corrected=feature-only, synthetic=label-only)
  bottom = maintenance (canonical medic_fullrlls_maintenance_w1.json for
           deployed/MEDIC-narrow/MEDIC-wide/retrain + DANN/CoTTA on the
           vanilla subsample).
Output: figs/repair/fig_appendixE_week10.{png,pdf}."""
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

# ---------- top panel: decomposition from the ref-1 metrics cache ----------
dc = np.load(ROOT / 'results/inference/week_1_inference/metrics_cache_ref1_grid9.npz',
             allow_pickle=False)
wn = dc['week_nums']
m = wn >= 2
dw = wn[m]
baseline = float(dc['baseline_f1'])
real = dc['macro_f1s'][m]
feat = dc['corrected_f1s'][m]
lab = dc['synthetic_f1s'][m]

# ---------- bottom panel: canonical MEDIC family + DANN/CoTTA ----------
cj = json.load(open(ROOT / 'results/critics/medic_fullrlls_maintenance_w1.json'))['per_week']
jc = lambda k: {int(w): cj[k][w] for w in cj[k]}
canon = {'Static model': jc('deployed'), 'MEDIC-narrow (ours)': jc('medic'),
         'MEDIC-wide (ours)': jc('flat'), 'Retrain weekly': jc('retrain')}


def p2(t, p):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = t == c, p == c
        tp = int(np.sum(tm & pm)); d = 2 * tp + int(np.sum(~tm & pm)) + int(np.sum(tm & ~pm))
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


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


mcur = dict(canon)
mcur['DANN'] = cdir('results/inference/dann_fwd_w01_diagonal')
mcur['CoTTA'] = cdir('results/inference_auditfix/week_1_cotta_bs256')
STYLE = {'Retrain weekly': dict(ls='--', color='#95a5a6', lw=1.4),
         'DANN': dict(ls='-', color='#2980b9', lw=1.6),
         'CoTTA': dict(ls='-', color='#e67e22', lw=1.3),
         'Static model': dict(ls='-', color='#c0392b', lw=1.9),
         'MEDIC-wide (ours)': dict(ls='-', color='#16a085', lw=1.8),
         'MEDIC-narrow (ours)': dict(ls='-', color='#145a32', lw=2.3, marker='o', ms=3)}
ORDER = ['Retrain weekly', 'MEDIC-narrow (ours)', 'MEDIC-wide (ours)',
         'DANN', 'CoTTA', 'Static model']

fig, (axT, axB) = plt.subplots(2, 1, sharex=True, figsize=(6.6, 6.0),
                               gridspec_kw=dict(height_ratios=[1.0, 1.12], hspace=0.12))

# top: decomposition
axT.axhline(baseline, ls=':', color='0.5', lw=1.2, label='Reference-week $F_1$')
axT.plot(dw, real, '-o', color='#c0392b', lw=1.8, ms=3, label='Real degradation (both shifts)')
axT.plot(dw, feat, '--s', color='#2980b9', lw=1.6, ms=3, label='Feature-only')
axT.plot(dw, lab, '-.^', color='#27ae60', lw=1.6, ms=3, label='Application-distribution only')
axT.set_ylabel('Macro-$F_1$')
axT.grid(alpha=0.3)
axT.legend(fontsize=7.5, loc='center right', framealpha=0.9)

# bottom: maintenance
for name in ORDER:
    c = mcur[name]; ws = sorted(w for w in c if np.isfinite(c[w]))
    if ws:
        axB.plot(ws, [c[w] for w in ws], label=name, **STYLE[name])
axB.set_ylabel('Macro-$F_1$ (180 applications)')
axB.set_xlabel('Week of 2022')
axB.grid(alpha=0.3)
axB.legend(fontsize=7.5, loc='lower left', framealpha=0.9, ncol=2)

for ax in (axT, axB):
    ax.axvline(10, color='0.4', ls=':', lw=1.0)
axT.annotate('week-10 exporter change', xy=(10, baseline - 0.02), xytext=(13, 0.55),
             fontsize=7.5, color='0.35', ha='left',
             arrowprops=dict(arrowstyle='->', color='0.5', lw=0.8))
axB.set_xlim(1, 53)

plt.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(ROOT / f'figs/repair/fig_appendixE_week10.{ext}',
                dpi=200 if ext == 'png' else None)
print('saved fig_appendixE_week10; baseline', round(baseline, 3),
      'real@wk10drop', round(real[dw.tolist().index(11)], 3) if 11 in dw.tolist() else 'na')
