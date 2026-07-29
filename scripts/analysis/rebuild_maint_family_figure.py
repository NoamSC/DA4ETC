#!/usr/bin/env python
"""Reconstruct paper/figs/results/fig_maintenance_p2_family.png.

The Jul-17 generator lived in a job tmp dir (gone). It was fig_maintenance_p2.py
with two relabels: 'MEDIC (ours)' -> 'MEDIC-narrow (ours)' using the canonical
full-RLLS series (medic, FQ 0.7184) from
results/critics/medic_fullrlls_maintenance_w16.json, and 'Flat weekly labeling'
-> 'MEDIC-wide (ours)'. This script rebuilds it; argv[1] sets the baseline
legend label ('Untouched model' to pixel-verify against the current PNG, then
'Static model' for the final), argv[2] the output png path.
"""
import sys, os, json, importlib.util
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
STATIC = sys.argv[1] if len(sys.argv) > 1 else 'Static model'
OUT = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / 'figs/repair/fig_maintenance_p2_family_rebuild.png')

spec = importlib.util.spec_from_file_location('fmp2', ROOT / 'scripts/analysis/fig_maintenance_p2.py')
fmp2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(fmp2)  # defines helpers only

froz, _ = fmp2.curve_dir(os.environ.get('VAN_DIR','results/inference_auditfix/week_16_vanilla_bs64'))
rt, _ = fmp2.curve_dir(os.environ.get('RETRAIN_DIR','results/inference/weekly_retrain_diagonal'))
dann, _ = fmp2.curve_dir(os.environ.get('DANN_DIR','results/inference/dann_fwd_w16_diagonal'))
cotta, _ = fmp2.curve_dir(os.environ.get('COTTA_DIR','results/inference_auditfix/week_16_cotta_bs256'))
rt26 = fmp2.sixmonth(froz, rt)
flat, _ = fmp2.curve_dir('results/inference/baseline_flat_bankrefit_w16_sel42', 'labeled_mask')
selftr, _ = fmp2.curve_dir('results/inference/baseline_netttt_st_w16')
droid, _ = fmp2.curve_dir('results/inference/baseline_droidevolver_w16')
uni, _ = fmp2.curve_dir('results/inference/baseline_unialign_w16')
fr = json.load(open(ROOT / 'results/critics/medic_fullrlls_maintenance_w16.json'))['per_week']
narrow = {int(w): v for w, v in fr['medic'].items()}

# column-major legend order (matplotlib ncol=2): col1 = first 5, col2 = last 5
curves = {'Retrain weekly': rt, 'Retrain every 6 months': rt26, 'DANN': dann,
          'CoTTA': cotta, STATIC: froz,
          'MEDIC-narrow (ours)': narrow, 'MEDIC-wide (ours)': flat,
          'Self-training': selftr, 'DroidEvolver++': droid, 'UniAlign': uni}
style = {'Retrain weekly': dict(ls='--', color='#95a5a6', lw=1.4),
         'Retrain every 6 months': dict(ls='--', color='#b57edc', lw=1.4),
         'DANN': dict(ls='-', color='#2980b9', lw=1.4),
         'CoTTA': dict(ls='-', color='#e67e22', lw=1.3),
         STATIC: dict(ls='-', color='#c0392b', lw=1.8),
         'MEDIC-narrow (ours)': dict(ls='-', color='#145a32', lw=2.2, marker='o', ms=3),
         'MEDIC-wide (ours)': dict(ls='-', color='#16a085', lw=1.6),
         'Self-training': dict(ls='-', color='#7f8c8d', lw=1.3),
         'DroidEvolver++': dict(ls='-', color='#a04000', lw=1.3),
         'UniAlign': dict(ls='-', color='#d4ac0d', lw=1.3)}
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for name, cur in curves.items():
    ws = sorted(w for w in cur if np.isfinite(cur[w]))
    if ws:
        ax.plot(ws, [cur[w] for w in ws], label=name, **style.get(name, {}))
ax.set_xlabel('Week of 2022')
ax.set_ylabel('Macro-$F_1$ (180 applications)')
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc='lower left', framealpha=0.9, ncol=2)
plt.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT[:-4] + '.' + ext, dpi=200 if ext == 'png' else None)
fq = lambda c: np.mean([c[w] for w in c if int(w) >= 41])
print('FQ  static=%.4f narrow=%.4f wide=%.4f retrain=%.4f'
      % (fq(froz), fq(narrow), fq(flat), fq(rt)))
print('saved', OUT)
