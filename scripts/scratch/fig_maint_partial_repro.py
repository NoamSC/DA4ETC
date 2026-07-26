#!/usr/bin/env python
"""PARTIAL new-backbone render of fig_maintenance_p2_family (fig 5).

Uses the SAME series sources as the canonical rebuild_maint_family_figure.py
(fmp2.curve_dir -> per-week Macro-F1), pointed at the new-backbone repro dirs.
Only plots series with real data on the new backbone so far:
  Static model      <- results/inference/cesnet_mm_repro_w16_vanilla   (all wks)
  Retrain weekly    <- results/inference_repro/weekly_retrain_diagonal  (partial)
  DANN              <- results/inference_repro/dann_fwd_w16_diagonal    (partial)
  MEDIC-narrow      <- medic json 'medic'                               (all wks)
  MEDIC-wide        <- medic json 'flat'                                (all wks)
CoTTA / self-training / DroidEvolver++ / UniAlign still pending (annotated).
Y-axis is Macro-F1 over 180 apps (NOT micro-acc; source micro-acc 96% == macro-F1 ~0.92).
Writes to figs_repro/ only (never paper/).
"""
import os, json, importlib.util
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

os.environ.setdefault('CESNET_NORM_STATS', 'normalization_stats_clipmask.npz')
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
spec = importlib.util.spec_from_file_location('fmp2', ROOT / 'scripts/analysis/fig_maintenance_p2.py')
fmp2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(fmp2)

froz, _ = fmp2.curve_dir('results/inference/cesnet_mm_repro_w16_vanilla')
rt,  _  = fmp2.curve_dir('results/inference_repro/weekly_retrain_diagonal')
dann, _ = fmp2.curve_dir('results/inference_repro/dann_fwd_w16_diagonal')
pw = json.load(open(ROOT / 'results/critics/medic_fullrlls_maintenance_w16_repro.json'))['per_week']
narrow = {int(w): v for w, v in pw['medic'].items()}
wide   = {int(w): v for w, v in pw['flat'].items()}

# NOTE: the 'Retrain weekly' oracle is drawn from the diagonal-inference npz that
# currently exist, but those come from PREEMPTED / undertrained checkpoints (new
# retrain ~0.813 at wk17 == old-backbone 0.803, i.e. it hasn't absorbed the new
# recipe yet). A converged oracle should sit ABOVE static (~0.92+). Shown as a
# preliminary dashed line; it will lift once the weekly-retrain sweep finishes and
# the diagonal inference is refreshed.
curves = {
    'Retrain weekly (preliminary)': (rt, dict(ls='--', color='#95a5a6', lw=1.4)),
    'DANN (preliminary)':  (dann,   dict(ls='-',  color='#2980b9', lw=1.4)),
    'Static model':        (froz,   dict(ls='-',  color='#c0392b', lw=1.8)),
    'MEDIC-narrow (ours)': (narrow, dict(ls='-',  color='#145a32', lw=2.2, marker='o', ms=3)),
    'MEDIC-wide (ours)':   (wide,   dict(ls='-',  color='#16a085', lw=1.6)),
}

fig, ax = plt.subplots(figsize=(6.6, 4.2))
for name, (cur, st) in curves.items():
    ws = sorted(w for w in cur if np.isfinite(cur[w]))
    if ws:
        ax.plot(ws, [cur[w] for w in ws], label=name, **st)
ax.set_xlabel('Week of 2022')
ax.set_ylabel('Macro-$F_1$ (180 applications)')
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc='lower left', framealpha=0.9)
ax.set_title('fig5 PARTIAL - new backbone (wk16 micro-acc 96.08%; y=Macro-F1)\n'
             'Only converged series shown; Retrain/DANN/CoTTA + 3 baselines still computing',
             fontsize=7.5, color='#666')
plt.tight_layout()
out = ROOT / 'figs_repro/fig_maintenance_p2_family_PARTIAL.png'
fig.savefig(out, dpi=200, bbox_inches='tight')
fig.savefig(str(out).replace('.png', '.pdf'), bbox_inches='tight')
for name, (cur, _) in curves.items():
    ws = sorted(w for w in cur if np.isfinite(cur[w]))
    lo, hi = (ws[0], ws[-1]) if ws else ('-', '-')
    print(f'{name:22s} wks {lo}..{hi} ({len(ws)})  start={cur[ws[0]]:.3f}' if ws else f'{name}: EMPTY')
print('saved', out)
