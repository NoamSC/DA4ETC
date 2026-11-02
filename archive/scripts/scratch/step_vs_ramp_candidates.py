#!/usr/bin/env python
"""Candidate explorer for fig_step_vs_ramp: show many apps with clear BIC
decisions so a human can pick 4 step + 2 ramp. New-backbone data.
Grid: top step-winners (sharp jumps) + top ramp-winners (wide transitions),
each with observed F1 + step fit (solid) + linear ramp fit (dashed).
Writes figs_repro/step_vs_ramp_candidates.png only.
"""
import json, sys
from pathlib import Path
ROOT = '/home/anatbr/students/noamshakedc/da4etc'; sys.path.insert(0, ROOT)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import numpy as np
from data_utils.cesnet_labels import load_label_mapping

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
name2idx, _ = load_label_mapping(Path(DATASET))
id2name = {v: k for k, v in name2idx.items()}

cache = np.load(f'{ROOT}/figs_repro/isolation_scores_cache.npz', allow_pickle=True)
wk = cache['week_nums']; F1 = cache['F1_true']; N = cache['Ntrue']; ref = cache['f1_ref']
fwd = wk >= 17; weeks = wk[fwd].astype(float); F1f = F1[fwd]; Nf = N[fwd]
present = (Nf >= 30) & np.isfinite(F1f)
fits = json.load(open(f'{ROOT}/figs_repro/step_vs_ramp_fits.json'))
for r in fits:
    r['gap'] = r['bic_lin'] - r['bic_step']  # >0 step better

steps = sorted([r for r in fits if r['step_wins'] and r['drop'] >= 0.20], key=lambda r: -r['gap'])[:8]
ramps = sorted([r for r in fits if (not r['step_wins']) and r['drop'] >= 0.15], key=lambda r: r['gap'])[:8]

def fit_lin(x, y):
    A = np.vstack([x, np.ones(len(x))]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None); return c

def panel(ax, r, kind):
    cls = r['cls']; m = present[:, cls]; x = weeks[m]; y = F1f[m, cls]
    ax.plot(np.r_[16, x], np.r_[ref[cls], y], '-o', color='#333', lw=0.8, ms=2.2, alpha=0.6)
    # step fit
    sw = r['step_week']
    ax.plot([16, sw, sw, 52], [r['step_pre'], r['step_pre'], r['step_post'], r['step_post']],
            '-', color='#d1495b', lw=1.4)
    # linear ramp fit
    sl, ic = fit_lin(x, y)
    ax.plot([16, 52], [sl*16+ic, sl*52+ic], '--', color='#2e6f95', lw=1.2)
    nm = id2name.get(cls, str(cls))
    tag = 'STEP' if kind == 's' else 'RAMP'
    ax.set_title(f'{nm[:22]}\n{tag} drop={r["drop"]:.2f} gap={r["gap"]:+.0f} tw={r["trans_weeks_10_90"]:.1f}',
                 fontsize=6.5)
    ax.set_ylim(-0.05, 1.05); ax.grid(alpha=0.3)

plt.rcParams.update({'font.size': 7})
fig, axes = plt.subplots(4, 4, figsize=(13, 10), sharey=True)
for ax, r in zip(axes[0].tolist()+axes[1].tolist(), steps):
    panel(ax, r, 's')
for ax, r in zip(axes[2].tolist()+axes[3].tolist(), ramps):
    panel(ax, r, 'r')
fig.suptitle('STEP candidates (rows 1-2, red=step fit)  |  RAMP candidates (rows 3-4, blue=linear fit)  '
             '-- new backbone, pick 4 step + 2 ramp', fontsize=9)
plt.tight_layout(rect=[0, 0, 1, 0.97])
out = f'{ROOT}/figs_repro/step_vs_ramp_candidates.png'
fig.savefig(out, dpi=140, bbox_inches='tight')
print('saved', out)
print('\nSTEP candidates:', [id2name.get(r['cls']) for r in steps])
print('RAMP candidates:', [id2name.get(r['cls']) for r in ramps])
