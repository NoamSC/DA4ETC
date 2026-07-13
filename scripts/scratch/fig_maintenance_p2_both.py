#!/usr/bin/env python
"""Appendix-D two-panel maintenance figure on the single consistent protocol
(P2: all-180 macro-F1, embedding subsample), replacing the mixed-protocol
fig_maintenance_strategies_v2.png. New files: fig_maintenance_p2_both.{png,pdf}."""
import glob
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
N = 180

REG = {
    'main': dict(van='results/inference_auditfix/week_16_vanilla_bs64', ref=16,
                 dann='results/inference/dann_fwd_w16_diagonal',
                 cotta='results/inference_auditfix/week_16_cotta_bs256',
                 fwd='results/inference/retrain_w42_fwd', rtw=42,
                 ours='logs/*discdetv5_637345*.out',
                 title='Main regime'),
    'w1': dict(van='results/inference_auditfix/week_1_vanilla_bs64', ref=1,
               dann='results/inference/dann_fwd_w01_diagonal',
               cotta='results/inference_auditfix/week_1_cotta_bs256',
               fwd='results/inference/retrain_w27_fwd', rtw=27,
               ours='logs/*discdetv5w1_637549*.out',
               title='Regime crossing the week-10 event'),
}


def p2(t, p):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = t == c, p == c
        tp = int(np.sum(tm & pm)); d = 2 * tp + int(np.sum(~tm & pm)) + int(np.sum(tm & ~pm))
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def curves(cfg):
    van_dir = ROOT / cfg['van']
    weeks = sorted(int(f.name[10:12]) for f in van_dir.glob('WEEK-2022-*.npz')
                   if int(f.name[10:12]) > cfg['ref'])
    subs, froz = {}, {}
    for w in weeks:
        v = np.load(van_dir / f'WEEK-2022-{w:02d}.npz')
        sub = v['embedding_indices'] if 'embedding_indices' in v.files else None
        subs[w] = (v['true_labels'], sub)
        t, pr = v['true_labels'], v['pred_labels']
        if sub is not None:
            t, pr = t[sub], pr[sub]
        froz[w] = p2(t, pr)

    def cdir(d):
        out = {}
        for w in weeks:
            p = ROOT / d / f'WEEK-2022-{w:02d}.npz'
            if not p.exists():
                continue
            z = np.load(p)
            t_v, sub = subs[w]
            t, pr = z['true_labels'], z['pred_labels']
            if sub is not None and len(t) == len(t_v) and np.array_equal(t, t_v):
                t, pr = t[sub], pr[sub]
            out[w] = p2(t, pr)
        return out

    rt = cdir('results/inference/weekly_retrain_diagonal')
    dann = cdir(cfg['dann'])
    cotta = cdir(cfg['cotta'])
    fwd = cdir(cfg['fwd'])
    rt26 = {w: (froz[w] if w < cfg['rtw'] else
                rt.get(w, np.nan) if w == cfg['rtw'] else
                fwd.get(w, np.nan)) for w in weeks}
    fs = sorted(glob.glob(str(ROOT / cfg['ours'])))
    ours = {}
    for line in open(fs[-1]):
        m = re.match(r'\[wk\s*(\d+)\].*globalF1 ([\d.]+) -> ([\d.]+)', line)
        if m:
            ours[int(m.group(1))] = float(m.group(3))
    return {'Retrain weekly': rt, 'Retrain every 6 months': rt26, 'DANN': dann,
            'CoTTA': cotta, 'Untouched model': froz, 'MEDIC (ours)': ours}


STYLE = {'Retrain weekly': dict(ls='--', color='#95a5a6', lw=1.4),
         'Retrain every 6 months': dict(ls='--', color='#b57edc', lw=1.4),
         'DANN': dict(ls='-', color='#2980b9', lw=1.5),
         'CoTTA': dict(ls='-', color='#e67e22', lw=1.3),
         'Untouched model': dict(ls='-', color='#c0392b', lw=1.8),
         'MEDIC (ours)': dict(ls='-', color='#145a32', lw=2.2, marker='o', ms=3)}

fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2), sharey=True)
for ax, key in zip(axes, ['main', 'w1']):
    cfg = REG[key]
    cur = curves(cfg)
    for name, c in cur.items():
        ws = sorted(w for w in c if np.isfinite(c[w]))
        if ws:
            ax.plot(ws, [c[w] for w in ws], label=name, **STYLE[name])
    ax.set_title(cfg['title'])
    ax.set_xlabel('Week of 2022')
    ax.grid(alpha=0.3)
axes[0].set_ylabel('Macro-$F_1$ (180 applications)')
axes[0].legend(fontsize=8, loc='lower left', framealpha=0.9)
plt.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(ROOT / f'figs/repair/fig_maintenance_p2_both.{ext}',
                dpi=200 if ext == 'png' else None)
print('saved fig_maintenance_p2_both.png/.pdf')
