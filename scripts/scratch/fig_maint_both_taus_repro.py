#!/usr/bin/env python
"""Render fig5 (maintenance) for BOTH operating points side by side so the author
can pick tau. ONLY the MEDIC-narrow line changes between panels (wide/static/
baselines are threshold-independent). Left = tau=0.10 (label-free), right =
tau=0.22 (hindsight THR, the default run). Writes figs_repro/ only.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
N = 180
ORACLE_FQ = 0.935
STATIC_FQ = 0.6246
DENOM = ORACLE_FQ - STATIC_FQ

def curve_dir(d):
    out = {}
    for w in range(17, 53):
        p = ROOT / d / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        z = np.load(p); t, pr = z['true_labels'], z['pred_labels']
        f1 = np.zeros(N)
        for c in range(N):
            tp = np.sum((t == c) & (pr == c)); fp = np.sum((t != c) & (pr == c)); fn = np.sum((t == c) & (pr != c))
            dd = 2 * tp + fp + fn; f1[c] = 2 * tp / dd if dd > 0 else 0.0
        out[w] = float(f1.mean())
    return out

def from_json(path, k):
    pw = json.load(open(ROOT / path))['per_week']
    return {int(w): v for w, v in pw[k].items()}

pw_os = json.load(open(ROOT / 'results/critics_repro/openset_triggered_maintenance_w16_repro.json'))['per_week']
from_os = lambda k: {int(w): v for w, v in pw_os[k].items()}

# threshold-independent series (shared across both panels)
shared = {
    'Retrain weekly':      (curve_dir('results/inference_repro/weekly_retrain_diagonal'), dict(ls='--', color='#95a5a6', lw=1.4)),
    'DANN':                (curve_dir('results/inference_repro/dann_fwd_w16_diagonal'),   dict(ls='-',  color='#2980b9', lw=1.4)),
    'CoTTA':               (curve_dir('results/inference_repro/week_16_cotta'),           dict(ls='-',  color='#e67e22', lw=1.3)),
    'TENT':                (curve_dir('results/inference_repro/week_16_tent'),            dict(ls='-',  color='#8e44ad', lw=1.1)),
    'AdaBN':               (curve_dir('results/inference_repro/week_16_bnstats'),         dict(ls='-',  color='#27ae60', lw=1.1)),
    'Self-training':       (curve_dir('results/inference_repro/baseline_netttt_st_w16'),  dict(ls='-',  color='#7f8c8d', lw=1.1)),
    'DroidEvolver++':      (curve_dir('results/inference_repro/baseline_droidevolver_w16'), dict(ls='-', color='#a04000', lw=1.1)),
    'UniAlign':            (curve_dir('results/inference_repro/baseline_unialign_w16'),   dict(ls='-',  color='#d4ac0d', lw=1.1)),
    'Open-set-triggered':  (from_os('openset'), dict(ls='-', color='#d63384', lw=1.2)),
}

TAUS = [('tau=0.10 (label-free)', 'results/critics_repro/medic_fullrlls_maintenance_w16_tau0p10_repro.json'),
        ('tau=0.22 (hindsight THR)', 'results/critics_repro/medic_fullrlls_maintenance_w16_tau0p22_repro.json')]

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), sharey=True)
for ax, (title, mpath) in zip(axes, TAUS):
    series = dict(shared)
    series['Static model']        = (from_json(mpath, 'deployed'), dict(ls='-', color='#c0392b', lw=1.8))
    series['MEDIC-narrow (ours)'] = (from_json(mpath, 'medic'),    dict(ls='-', color='#145a32', lw=2.2, marker='o', ms=3))
    series['MEDIC-wide (ours)']   = (from_json(mpath, 'flat'),     dict(ls='-', color='#16a085', lw=1.6))
    for name, (cur, st) in series.items():
        ws = sorted(w for w in cur if np.isfinite(cur[w]))
        if ws:
            ax.plot([w - 16 for w in ws], [cur[w] for w in ws], label=name, **st)
    # gap-closed annotation for narrow/wide
    m = series['MEDIC-narrow (ours)'][0]; f = series['MEDIC-wide (ours)'][0]
    mfq = np.mean([m[w] for w in m if w >= 41]); wfq = np.mean([f[w] for w in f if w >= 41])
    gcn = 100 * (mfq - STATIC_FQ) / DENOM; gcw = 100 * (wfq - STATIC_FQ) / DENOM
    ax.set_title(f'{title}\nnarrow FQ {mfq:.3f} ({gcn:.0f}% gap)  |  wide FQ {wfq:.3f} ({gcw:.0f}% gap)', fontsize=9)
    ax.set_xlabel('Time from train [weeks]')
    ax.set_ylim(0.4, 0.96); ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9]); ax.set_xlim(1, 36)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _p: f'{v:.2f}'))
    ax.grid(alpha=0.3)
axes[0].set_ylabel('Macro-$F_1$ (180 applications)')
axes[1].legend(fontsize=7, loc='lower left', framealpha=0.9, ncol=2)
plt.tight_layout()
out = ROOT / 'figs_repro/fig_maintenance_both_taus.png'
fig.savefig(out, dpi=200); fig.savefig(str(out).replace('.png', '.pdf'))
print('saved', out)
for title, mpath in TAUS:
    m = from_json(mpath, 'medic'); f = from_json(mpath, 'flat'); d = from_json(mpath, 'deployed')
    mfq = np.mean([m[w] for w in m if w >= 41]); wfq = np.mean([f[w] for w in f if w >= 41]); dfq = np.mean([d[w] for w in d if w >= 41])
    print(f'{title:26s} narrow {mfq:.4f} ({100*(mfq-STATIC_FQ)/DENOM:.1f}%)  wide {wfq:.4f} ({100*(wfq-STATIC_FQ)/DENOM:.1f}%)  static {dfq:.4f}')
