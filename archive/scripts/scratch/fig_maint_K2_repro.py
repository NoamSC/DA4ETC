#!/usr/bin/env python
"""fig5 (maintenance) at the K=2 operating point. MEDIC-narrow from the K=2
maintenance json; wide/static/retrain from the same json; TTA/baselines from
their inference dirs. Linear y (0.4-0.96), x = time from train. Writes
figs_repro/ AND paper/figs/fig_maintenance_p2_family.png.
"""
import json, shutil
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
N = 180
# Trigger: the deployment serves the static model until the detector's flags are
# sustained (~week 26), then switches to MEDIC. The MEDIC lines therefore start
# at the fire week; before it the deployed curve is the static line.
FIRE = 26
MJSON = 'results/critics_repro/medic_fullrlls_maintenance_w16_K2_repro.json'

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

pw = json.load(open(ROOT / MJSON))['per_week']
fj = lambda k: {int(w): v for w, v in pw[k].items()}
# MEDIC-degraded-apps (shipped config) = BBSE+accumulate, K=5 (shipped operating point)
_dec = json.load(open(ROOT / 'results/critics_k5/k5_maint_curve_repro.json'))['per_week']
narrow_bbse = {int(w): v for w, v in _dec.items()}
# MEDIC-wide (shipped) = allocation proportional to the BBSE-estimated distribution
_wpw = json.load(open(ROOT / 'results/critics_repro/wide_allocation_ablation_repro.json'))['all_arms']['flat_bbse_pred']['per_week']
wide_bbse = {int(w): v for w, v in _wpw.items()}
# The trigger keeps the static model in service until week FIRE, so the MEDIC
# lines begin there (final quarter unchanged: MEDIC is fully adopted by week 41).
narrow_bbse = {w: v for w, v in narrow_bbse.items() if w >= FIRE}
wide_bbse = {w: v for w, v in wide_bbse.items() if w >= FIRE}
pw_os = json.load(open(ROOT / 'results/critics_repro/openset_triggered_maintenance_w16_repro.json'))['per_week']
from_os = lambda k: {int(w): v for w, v in pw_os[k].items()}

series = {
    'Retrain weekly (oracle)': (curve_dir('results/inference_repro/weekly_retrain_diagonal'), dict(ls='--', color='#7f8c8d', lw=1.8)),
    'DANN':                (curve_dir('results/inference_repro/dann_fwd_w16_diagonal'),   dict(ls='-',  color='#2980b9', lw=1.4)),
    'CoTTA':               (curve_dir('results/inference_repro/week_16_cotta'),           dict(ls='-',  color='#e67e22', lw=1.3)),
    'TENT':                (curve_dir('results/inference_repro/week_16_tent'),            dict(ls='-',  color='#8e44ad', lw=1.1)),
    'AdaBN':               (curve_dir('results/inference_repro/week_16_bnstats'),         dict(ls='-',  color='#27ae60', lw=1.1)),
    'Self-training':       (curve_dir('results/inference_repro/baseline_netttt_st_w16'),  dict(ls='-',  color='#7f8c8d', lw=1.1)),
    'DroidEvolver++':      (curve_dir('results/inference_repro/baseline_droidevolver_w16'), dict(ls='-', color='#a04000', lw=1.1)),
    'UniAlign':            (curve_dir('results/inference_repro/baseline_unialign_w16'),   dict(ls='-',  color='#d4ac0d', lw=1.1)),
    'Open-set-triggered':  (from_os('openset'), dict(ls='-', color='#d63384', lw=1.2)),
    'Static model':        (fj('deployed'), dict(ls='-', color='#c0392b', lw=1.8)),
    'MEDIC - degraded apps (ours)': (narrow_bbse,    dict(ls='-', color='#145a32', lw=2.2, marker='o', ms=3)),
    'MEDIC - all apps (ours)':   (wide_bbse,      dict(ls='-', color='#16a085', lw=1.6)),
}

fig, ax = plt.subplots(figsize=(6.8, 4.4))
for name, (cur, st) in series.items():
    ws = sorted(w for w in cur if np.isfinite(cur[w]) and w <= 51)
    if ws:
        ax.plot([w - 16 for w in ws], [cur[w] for w in ws], label=name, **st)
ax.axvline(FIRE - 16, color='#145a32', ls=':', lw=1.0, alpha=0.7, zorder=1)
ax.annotate('switch to MEDIC', xy=(FIRE - 16, 0.645), xytext=(FIRE - 16 + 0.5, 0.61),
            fontsize=6.5, color='#145a32', va='center', ha='left', zorder=6,
            arrowprops=dict(arrowstyle='->', color='#145a32', lw=0.9))
ax.set_xlabel('Time from train [weeks]'); ax.set_ylabel('Macro-$F_1$ (180 applications)')
ax.set_ylim(0.4, 0.96); ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9]); ax.set_xlim(1, 35)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _p: f'{v:.2f}'))
ax.grid(alpha=0.3); ax.legend(fontsize=7, loc='lower left', framealpha=0.9, ncol=2)
plt.tight_layout()
outr = ROOT / 'figs_repro/fig_maintenance_p2_family.png'
fig.savefig(outr, dpi=200); fig.savefig(str(outr).replace('.png', '.pdf'))
shutil.copy(outr, ROOT / 'paper/figs/fig_maintenance_p2_family.png')
print('saved', outr, '+ copied to paper/figs')
for name in ('MEDIC - degraded apps (ours)', 'MEDIC - all apps (ours)', 'Static model'):
    cur = series[name][0]; fq = np.mean([cur[w] for w in cur if w >= 41])
    print(f'  {name:22s} FQ={fq:.4f}')
