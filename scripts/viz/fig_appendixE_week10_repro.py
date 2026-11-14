#!/usr/bin/env python
"""Appendix-E (week-1 reference, crosses the week-10 exporter change) on the NEW
multimodal backbone. Two stacked panels sharing x:
  top    = feature-vs-application-distribution decomposition (ref-1 grid cache,
           new-backbone: results/inference_repro/week_1_vanilla/metrics_cache_ref1_grid9.npz)
  bottom = maintenance: MEDIC-narrow (shipped BBSE+accumulate, K=2) + MEDIC-wide /
           static / retrain (from w1 K=2 maintenance) + DANN / CoTTA (repro dirs).
Output: figs_repro/fig_appendixE_week10.{png,pdf}, copied to paper/figs/.
"""
import json, shutil
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
N = 180
VAN = 'results/inference_repro/week_1_vanilla'
REF = 1

# ---------- top panel: decomposition from the NEW-backbone ref-1 grid cache ----
dc = np.load(ROOT / 'results/inference_repro/week_1_vanilla/metrics_cache_ref1_grid9.npz',
             allow_pickle=False)
wn = dc['week_nums']; m = wn >= 2
dw = wn[m]
baseline = float(dc['baseline_f1'])
real = dc['macro_f1s'][m]; feat = dc['corrected_f1s'][m]; lab = dc['synthetic_f1s'][m]

# ---------- bottom panel: MEDIC-narrow (BBSE K=5) + wide/static/retrain ----------
narrow = json.load(open(ROOT / 'results/critics_repro/w1_bbse_narrow_K5_repro.json'))['per_week']['medic']
famj = json.load(open(ROOT / 'results/critics_repro/medic_fullrlls_maintenance_w1_K2_repro.json'))['per_week']
# MEDIC-wide (shipped) = ∝ BBSE-estimated distribution (flat_bbse_pred), not uniform 'flat'
wide_bbse = json.load(open(ROOT / 'results/critics_repro/w1_wide_bbse_repro.json'))['per_week']
jc = lambda src, k: {int(w): src[k][w] for w in src[k]} if k in src else {int(w): src[w] for w in src}
canon = {'Static model': jc(famj, 'deployed'),
         'MEDIC - degraded apps (ours)': {int(w): narrow[w] for w in narrow},
         'MEDIC - all apps (ours)': {int(w): wide_bbse[w] for w in wide_bbse},
         'Retrain weekly (oracle)': jc(famj, 'retrain')}


def p2(t, p):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = t == c, p == c
        tp = int(np.sum(tm & pm)); d = 2 * tp + int(np.sum(~tm & pm)) + int(np.sum(tm & ~pm))
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


van_dir = ROOT / VAN
weeks = sorted(int(f.name[10:12]) for f in van_dir.glob('WEEK-2022-*.npz') if int(f.name[10:12]) > REF)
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
mcur['DANN'] = cdir('results/inference_repro/dann_fwd_w01_diagonal')
mcur['CoTTA'] = cdir('results/inference_repro/week_1_cotta')
# Palette/weights copied verbatim from fig_maint_K2_repro.py so this appendix
# figure reads as the same family as Fig.~\ref{fig:maint}.
STYLE = {'Retrain weekly (oracle)': dict(ls='--', color='#7f8c8d', lw=1.8),
         'DANN': dict(ls='-', color='#2980b9', lw=1.4),
         'CoTTA': dict(ls='-', color='#e67e22', lw=1.3),
         'Static model': dict(ls='-', color='#c0392b', lw=1.8),
         'MEDIC - all apps (ours)': dict(ls='-', color='#16a085', lw=1.6),
         'MEDIC - degraded apps (ours)': dict(ls='-', color='#145a32', lw=2.2, marker='o', ms=3)}
ORDER = ['Retrain weekly (oracle)', 'MEDIC - degraded apps (ours)', 'MEDIC - all apps (ours)', 'DANN', 'CoTTA', 'Static model']

# Built at native single-column width so nothing is downscaled in the paper, and
# both legends live OUTSIDE the axes (above the top panel, below the bottom one)
# so no legend text ever overlaps the curves.
fig, (axT, axB) = plt.subplots(2, 1, sharex=True, figsize=(3.5, 4.6),
                               gridspec_kw=dict(height_ratios=[1.0, 1.08], hspace=0.10))
axT.axhline(baseline, ls=':', color='0.5', lw=1.2, label='Reference-week $F_1$')
axT.plot(dw, real, '-o', color='#c0392b', lw=1.6, ms=2.5, label='Real (both shifts)')
axT.plot(dw, feat, '--s', color='#2980b9', lw=1.4, ms=2.5, label='Feature-only')
axT.plot(dw, lab, '-.^', color='#27ae60', lw=1.4, ms=2.5, label='App.-distribution only')
axT.set_ylabel('Macro-$F_1$'); axT.grid(alpha=0.3)
axT.legend(fontsize=6.2, loc='lower center', bbox_to_anchor=(0.5, 1.005),
           ncol=2, frameon=False, handlelength=1.7, columnspacing=1.0,
           handletextpad=0.5, borderaxespad=0.0)

for name in ORDER:
    c = mcur[name]; ws = sorted(w for w in c if np.isfinite(c[w]))
    if ws:
        axB.plot(ws, [c[w] for w in ws], label=name, **STYLE[name])
axB.set_ylabel('Macro-$F_1$'); axB.set_xlabel('Week of 2022'); axB.grid(alpha=0.3)
axB.legend(fontsize=6.2, loc='upper center', bbox_to_anchor=(0.5, -0.22),
           ncol=3, frameon=False, handlelength=1.7, columnspacing=1.0,
           handletextpad=0.5, borderaxespad=0.0)
for ax in (axT, axB):
    ax.axvline(10, color='0.4', ls=':', lw=1.0)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _p: f'{v:.2f}'))
# annotation parked in the empty mid-band after the drop (curves are either
# ~0.85 flat or ~0.6 dropped there), so it clears every line
axT.annotate('week-10\nexporter change', xy=(10, baseline - 0.02), xytext=(15, 0.72),
             fontsize=6.2, color='0.35', ha='left', va='center',
             arrowprops=dict(arrowstyle='->', color='0.5', lw=0.8))
axB.set_xlim(1, 53)
plt.tight_layout()
outr = ROOT / 'figs_repro/fig_appendixE_week10.png'
for ext in ('png', 'pdf'):
    fig.savefig(str(outr).replace('.png', f'.{ext}'), dpi=220 if ext == 'png' else None,
                bbox_inches='tight')
shutil.copy(outr, ROOT / 'paper/figs/fig_appendixE_week10.png')
print('saved + copied to paper/figs; baseline', round(baseline, 3))
for name in ORDER:
    c = mcur[name]; ws = [w for w in c if w >= 41 and np.isfinite(c[w])]
    if ws:
        print(f'  {name:22s} FQ={np.mean([c[w] for w in ws]):.3f}')
