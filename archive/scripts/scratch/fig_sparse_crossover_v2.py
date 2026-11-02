#!/usr/bin/env python
"""Sparse-drift crossover on the DRIFTED-set metric (the signal the all-180
average dilutes). Two panels: (a) drifted-set FQ macro-F1 vs k for untouched/
targeted/flat; (b) targeted-minus-flat with the zero crossing. New file."""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
KS = [5, 15, 30, 60]


def Sk(k):
    f = np.load(ROOT / f'results/inference/synth_sparse_k{k}/flags_v5_Sk.npz')
    return sorted(set(np.where(f['flags'])[1]))


def f1_on(t, p, apps):
    v = []
    for c in apps:
        tm, pm = t == c, p == c
        tp = int(np.sum(tm & pm)); d = 2 * tp + int(np.sum(~tm & pm)) + int(np.sum(tm & ~pm))
        v.append(2 * tp / d if d > 0 else 0.)
    return np.mean(v) if v else np.nan


def arm_fq(dirn, apps):
    cur = []
    for w in range(41, 53):
        p = ROOT / dirn / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p); t, pr = d['true_labels'], d['pred_labels']
        if 'labeled_mask' in d.files:
            m = d['labeled_mask'].astype(bool); t, pr = t[~m], pr[~m]
        cur.append(f1_on(t, pr, apps))
    return np.nanmean(cur) if cur else np.nan


U, T, F, D = [], [], [], []
for k in KS:
    apps = Sk(k)
    u = arm_fq(f'results/inference/sparse_k{k}_untouched', apps)
    tg = arm_fq(f'results/inference/sparse_k{k}_targeted', apps)
    fl = np.mean([arm_fq(f'results/inference/sparse_k{k}_flat_sel{s}', apps) for s in (42, 7)])
    U.append(u); T.append(tg); F.append(fl); D.append(tg - fl)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(KS, U, 'o-', color='#c0392b', label='Untouched')
ax1.plot(KS, T, 'o-', color='#145a32', lw=2.2, label='Targeted (flags)')
ax1.plot(KS, F, 'o-', color='#16a085', label='Flat labeling')
ax1.set_xlabel('Number of applications drifting (of 180)')
ax1.set_ylabel('Macro-$F_1$ on drifted applications (final quarter)')
ax1.grid(alpha=0.3); ax1.legend(fontsize=9)
ax1.set_title('(a) Repair quality where it matters')

ax2.axhline(0, color='gray', lw=0.8)
ax2.plot(KS, D, 'o-', color='#8e44ad', lw=2)
ax2.fill_between(KS, D, 0, where=np.array(D) > 0, color='#145a32', alpha=0.15)
ax2.fill_between(KS, D, 0, where=np.array(D) < 0, color='#16a085', alpha=0.15)
kstar = KS[2] + (KS[3] - KS[2]) * D[2] / (D[2] - D[3])  # zero crossing k=30->60
ax2.axvline(kstar, ls='--', color='k', lw=0.8)
ax2.annotate(f'crossover $k^*\\approx{kstar:.0f}$', (kstar, 0.02), fontsize=9, ha='center')
ax2.text(8, 0.05, 'targeting wins', color='#145a32', fontsize=9)
ax2.text(50, -0.017, 'flat wins', color='#16a085', fontsize=9, ha='right')
ax2.set_xlabel('Number of applications drifting (of 180)')
ax2.set_ylabel('Targeted $-$ Flat (macro-$F_1$, drifted apps)')
ax2.grid(alpha=0.3)
ax2.set_title('(b) Crossover; full CESNET $\\approx$90+/week is off-scale right')
plt.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(ROOT / f'figs/repair/fig_sparse_crossover_v2.{ext}', dpi=200 if ext == 'png' else None)
print('k       U        T        F        T-F')
for i, k in enumerate(KS):
    print(f'{k:>3}  {U[i]:.4f}  {T[i]:.4f}  {F[i]:.4f}  {D[i]:+.4f}')
print(f'crossover k* ~ {kstar:.1f}')
