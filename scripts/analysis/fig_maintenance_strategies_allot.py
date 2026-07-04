#!/usr/bin/env python
"""
Paper figure: maintenance strategies on the private closed-world dataset
(anonymized) -- the Allot analogue of fig_maintenance_strategies.py.

Six curves per panel (panel = source position), catalogue macro-F1 over
present classes, identical eval protocol for all (data_sample_frac=0.1,
seed=42, same eval rows, same present-class mask):

  Deployed model          measured -- frozen source, exps/allot_multimodal/<p>/inference
  Retrain (sparse)        REAL POINTS -- model trained on window w-1 (union
                          116-class mapping, source-scale ~2.4M-row budget)
                          deployed on window w, for every 4th window only
                          (markers + dashed connector; sparsity disclosed in
                          REPORT.md), results/allot_maintenance/retrain_sparse/<p>
  Retrain mid-timeline    REAL -- deployed until the mid-point retrain (window
                          26 / 32), then that model forward,
                          results/allot_maintenance/retrain_mid_w{26,32}/<p>
  DANN                    REAL -- the DANN-trained model frozen forward,
                          exps/allot_multimodal/<p>_dann/inference_dann
  CoTTA                   REAL -- bs256 (its best setting), continual TTA
  Ours                    REAL -- detector v5 + paid-bank weekly LR head,
                          results/allot_maintenance/ours/<p>

Mask per window: present = (Ntrue >= 30) & (f1_ref > 0), f1_ref = deployed
per-class F1 on the reference window (early: window 01; quarter: window 13).
Curves whose artifacts are missing are silently omitted (see REPORT.md).

ANONYMIZATION: no dataset name appears anywhere in the figure.

Output: figs/repair/fig_maintenance_strategies_allot.{png,pdf}
        + results/allot_maintenance/curve_means.json
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'results/allot_maintenance'


def per_class_f1(true, pred, K):
    """Vectorised per-class F1; NaN where the class has no true samples.
    pred may contain -1 (out-of-panel prediction) -- counted as a miss."""
    tc = np.bincount(true, minlength=K)[:K].astype(float)
    ok = pred >= 0
    pc = np.bincount(pred[ok], minlength=K)[:K].astype(float)
    m = ok & (true == pred)
    tp = np.bincount(true[m], minlength=K)[:K].astype(float)
    denom = tc + pc
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
    f1[tc == 0] = np.nan
    return f1


def load_tp(path):
    z = np.load(path, allow_pickle=True)
    return z['true_labels'].astype(int), z['pred_labels'].astype(int)


def panel_data(panel, ref):
    """windows, per-window mask (present classes), frozen curve, f1_ref."""
    inf = ROOT / 'exps/allot_multimodal' / panel / 'inference'
    K = len(json.load(open(ROOT / 'exps/allot_multimodal' / panel / 'label_mapping.json')))
    rt, rp = load_tp(inf / f'window_{ref:02d}.npz')
    f1_ref = per_class_f1(rt, rp, K)
    wins = sorted(int(p.name[7:9]) for p in inf.glob('window_*.npz'))
    wins = [w for w in wins if w > ref]
    masks, froz = {}, {}
    for w in wins:
        t, p = load_tp(inf / f'window_{w:02d}.npz')
        nt = np.bincount(t, minlength=K)[:K]
        masks[w] = (nt >= 30) & np.isfinite(f1_ref) & (f1_ref > 0)
        froz[w] = float(np.nanmean(per_class_f1(t, p, K)[masks[w]]))
    return K, wins, masks, froz, f1_ref


def npz_curve(d, wins, masks, K):
    out = {}
    d = Path(d)
    for w in wins:
        p = d / f'window_{w:02d}.npz'
        if not p.exists():
            continue
        t, pr = load_tp(p)
        out[w] = float(np.nanmean(per_class_f1(t, pr, K)[masks[w]]))
    return out


def ours_curve(panel, wins, masks):
    out = {}
    d = RES / 'ours' / panel
    for w in wins:
        p = d / f'window_{w:02d}.npz'
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        out[w] = float(np.nanmean(z['f1_ours'][masks[w]]))
    return out


CFG = [
    ('Early source', 'early_eq', 1, 26),
    ('Quarter source', 'quarter_eq', 13, 32),
]

means = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (title, panel, ref, mid_w) in zip(axes, CFG):
    K, wins, masks, froz, f1_ref = panel_data(panel, ref)
    rt1 = npz_curve(RES / 'retrain_sparse' / panel, wins, masks, K)
    mid_fwd = npz_curve(RES / f'retrain_mid_w{mid_w}' / panel, wins, masks, K)
    rt26 = {w: (froz[w] if w <= mid_w else mid_fwd.get(w, np.nan))
            for w in wins} if mid_fwd else {}
    dann = npz_curve(ROOT / 'exps/allot_multimodal' / f'{panel}_dann' / 'inference_dann',
                     wins, masks, K)
    cotta = npz_curve(ROOT / 'exps/allot_multimodal' / panel / 'inference_cotta_bs256',
                      wins, masks, K)
    ours = ours_curve(panel, wins, masks)

    def line(cur, *a, **kw):
        w = sorted(k for k in cur if np.isfinite(cur[k]))
        if w:
            ax.plot(w, [cur[x] for x in w], *a, **kw)

    line(rt1, '--', color='#95a5a6', lw=1.4, marker='s', ms=4,
         label='Retrain (sparse)')
    line(rt26, '--', color='#b57edc', lw=1.4, label='Retrain mid-timeline')
    line(dann, '-', color='#2980b9', lw=1.6, label='DANN')
    line(cotta, '-', color='#e67e22', lw=1.4, label='CoTTA')
    line(froz, '-', color='#c0392b', lw=1.8, label='Deployed model')
    line(ours, '-', color='#145a32', lw=2.2, marker='o', ms=3, label='Ours')

    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Window index')
    ax.grid(alpha=0.3)

    def mstat(cur):
        v = [cur[w] for w in cur if np.isfinite(cur[w])]
        return dict(mean=float(np.mean(v)), n=len(v)) if v else None
    means[panel] = {'deployed': mstat(froz), 'retrain_sparse': mstat(rt1),
                    f'retrain_mid_w{mid_w}': mstat(rt26), 'dann': mstat(dann),
                    'cotta_bs256': mstat(cotta), 'ours': mstat(ours)}
    # ours-vs-deployed on the common windows
    common = [w for w in ours if np.isfinite(ours[w]) and np.isfinite(froz.get(w, np.nan))]
    if common:
        means[panel]['ours_minus_deployed'] = float(
            np.mean([ours[w] - froz[w] for w in common]))

axes[0].set_ylabel('Macro-$F_1$ (present classes)')
h, l = axes[0].get_legend_handles_labels()
want = ['Retrain (sparse)', 'Ours', 'Retrain mid-timeline', 'DANN', 'CoTTA',
        'Deployed model']
order = [l.index(x) for x in want if x in l]
axes[0].legend([h[i] for i in order], [l[i] for i in order],
               fontsize=9, loc='lower left', framealpha=0.9)
fig.suptitle('Closed-world dataset (anonymized)', fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.95])
(ROOT / 'figs/repair').mkdir(parents=True, exist_ok=True)
for ext in ('png', 'pdf'):
    plt.savefig(ROOT / f'figs/repair/fig_maintenance_strategies_allot.{ext}',
                dpi=200 if ext == 'png' else None)
with open(RES / 'curve_means.json', 'w') as f:
    json.dump(means, f, indent=2)
print(json.dumps(means, indent=2))
print('saved figs/repair/fig_maintenance_strategies_allot.{png,pdf}')
