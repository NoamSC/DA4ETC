#!/usr/bin/env python
"""
Paper figure: maintenance strategies (the headline comparison), minimal version.
Five curves per regime, catalogue macro-F1 over present classes, identical eval
protocol for all: Do nothing / Retrain weekly / Retrain every 6 months / DANN
(weekly transductive diagonal) / Ours (detector v5 + paid-bank linear head).

Retrains are idealised (clean Week-16 aging profile; week-10 cliff applied as a
calendar event to pre-cliff cohorts — see fig_grand_comparison.py).
Output: figs/repair/fig_maintenance_strategies.{png,pdf}
"""
import glob, json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CLIFF_WK = 10


def parse_log(pat):
    fs = sorted(glob.glob(str(ROOT / pat)))
    A = {}
    if fs:
        for line in open(fs[-1]):
            m = re.match(r'\[wk\s*(\d+)\].*globalF1 ([\d.]+) -> ([\d.]+)', line)
            if m:
                A[int(m.group(1))] = float(m.group(3))
    return A


def panel_data(cache, ref):
    z = np.load(ROOT / cache, allow_pickle=True)
    wn = z['week_nums']
    fwd = wn > ref
    F1t = z['F1_true'][fwd]
    Nt = z['Ntrue'][fwd]
    f1ref = z['f1_ref']
    pres = (Nt >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    return [int(x) for x in wn[fwd]], F1t, pres


def per_class_f1(true, pred, n=180):
    f1 = np.full(n, np.nan)
    for c in np.unique(true):
        tm, pm = true == c, pred == c
        tp = np.sum(tm & pm)
        d = 2 * tp + np.sum(~tm & pm) + np.sum(tm & ~pm)
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


def dann_curve(inf_dir, weeks, pres):
    out = {}
    for t, w in enumerate(weeks):
        p = ROOT / inf_dir / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        f1 = per_class_f1(d['true_labels'], d['pred_labels'])
        out[w] = float(np.nanmean(f1[pres[t]]))
    return out


def retrain_curve(weeks, froz, peak, period, clean_shape, cliff_wk, deploy):
    """Idealised periodic retrain, cadence anchored at the deployment week.
    Before the first retrain the strategy IS the deployed model, so the curve
    equals the measured do-nothing curve there; afterwards each cohort ages
    along the clean Week-16 profile, taking the week-10 cliff as a calendar
    event if trained before it."""
    ages, drops = clean_shape
    cliff_drop = 0.0
    if cliff_wk is not None and cliff_wk in froz:
        pre = [froz[w] for w in weeks if w < cliff_wk]
        post = [froz[w] for w in weeks if cliff_wk <= w < cliff_wk + 3]
        if pre and post:
            cliff_drop = max(0.0, np.mean(pre) - np.mean(post))
    retrains = list(range(deploy + period, max(weeks) + 1, period))
    out = {}
    for w in weeks:
        last = max([r for r in retrains if r <= w], default=None)
        if last is None:
            out[w] = froz[w]                      # still the deployed model
            continue
        age = min(w - last, int(ages.max()))
        v = peak - float(np.interp(age, ages, drops))
        if cliff_wk is not None and last < cliff_wk <= w:
            v -= cliff_drop
        out[w] = v
    return out


CFG = [
    ('Week-16 source (clean regime)',
     'figs/isolation_w16/isolation_scores_cache.npz', 16, 0.829,
     'results/inference/dann_fwd_w16_diagonal',
     'logs/*discdetv5_637345*.out'),
    ('Week-1 source (degraded regime)',
     'figs/isolation/isolation_scores_cache.npz', 1, 0.771,
     'results/inference/dann_fwd_w01_diagonal',
     'logs/*discdetv5w1_637549*.out'),
]

# clean aging profile from the Week-16 source (no calendar cliff in its window)
_w16, _F, _p = panel_data(CFG[0][1], 16)
_fz16 = {w: float(np.nanmean(_F[t][_p[t]])) for t, w in enumerate(_w16)}
CLEAN = (np.arange(len(_w16) + 1),
         np.concatenate([[0.0], 0.829 - np.array([_fz16[w] for w in _w16])]))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (title, cache, ref, peak, dann_dir, ours_pat) in zip(axes, CFG):
    weeks, F1t, pres = panel_data(cache, ref)
    froz = {w: float(np.nanmean(F1t[t][pres[t]])) for t, w in enumerate(weeks)}
    cw = CLIFF_WK if ref == 1 else None
    rt1 = retrain_curve(weeks, froz, peak, 1, CLEAN, cw, ref)
    rt26 = retrain_curve(weeks, froz, peak, 26, CLEAN, cw, ref)
    dann = dann_curve(dann_dir, weeks, pres)
    ours = parse_log(ours_pat)

    ax.plot(weeks, [rt1[w] for w in weeks], '--', color='#95a5a6', lw=1.4,
            label='Retrain weekly')
    ax.plot(weeks, [rt26[w] for w in weeks], '--', color='#b57edc', lw=1.4,
            label='Retrain every 6 months')
    dw = sorted(dann)
    ax.plot(dw, [dann[w] for w in dw], '-', color='#2980b9', lw=1.6,
            label='DANN')
    ax.plot(weeks, [froz[w] for w in weeks], '-', color='#c0392b', lw=1.8,
            label='Do nothing')
    ow = sorted(ours)
    ax.plot(ow, [ours[w] for w in ow], '-', color='#145a32', lw=2.2,
            marker='o', ms=3, label='Ours')

    ax.set_title(title, fontsize=11)
    ax.set_xlabel('Week of 2022')
    ax.grid(alpha=0.3)
axes[0].set_ylabel('Macro-$F_1$')
h, l = axes[0].get_legend_handles_labels()
order = [l.index(x) for x in ['Retrain weekly', 'Ours', 'Retrain every 6 months',
                              'DANN', 'Do nothing']]
axes[0].legend([h[i] for i in order], [l[i] for i in order],
               fontsize=9, loc='lower left', framealpha=0.9)
plt.tight_layout()
for ext in ('png', 'pdf'):
    plt.savefig(ROOT / f'figs/repair/fig_maintenance_strategies.{ext}',
                dpi=200 if ext == 'png' else None)
print('saved figs/repair/fig_maintenance_strategies.{png,pdf}')
for name, cur in [('W16 ours', parse_log(CFG[0][5])), ('W1 ours', parse_log(CFG[1][5]))]:
    print(name, len(cur), 'weeks, mean', round(np.mean(list(cur.values())), 3))
