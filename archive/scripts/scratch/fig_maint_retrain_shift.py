#!/usr/bin/env python
"""Retrain-week-shift comparison for the single-panel maintenance figure.

Copy of maintenance_single() from fig_single_panel_variants.py, rendering three
variants identical except the 6-month retrain week (41 / 42 / 43), using
results/inference/retrain_w{41,42,43}_fwd. Saves NEW files
figs/repair/fig_maint_single_rt{41,42,43}.png; the original figure is untouched.
"""
import glob, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')

CACHE, REF = 'figs/isolation_w16/isolation_scores_cache.npz', 16
DANN_DIR = 'results/inference/dann_fwd_w16_diagonal'
COTTA_DIR = 'results/inference_auditfix/week_16_cotta_bs256'
OURS_PAT = 'logs/*discdetv5_637345*.out'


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


def npz_curve(inf_dir, weeks, pres):
    out = {}
    for t, w in enumerate(weeks):
        p = ROOT / inf_dir / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        out[w] = float(np.nanmean(per_class_f1(d['true_labels'], d['pred_labels'])[pres[t]]))
    return out


def sixmonth_curve(weeks, froz, fwd_dir, first_retrain, pres, diag):
    fwd = npz_curve(fwd_dir, weeks, pres)

    def val(w):
        if w < first_retrain:
            return froz[w]
        if w == first_retrain:
            return diag.get(w, np.nan)
        return fwd.get(w, np.nan)
    return {w: val(w) for w in weeks}


def maintenance_single_variant(retrain_wk, out_stem):
    weeks, F1t, pres = panel_data(CACHE, REF)
    froz = {w: float(np.nanmean(F1t[t][pres[t]])) for t, w in enumerate(weeks)}
    rt1 = npz_curve('results/inference/weekly_retrain_diagonal', weeks, pres)
    fwd_dir = f'results/inference/retrain_w{retrain_wk}_fwd'
    rt26 = sixmonth_curve(weeks, froz, fwd_dir, retrain_wk, pres, rt1)
    dann = npz_curve(DANN_DIR, weeks, pres)
    cotta = npz_curve(COTTA_DIR, weeks, pres)
    ours = parse_log(OURS_PAT)

    fig, ax = plt.subplots(figsize=(6.6, 4.2))

    def line(cur, *a, **kw):
        w = sorted(k for k in cur if np.isfinite(cur[k]))
        if w:
            ax.plot(w, [cur[x] for x in w], *a, **kw)

    line(rt1, '--', color='#95a5a6', lw=1.4, label='Retrain weekly')
    line(rt26, '--', color='#b57edc', lw=1.4, label='Retrain every 6 months')
    line(dann, '-', color='#2980b9', lw=1.6, label='DANN')
    line(cotta, '-', color='#e67e22', lw=1.4, label='CoTTA')
    line(froz, '-', color='#c0392b', lw=1.8, label='Deployed model')
    line(ours, '-', color='#145a32', lw=2.2, marker='o', ms=3, label='Ours')
    ax.set_xlabel('Week of 2022')
    ax.set_ylabel('Macro-$F_1$')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc='lower left', framealpha=0.9)
    plt.tight_layout()
    fig.savefig(ROOT / f'figs/repair/{out_stem}.png', dpi=200)
    plt.close(fig)
    print(f'saved {out_stem}.png (retrain week {retrain_wk})', flush=True)


if __name__ == '__main__':
    for rw in (41, 42, 43):
        maintenance_single_variant(rw, f'fig_maint_single_rt{rw}')
