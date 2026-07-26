#!/usr/bin/env python
"""
CESNET per-class drift heatmap, classes sorted by teleportation-onset week — the
direct parallel to fig_drift_onset_allot, supporting the "asynchronous discrete
per-class drift" claim on the primary dataset. Same method as the closed-world
version: per-class centroid L2 drift in frozen-embedding space, onset = first week
a class crosses ONSET_FRAC of its own max drift and stays; rows sorted by onset.
Output: figs/repair/fig_drift_onset_cesnet.{png,pdf}
"""
import glob
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
MIN_EMB, MIN_WEEKS, ONSET_FRAC = 12, 18, 0.55
PANELS = [
    ('results/inference_auditfix/week_16_vanilla_bs64', 16, 'Week-16 source (clean regime)'),
    ('results/inference_auditfix/week_1_vanilla_bs64', 1, 'Week-1 source (degraded regime)'),
]


def wk(p):
    return int(os.path.basename(p).replace('WEEK-2022-', '').replace('.npz', ''))


def centroids(path, stat='mean'):
    d = np.load(path)
    emb = d['embeddings'].astype(np.float32)
    lab = d['true_labels'][d['embedding_indices']]
    agg = (lambda x: np.median(x, 0)) if stat == 'median' else (lambda x: x.mean(0))
    return {int(c): agg(emb[lab == c]) for c in np.unique(lab)
            if (lab == c).sum() >= MIN_EMB}


def build(inf, src):
    fs = sorted(glob.glob(str(ROOT / inf / 'WEEK-2022-*.npz')), key=wk)
    fwd = [f for f in fs if wk(f) > src]
    # "Original point" = the per-class SOURCE-WEEK centroid, computed as the robust
    # MEDIAN of that class's source-week embeddings (consistent with the tSNE fig
    # fig1_paper.py: the exact source-distribution state the frozen embedder is
    # trained on and separates applications at). Forward per-week centroids stay
    # mean-based; drift = ||week-centroid - source-median-centroid||.
    ref = centroids(ROOT / inf / f'WEEK-2022-{src:02d}.npz', stat='median')
    weeks = [wk(f) for f in fwd]
    classes = sorted(ref)
    ci = {c: i for i, c in enumerate(classes)}
    D = np.full((len(classes), len(weeks)), np.nan)
    for j, f in enumerate(fwd):
        for c, v in centroids(f).items():
            if c in ref:
                D[ci[c], j] = np.linalg.norm(v - ref[c])
    keep = np.isfinite(D).sum(1) >= MIN_WEEKS
    return D[keep], np.array(weeks)


def onset_step(D, weeks):
    n = D.shape[0]
    onset = np.full(n, len(weeks))
    step = np.zeros(n, bool)
    for i in range(n):
        row = D[i]; fin = np.isfinite(row); mx = np.nanmax(row) if fin.any() else 0
        if mx <= 0:
            continue
        thr = ONSET_FRAC * mx
        idx = np.where(fin & (row >= thr))[0]
        if not len(idx):
            continue
        o = idx[0]; tail = row[o:][np.isfinite(row[o:])]
        if len(tail) and (tail >= thr).mean() >= 0.6:
            onset[i] = o
            pre = row[:o][np.isfinite(row[:o])]
            step[i] = (len(pre) >= 2 and pre.mean() / max(tail.mean(), 1e-9) < 0.6) or o <= 2
    return onset, step


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    im = None
    for ax, (inf, src, title) in zip(axes, PANELS):
        D, weeks = build(inf, src)
        onset, step = onset_step(D, weeks)
        order = np.argsort(onset, kind='stable')
        Dp = D[order]
        rm = np.nanmax(Dp, 1, keepdims=True); rm[rm == 0] = 1
        Dn = np.ma.masked_invalid(Dp / rm)
        cmap = plt.cm.YlOrRd.copy(); cmap.set_bad('white')
        im = ax.imshow(Dn, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
        oo = onset[order].astype(float); yv = np.arange(len(oo)); ok = oo < len(weeks)
        ax.plot(oo[ok], yv[ok], '.', color='black', ms=1.6, alpha=0.7)
        ax.set_xticks(range(0, len(weeks), 4)); ax.set_xticklabels(weeks[::4], fontsize=7)
        ax.set_xlabel('Week of 2022 (time →)')
        ax.set_ylabel(f'Class (sorted by drift-onset week), n={D.shape[0]}')
        ax.set_title(f'{title}\n{(onset<len(weeks)).mean()*100:.0f}% teleport; '
                     f'{step.mean()*100:.0f}% clean step-like', fontsize=10)
        print(f'{inf}: {D.shape[0]} classes, {(onset<len(weeks)).mean()*100:.0f}% teleport, '
              f'{step.mean()*100:.0f}% step', flush=True)
    fig.colorbar(im, ax=axes, label='per-class drift (normalized to own max)',
                 fraction=0.025, pad=0.02)
    fig.suptitle('Discrete per-class drift on CESNET-TLS-Year22 — classes sorted by '
                 'teleportation week (asynchronous per-class onsets)', fontsize=11)
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'figs/repair/fig_drift_onset_cesnet.{ext}',
                    dpi=160 if ext == 'png' else None, bbox_inches='tight')
    print('saved figs/repair/fig_drift_onset_cesnet.{png,pdf}')


if __name__ == '__main__':
    main()
