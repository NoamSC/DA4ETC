#!/usr/bin/env python
"""Figure 3 (drift onset) for the WF TemporalDrift dataset — the direct parallel
to fig:onset in the paper (scripts/viz/plot_drift_onset_heatmap_cesnet.py).

Each row is one website class; each column is a forward time point (day14..day270).
Color is the per-class drift: L2 distance between the class's mean frozen embedding
at that day and its mean embedding in the day-0 reference (train), normalized to
that class's own max over the timeline (pale = near reference, dark = far). Rows
sorted by when the class first jumps (onset). Shows discrete, asynchronous
per-class drift rather than one smooth global drift.

Consumes results/inference/wf_day0_vanilla/{train,day*}.npz (full embeddings +
true_labels). Output: figs/wf_temporal/fig_wf_drift_onset.{png,pdf}
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF = ROOT / 'results/inference/wf_day0_vanilla'
MIN_EMB = 12                 # min samples/class to trust a centroid
ONSET_FRAC = 0.55            # fraction of own-max drift that counts as "jumped"
FWD = ['day14', 'day30', 'day90', 'day150', 'day270']
DAYS = [14, 30, 90, 150, 270]


def centroids(split):
    d = np.load(INF / f'{split}.npz')
    emb = d['embeddings'].astype(np.float32)
    lab = d['true_labels']
    return {int(c): emb[lab == c].mean(0) for c in np.unique(lab)
            if (lab == c).sum() >= MIN_EMB}


def build():
    ref = centroids('train')                    # day-0 reference
    classes = sorted(ref)
    ci = {c: i for i, c in enumerate(classes)}
    D = np.full((len(classes), len(FWD)), np.nan)
    for j, s in enumerate(FWD):
        for c, v in centroids(s).items():
            if c in ref:
                D[ci[c], j] = np.linalg.norm(v - ref[c])
    keep = np.isfinite(D).sum(1) >= len(FWD) - 1   # present in >=4 of 5 days
    return D[keep], np.array(DAYS)


def onset_step(D, days):
    n = D.shape[0]
    onset = np.full(n, len(days))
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
            step[i] = (len(pre) >= 1 and pre.mean() / max(tail.mean(), 1e-9) < 0.6) or o == 0
    return onset, step


def main():
    D, days = build()
    onset, step = onset_step(D, days)
    order = np.argsort(onset, kind='stable')
    Dp = D[order]
    rm = np.nanmax(Dp, 1, keepdims=True); rm[rm == 0] = 1
    Dn = np.ma.masked_invalid(Dp / rm)

    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    cmap = plt.cm.YlOrRd.copy(); cmap.set_bad('white')
    im = ax.imshow(Dn, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    oo = onset[order].astype(float); yv = np.arange(len(oo)); ok = oo < len(days)
    ax.plot(oo[ok], yv[ok], '.', color='black', ms=2.0, alpha=0.7)
    ax.set_xticks(range(len(days))); ax.set_xticklabels(days, fontsize=9)
    ax.set_xlabel('Days since training (time →)')
    ax.set_ylabel(f'Website class (sorted by drift-onset), n={D.shape[0]}')
    ax.set_title('Discrete per-class drift on WF TemporalDrift\n'
                 f'{(onset<len(days)).mean()*100:.0f}% teleport; '
                 f'{step.mean()*100:.0f}% clean step-like', fontsize=10)
    fig.colorbar(im, ax=ax, label='per-class drift (normalized to own max)',
                 fraction=0.046, pad=0.04)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'figs/wf_temporal/fig_wf_drift_onset.{ext}',
                    dpi=160 if ext == 'png' else None, bbox_inches='tight')
    print(f'{D.shape[0]} classes, {(onset<len(days)).mean()*100:.0f}% teleport, '
          f'{step.mean()*100:.0f}% step-like')
    print('saved figs/wf_temporal/fig_wf_drift_onset.{png,pdf}')


if __name__ == '__main__':
    main()
