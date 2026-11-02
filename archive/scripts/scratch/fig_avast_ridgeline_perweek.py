#!/usr/bin/env python
"""Panel (B) of fig_avast_discrete_vs_smooth, but ONE ridgeline per individual
week (not 6 bins): the KDE of the drift-axis projection s for every week 16-51,
so the peak's week-by-week motion is visible at full resolution.

If the peak location slides monotonically week to week -> smooth translation (H2).
If peaks stay at fixed s and only heights change -> fixed modes reweighting (H1).

Output: figs_repro/avast_ridgeline_perweek.{png,pdf}
"""
import glob
import os
import sys
from pathlib import Path

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA

from data_utils.cesnet_labels import load_label_mapping

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
INF = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
OUT = f'{ROOT}/figs_repro'
APP = 'avast'
W_LO, W_HI = 16, 52
MIN_WEEK_N = 15
SEED = 42


def load_avast():
    name2idx, _ = load_label_mapping(Path(DATASET))
    ai = name2idx[APP]
    X, wk = [], []
    for f in sorted(glob.glob(f'{INF}/WEEK-2022-*.npz')):
        w = int(os.path.basename(f)[10:12])
        if not (W_LO <= w <= W_HI):
            continue
        z = np.load(f)
        ei, tl = z['embedding_indices'], z['true_labels']
        mask = tl[ei] == ai
        if mask.sum() == 0:
            continue
        X.append(z['embeddings'][mask])
        wk.append(np.full(int(mask.sum()), w))
    return np.concatenate(X), np.concatenate(wk)


def main():
    os.makedirs(OUT, exist_ok=True)
    X, wk = load_avast()
    counts = {w: int((wk == w).sum()) for w in np.unique(wk)}
    keep = np.array([w for w in sorted(counts) if counts[w] >= MIN_WEEK_N])
    m = np.isin(wk, keep)
    X, wk = X[m], wk[m]
    weeks = np.array(sorted(np.unique(wk)))

    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Xp = PCA(n_components=50, random_state=SEED).fit_transform(Xs)
    gmu = Xp.mean(0)
    cent = np.array([Xp[wk == w].mean(0) for w in weeks])
    u = PCA(n_components=1, random_state=SEED).fit(cent).components_[0]
    if (cent[-1] - cent[0]) @ u < 0:
        u = -u
    s = (Xp - gmu) @ u

    xx = np.linspace(s.min(), s.max(), 400)
    nW = len(weeks)
    OVER = 2.4                       # vertical overlap factor (>1 = overlapping)
    cmap = plt.cm.viridis(np.linspace(0, 1, nW))

    fig, ax = plt.subplots(figsize=(8.5, 0.34 * nW + 1.5))
    peaks = []
    for i, w in enumerate(weeks):
        sw = s[wk == w]
        kde = gaussian_kde(sw)
        d = kde(xx); d = d / d.max()
        base = i
        ax.fill_between(xx, base, base + OVER * d, color=cmap[i], alpha=0.85,
                        lw=0.6, edgecolor='k', zorder=nW - i)
        pk = xx[np.argmax(d)]
        peaks.append(pk)
        ax.plot([pk], [base + OVER * d.max()], 'v', color='red', ms=4,
                zorder=nW + 1)
    # peak trajectory connecting the per-week modes
    ax.plot(peaks, np.arange(nW) + OVER, '-', color='red', lw=1.2, alpha=0.8,
            zorder=nW + 2, label='per-week peak (mode) of $s$')

    ax.set_yticks(np.arange(nW))
    ax.set_yticklabels([f'wk {int(w)}' for w in weeks], fontsize=7)
    ax.set_ylim(-0.5, nW + OVER + 0.5)
    ax.set_xlabel('drift-axis projection $s$ (PCA-50, metric)')
    ax.set_title(f'{APP}: per-week distribution of $s$ (ridgeline, one row/week)\n'
                 f'peak slides right = smooth translation (H2); '
                 f'peaks fixed, heights change = reweighting (H1)', fontsize=10)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/avast_ridgeline_perweek.{ext}',
                    dpi=170 if ext == 'png' else None, bbox_inches='tight')
    print(f'{APP}: peak s week{int(weeks[0])}={peaks[0]:.2f} -> '
          f'week{int(weeks[-1])}={peaks[-1]:.2f}; '
          f'monotone frac={np.mean(np.diff(peaks) > 0):.2f}')
    print('wrote avast_ridgeline_perweek to', OUT)


if __name__ == '__main__':
    main()
