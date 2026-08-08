#!/usr/bin/env python
"""Per-week ridgeline of the avast latent projection onto the FIRST and SECOND
drift components (PC1 and PC2 of the per-week centroid trajectory in PCA-50
space). PC1 = dominant direction of centroid motion (the "drift axis" used
before); PC2 = the second-most-important direction of centroid motion.

For each component: peak slides over weeks -> smooth translation along it;
peaks fixed with only height changing -> reweighting of fixed modes.

Prints the fraction of the weekly-centroid-trajectory variance each PC explains
(so we know whether PC2 is real structured drift or near-noise).

Output: figs_repro/avast_ridgeline_pc12.{png,pdf}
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
OVER = 2.4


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


def ridgeline(ax, s, wk, weeks, title):
    xx = np.linspace(s.min(), s.max(), 400)
    nW = len(weeks)
    cmap = plt.cm.viridis(np.linspace(0, 1, nW))
    peaks = []
    for i, w in enumerate(weeks):
        sw = s[wk == w]
        kde = gaussian_kde(sw)
        d = kde(xx); d = d / d.max()
        ax.fill_between(xx, i, i + OVER * d, color=cmap[i], alpha=0.85,
                        lw=0.6, edgecolor='k', zorder=nW - i)
        pk = xx[np.argmax(d)]; peaks.append(pk)
        ax.plot([pk], [i + OVER * d.max()], 'v', color='red', ms=4, zorder=nW + 1)
    ax.plot(peaks, np.arange(nW) + OVER, '-', color='red', lw=1.2, alpha=0.8,
            zorder=nW + 2, label='per-week peak')
    ax.set_yticks(np.arange(nW))
    ax.set_yticklabels([f'wk {int(w)}' for w in weeks], fontsize=6.5)
    ax.set_ylim(-0.5, nW + OVER + 0.5)
    ax.set_title(title, fontsize=10)
    ax.grid(axis='x', alpha=0.25)
    return peaks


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
    pc = PCA(n_components=2, random_state=SEED).fit(cent)
    evr = pc.explained_variance_ratio_
    u1, u2 = pc.components_[0], pc.components_[1]
    if (cent[-1] - cent[0]) @ u1 < 0:
        u1 = -u1
    s1 = (Xp - gmu) @ u1
    s2 = (Xp - gmu) @ u2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 0.34 * len(weeks) + 1.8),
                                   sharey=True)
    p1 = ridgeline(ax1, s1, wk, weeks,
                   f'PC1 of centroid path (drift axis) '
                   f'-- {evr[0]*100:.0f}% of centroid motion')
    p2 = ridgeline(ax2, s2, wk, weeks,
                   f'PC2 of centroid path '
                   f'-- {evr[1]*100:.0f}% of centroid motion')
    ax1.set_xlabel('projection $s_1$ (PC1)')
    ax2.set_xlabel('projection $s_2$ (PC2)')
    ax1.legend(fontsize=8, loc='lower right')
    fig.suptitle(f'{APP}: per-week ridgeline on the two drift components '
                 f'(peak slides = smooth translation; peak fixed = reweighting)',
                 fontsize=11, y=1.005)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/avast_ridgeline_pc12.{ext}',
                    dpi=160 if ext == 'png' else None, bbox_inches='tight')
    print(f'{APP}: centroid-path EVR PC1={evr[0]:.2f} PC2={evr[1]:.2f}')
    print(f'PC1 peak wk{int(weeks[0])}={p1[0]:.2f}->wk{int(weeks[-1])}={p1[-1]:.2f} '
          f'(monotone {np.mean(np.diff(p1)>0):.2f})')
    print(f'PC2 peak wk{int(weeks[0])}={p2[0]:.2f}->wk{int(weeks[-1])}={p2[-1]:.2f} '
          f'(monotone {np.mean(np.diff(p2)>0):.2f})')
    print('wrote avast_ridgeline_pc12 to', OUT)


if __name__ == '__main__':
    main()
