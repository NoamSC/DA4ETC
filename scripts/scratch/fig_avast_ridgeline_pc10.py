#!/usr/bin/env python
"""Per-week ridgelines of the avast latent projection onto the FIRST 10 drift
components (PC1..PC10 of the per-week centroid trajectory in PCA-50 space),
laid out as a 2x5 grid. For each component: a sliding peak over weeks = smooth
translation along it; a peak that stays put = no drift on that axis.

Each panel title reports the component's share of the weekly-centroid-trajectory
variance (how much of the drift lives on that axis), its net peak shift, and the
fraction of week-to-week peak steps that go one way (monotonicity; ~0.5 = jitter).

Output: figs_repro/avast_ridgeline_pc10.{png,pdf}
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
NCOMP = 10
OVER = 1.7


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


def ridgeline(ax, s, wk, weeks, cmap):
    xx = np.linspace(s.min(), s.max(), 300)
    nW = len(weeks)
    peaks = []
    for i, w in enumerate(weeks):
        sw = s[wk == w]
        kde = gaussian_kde(sw)
        d = kde(xx); d = d / d.max()
        ax.fill_between(xx, i, i + OVER * d, color=cmap[i], alpha=0.85,
                        lw=0.4, edgecolor='k', zorder=nW - i)
        pk = xx[np.argmax(d)]; peaks.append(pk)
    ax.plot(peaks, np.arange(nW) + 0.5, '-', color='red', lw=1.1, alpha=0.85,
            zorder=nW + 2)
    ax.set_ylim(-0.5, nW + OVER + 0.5)
    return np.array(peaks)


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
    pc = PCA(n_components=NCOMP, random_state=SEED).fit(cent)
    evr = pc.explained_variance_ratio_
    comps = pc.components_.copy()
    # orient each component early->late for readability
    for j in range(NCOMP):
        if (cent[-1] - cent[0]) @ comps[j] < 0:
            comps[j] = -comps[j]

    cmap = plt.cm.viridis(np.linspace(0, 1, len(weeks)))
    fig, axes = plt.subplots(2, 5, figsize=(18, 12), sharey=True)
    print(f'{APP}: centroid-path EVR (PC1..10):',
          ' '.join(f'{e:.2f}' for e in evr))
    for j in range(NCOMP):
        ax = axes[j // 5, j % 5]
        s = (Xp - gmu) @ comps[j]
        peaks = ridgeline(ax, s, wk, weeks, cmap)
        mono = np.mean(np.diff(peaks) > 0)
        shift = peaks[-1] - peaks[0]
        ax.set_title(f'PC{j+1}: {evr[j]*100:.0f}% of motion\n'
                     f'$\\Delta$peak={shift:+.1f}, monotone={mono:.2f}',
                     fontsize=9)
        ax.grid(axis='x', alpha=0.2)
        if j % 5 == 0:
            ax.set_yticks(np.arange(0, len(weeks), 3))
            ax.set_yticklabels([f'wk {int(weeks[i])}'
                                for i in range(0, len(weeks), 3)], fontsize=7)
        print(f'  PC{j+1}: evr={evr[j]:.2f} dpeak={shift:+.2f} mono={mono:.2f}')

    fig.suptitle(f'{APP}: per-week ridgeline on the first {NCOMP} drift '
                 f'components (sliding peak = translation; fixed peak = no drift)',
                 fontsize=13, y=0.997)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/avast_ridgeline_pc10.{ext}',
                    dpi=150 if ext == 'png' else None, bbox_inches='tight')
    print('wrote avast_ridgeline_pc10 to', OUT)


if __name__ == '__main__':
    main()
