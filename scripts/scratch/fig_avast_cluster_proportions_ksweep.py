#!/usr/bin/env python
"""Sweep the number of latent clusters K for `avast` and show, for each K, both
the global (time-agnostic) KMeans clustering in t-SNE space and the per-week
share of flows in each cluster. Answers whether the "fixed sub-modes whose
proportions shift over time" reading is robust to cluster granularity.

Reuses the loading/PCA/t-SNE of fig_avast_latent_repro.py; t-SNE layout is
computed once and reused for every K (only the coloring changes).

K values: {2,3,5,10,15,30}. Clusters are reordered by mean week so the viridis
color ramp reads chronologically (dark = early modes, yellow = late modes).

Outputs: figs_repro/avast_cluster_proportions_ksweep.{png,pdf}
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
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from data_utils.cesnet_labels import load_label_mapping

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
INF = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
OUT = f'{ROOT}/figs_repro'
APP = 'avast'
W_LO, W_HI = 16, 52
MIN_WEEK_N = 15
SEED = 42
KS = [2, 3, 5, 10, 15, 30]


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
    print(f'{APP}: {len(X)} embeddings, {len(weeks)} weeks '
          f'({weeks.min()}-{weeks.max()})')

    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Xp = PCA(n_components=50, random_state=SEED).fit_transform(Xs)
    tsne = TSNE(n_components=2, perplexity=30, init='pca',
                random_state=SEED, learning_rate='auto')
    Z = tsne.fit_transform(Xp)

    nK = len(KS)
    fig, axes = plt.subplots(nK, 2, figsize=(12, 3.6 * nK),
                             gridspec_kw={'width_ratios': [1.0, 1.15]})
    if nK == 1:
        axes = axes[None, :]

    for row, K in enumerate(KS):
        km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(Xp)
        lab = km.labels_
        try:
            sil = silhouette_score(Xp, lab, sample_size=min(4000, len(Xp)),
                                   random_state=SEED)
        except Exception:
            sil = float('nan')
        # reorder clusters by mean week -> chronological color ramp
        order = np.argsort([wk[lab == c].mean() for c in range(K)])
        remap = {old: new for new, old in enumerate(order)}
        lab = np.array([remap[c] for c in lab])
        colors = plt.cm.viridis(np.linspace(0, 1, K))

        axL, axR = axes[row, 0], axes[row, 1]

        # left: t-SNE layout colored by global cluster id
        for c in range(K):
            mc = lab == c
            axL.scatter(Z[mc, 0], Z[mc, 1], s=8, alpha=0.55, color=colors[c],
                        edgecolors='none')
        axL.set_title(f'K={K}: {K} global latent clusters '
                      f'(silhouette={sil:.3f})', fontsize=10)
        axL.set_xlabel('t-SNE 1'); axL.set_ylabel('t-SNE 2')
        axL.grid(alpha=0.2)

        # right: per-week share of flows in each cluster (stacked)
        prop = np.zeros((len(weeks), K))
        for i, w in enumerate(weeks):
            l = lab[wk == w]
            for c in range(K):
                prop[i, c] = (l == c).mean()
        axR.stackplot(weeks, prop.T, colors=colors, alpha=0.9)
        axR.set_xlim(weeks.min(), weeks.max())
        axR.set_ylim(0, 1)
        axR.set_title(f'K={K}: per-week share of flows per cluster '
                      f'(dark=early, yellow=late)', fontsize=10)
        axR.set_xlabel('week of 2022'); axR.set_ylabel('fraction of flows')
        print(f'  K={K}: silhouette={sil:.3f}')

    fig.suptitle(f'{APP}: latent-cluster proportions over weeks '
                 f'{weeks.min()}-{weeks.max()}, swept over K',
                 fontsize=13, y=1.002)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/avast_cluster_proportions_ksweep.{ext}',
                    dpi=170 if ext == 'png' else None, bbox_inches='tight')
    print('wrote avast_cluster_proportions_ksweep to', OUT)


if __name__ == '__main__':
    main()
