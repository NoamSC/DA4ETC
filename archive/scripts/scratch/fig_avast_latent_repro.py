#!/usr/bin/env python
"""Visualize how `avast` (class 28) flows move through the week-16 model's latent
feature space over the deployment year (weeks 16-52). Three figures answer:
smooth drift, or a fixed set of latent clusters whose flow proportions change?

Inputs : results/inference/cesnet_mm_repro_w16_vanilla/WEEK-2022-{w}.npz
         (embeddings [M,600] subsampled, embedding_indices -> true_labels)
Outputs: figs_repro/avast_latent_{map_by_week,cluster_proportions,drift_quant}.png/.pdf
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
from matplotlib import cm
from matplotlib.colors import Normalize
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist

from data_utils.cesnet_labels import load_label_mapping

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
INF = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
OUT = f'{ROOT}/figs_repro'
APP = 'avast'
W_LO, W_HI = 16, 52          # deployment window (week-16 source)
MIN_WEEK_N = 15              # drop weeks with too few avast embeddings for a stable centroid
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
    # drop sparse weeks so centroids/proportions are trustworthy
    counts = {w: int((wk == w).sum()) for w in np.unique(wk)}
    keep_weeks = np.array([w for w in sorted(counts) if counts[w] >= MIN_WEEK_N])
    m = np.isin(wk, keep_weeks)
    X, wk = X[m], wk[m]
    weeks = np.array(sorted(np.unique(wk)))
    print(f'{APP}: {len(X)} embeddings, {len(weeks)} weeks '
          f'({weeks.min()}-{weeks.max()}); per-week counts:',
          {int(w): counts[w] for w in weeks})

    # standardize + PCA(50) for both t-SNE and clustering
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Xp = PCA(n_components=50, random_state=SEED).fit_transform(Xs)

    # ---- choose K by silhouette on the PCA space (global, time-agnostic) ----
    best = None
    for K in range(2, 7):
        km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(Xp)
        s = silhouette_score(Xp, km.labels_, sample_size=min(4000, len(Xp)),
                             random_state=SEED)
        print(f'  K={K} silhouette={s:.3f}')
        if best is None or s > best[0]:
            best = (s, K, km)
    sil, K, km = best
    lab = km.labels_
    print(f'  -> chose K={K} (silhouette={sil:.3f})')

    # relabel clusters by their mean week so colors read chronologically
    order = np.argsort([wk[lab == c].mean() for c in range(K)])
    remap = {old: new for new, old in enumerate(order)}
    lab = np.array([remap[c] for c in lab])

    # ---- 2D t-SNE (joint over all weeks) ----
    tsne = TSNE(n_components=2, perplexity=30, init='pca',
                random_state=SEED, learning_rate='auto')
    Z = tsne.fit_transform(Xp)

    # ================= FIG 1: latent map colored by week + centroid path =====
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    norm = Normalize(vmin=weeks.min(), vmax=weeks.max())
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=wk, cmap='viridis', norm=norm,
                    s=10, alpha=0.55, edgecolors='none')
    # per-week centroids in t-SNE space, connected in time order
    cent = np.array([Z[wk == w].mean(0) for w in weeks])
    ax.plot(cent[:, 0], cent[:, 1], '-', color='0.15', lw=1.4, alpha=0.9,
            zorder=5)
    ax.scatter(cent[:, 0], cent[:, 1], c=weeks, cmap='viridis', norm=norm,
               s=90, edgecolors='k', linewidths=1.0, zorder=6)
    ax.annotate(f'week {weeks.min()}', cent[0], fontsize=9, weight='bold',
                zorder=7)
    ax.annotate(f'week {weeks.max()}', cent[-1], fontsize=9, weight='bold',
                zorder=7)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label('week of 2022')
    ax.set_title(f'{APP}: latent-space flows over the year (t-SNE), '
                 f'colored by week', fontsize=11)
    ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/avast_latent_map_by_week.{ext}',
                    dpi=200 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)

    # ================= FIG 2: cluster proportions over time ==================
    # (a) t-SNE colored by GLOBAL cluster id; (b) stacked per-week proportions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))
    cmapK = cm.get_cmap('tab10', K)
    for c in range(K):
        mc = lab == c
        wspan = f'{int(wk[mc].min())}-{int(wk[mc].max())}'
        ax1.scatter(Z[mc, 0], Z[mc, 1], s=10, alpha=0.6, color=cmapK(c),
                    edgecolors='none',
                    label=f'cluster {c} (weeks {wspan})')
    ax1.set_title(f'{APP}: {K} global latent clusters (time-agnostic KMeans)',
                  fontsize=11)
    ax1.set_xlabel('t-SNE 1'); ax1.set_ylabel('t-SNE 2')
    ax1.legend(fontsize=8, loc='best'); ax1.grid(alpha=0.2)

    prop = np.zeros((len(weeks), K))
    for i, w in enumerate(weeks):
        l = lab[wk == w]
        for c in range(K):
            prop[i, c] = (l == c).mean()
    ax2.stackplot(weeks, prop.T, colors=[cmapK(c) for c in range(K)],
                  labels=[f'cluster {c}' for c in range(K)], alpha=0.85)
    ax2.set_xlim(weeks.min(), weeks.max())
    ax2.set_ylim(0, 1)
    ax2.set_title(f'{APP}: per-week share of flows in each latent cluster',
                  fontsize=11)
    ax2.set_xlabel('week of 2022'); ax2.set_ylabel('fraction of flows')
    ax2.legend(fontsize=8, loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/avast_cluster_proportions.{ext}',
                    dpi=200 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)

    # ================= FIG 3: smooth-vs-discrete diagnostics ================
    # centroids in the PCA(50) space (metric space; t-SNE distances aren't metric)
    cpca = np.array([Xp[wk == w].mean(0) for w in weeks])
    ref = cpca[0]                                   # week-16 reference centroid
    d_ref = np.linalg.norm(cpca - ref, axis=1)      # distance from reference
    d_step = np.r_[0, np.linalg.norm(np.diff(cpca, axis=0), axis=1)]  # wk-to-wk
    D = cdist(cpca, cpca)                            # pairwise week centroid dist

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 4.8),
                                   gridspec_kw={'width_ratios': [1.15, 1.0]})
    axA.plot(weeks, d_ref, '-o', color='#c0392b', ms=4, lw=1.8,
             label='distance from week-16 centroid')
    axA.plot(weeks, d_step, '-s', color='#2980b9', ms=3, lw=1.2, alpha=0.8,
             label='week-to-week centroid step')
    axA.set_xlabel('week of 2022')
    axA.set_ylabel('centroid distance (PCA-50 space)')
    axA.set_title(f'{APP}: latent centroid movement over time', fontsize=11)
    axA.grid(alpha=0.25); axA.legend(fontsize=9)

    im = axB.imshow(D, cmap='magma', origin='lower',
                    extent=[weeks.min(), weeks.max(), weeks.min(), weeks.max()])
    axB.set_title(f'{APP}: pairwise week centroid distance', fontsize=11)
    axB.set_xlabel('week'); axB.set_ylabel('week')
    cb = fig.colorbar(im, ax=axB, fraction=0.046, pad=0.02)
    cb.set_label('centroid distance')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/avast_drift_quant.{ext}',
                    dpi=200 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)

    # ---- printed diagnostics to interpret smooth vs proportion-shift ----
    print('\n=== interpretation stats ===')
    print('cluster mean-week / week-std / overall share:')
    for c in range(K):
        mc = lab == c
        print(f'  cluster {c}: mean_wk={wk[mc].mean():.1f} '
              f'std_wk={wk[mc].std():.1f} share={mc.mean():.2f} '
              f'n={int(mc.sum())}')
    # if clusters are time-slices (smooth drift), week-std is small and
    # cluster<->week correlation is high; if fixed clusters with shifting
    # proportions, week-std is large and proportions move gradually/abruptly.
    from numpy import corrcoef
    print(f'corr(cluster_id, week) = {corrcoef(lab, wk)[0,1]:.3f}')
    print(f'max week-to-week centroid step at week '
          f'{int(weeks[np.argmax(d_step)])} (step={d_step.max():.2f}); '
          f'median step={np.median(d_step[1:]):.2f}')
    print('wrote 3 figures to', OUT)


if __name__ == '__main__':
    main()
