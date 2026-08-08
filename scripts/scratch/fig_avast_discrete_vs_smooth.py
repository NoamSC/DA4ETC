#!/usr/bin/env python
"""Discriminate two hypotheses for how `avast` moves in latent space over weeks
16-51 (week-16 model), using a METRIC space (PCA-50, not t-SNE):

  H1  spatially DISCRETE, temporally CONTINUOUS: the year's flows live in a
      FIXED set of latent modes; each week is a mixture of the SAME stationary
      components with only the mixing WEIGHTS changing. Along the drift axis the
      peaks stay put; only their heights move.
  H2  SMOOTH in both time and space: the cloud itself translates; a single blob
      slides over the year. Peaks MOVE along the axis with week.

Four diagnostics (one figure):
 (A) density of the drift-axis projection s vs week (hexbin). Vertical bands that
     persist = fixed peaks (H1); a diagonal ridge = sliding peak (H2).
 (B) ridgeline KDE of s per week-bin. Do the modes stay at fixed s or slide?
 (C) reweight-vs-movement decomposition of the per-week centroid shift along the
     drift axis. observed = reweight(fixed modes, changing weights) + movement
     (modes themselves move). If the blue 'reweight-only' curve tracks the black
     observed curve, H1; if the red 'movement' residual is large, H2.
 (D) per-cluster mean-s over weeks. Flat lines = stationary modes (H1); trending
     lines = modes move (H2).

Prints: variance-of-s explained by week (R^2_week), bimodality coefficient of s,
and the fraction of the centroid drift captured by reweighting fixed modes
(for K in {5,10}).

Output: figs_repro/avast_discrete_vs_smooth.{png,pdf}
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
from scipy.stats import gaussian_kde, skew, kurtosis
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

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


def reweight_fraction(Xp, wk, weeks, u, gmu, K):
    """Fraction of the per-week drift-axis displacement explained by reweighting
    FIXED global modes (vs the modes themselves moving)."""
    km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(Xp)
    lab = km.labels_
    mu_c = np.array([Xp[lab == c].mean(0) for c in range(K)])   # global modes
    obs, rew = [], []
    for w in weeks:
        mem = wk == w
        w_ct = np.array([(lab[mem] == c).mean() for c in range(K)])
        observed = Xp[mem].mean(0)                              # = Σ w_ct μ_ct
        reweight = (w_ct[:, None] * mu_c).sum(0)                # Σ w_ct μ_c(global)
        obs.append((observed - gmu) @ u)
        rew.append((reweight - gmu) @ u)
    obs = np.array(obs); rew = np.array(rew)
    # projection coefficient of reweight-only onto observed displacement
    frac = float((rew @ obs) / (obs @ obs)) if obs @ obs > 0 else float('nan')
    return frac, obs, rew, lab, mu_c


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

    # drift axis u = principal direction of the per-week centroid trajectory
    cent = np.array([Xp[wk == w].mean(0) for w in weeks])
    u = PCA(n_components=1, random_state=SEED).fit(cent).components_[0]
    if (cent[-1] - cent[0]) @ u < 0:      # orient early->late
        u = -u
    s = (Xp - gmu) @ u                    # scalar drift-axis projection per flow

    # R^2 of week on s (between-week var / total var)
    wk_means = np.array([s[wk == w].mean() for w in weeks])
    wk_n = np.array([(wk == w).sum() for w in weeks])
    between = np.sum(wk_n * (wk_means - s.mean()) ** 2) / len(s)
    r2_week = between / s.var()
    # bimodality coefficient BC=(skew^2+1)/kurtosis ; >0.555 -> bimodal-ish
    g = skew(s); k = kurtosis(s, fisher=False)
    bc = (g ** 2 + 1) / k

    frac5, obs5, rew5, lab5, mu5 = reweight_fraction(Xp, wk, weeks, u, gmu, 5)
    frac10, *_ = reweight_fraction(Xp, wk, weeks, u, gmu, 10)

    print(f'{APP}: {len(Xp)} flows, weeks {weeks.min()}-{weeks.max()}')
    print(f'R^2_week (var of s explained by week) = {r2_week:.3f}')
    print(f'bimodality coefficient of s = {bc:.3f} (>0.555 ~ bimodal)')
    print(f'reweight-fixed-modes fraction of drift: K=5 {frac5:.2f}, '
          f'K=10 {frac10:.2f}')

    # ================================ FIGURE ================================
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    (axA, axB), (axC, axD) = axes

    # (A) density of s vs week
    hb = axA.hexbin(s, wk, gridsize=32, cmap='magma', bins='log', mincnt=1)
    axA.plot(wk_means, weeks, '-', color='cyan', lw=2, label='per-week mean $s$')
    axA.set_xlabel('drift-axis projection $s$ (PCA-50, metric)')
    axA.set_ylabel('week of 2022')
    axA.set_title('(A) density of $s$ vs week\n'
                  'vertical bands = fixed peaks (H1); diagonal ridge = sliding (H2)',
                  fontsize=10)
    axA.legend(fontsize=8, loc='lower right')
    fig.colorbar(hb, ax=axA, fraction=0.046, pad=0.02, label='log count')

    # (B) ridgeline KDE of s per week-bin
    nbin = 6
    edges = np.linspace(weeks.min(), weeks.max() + 1, nbin + 1)
    xx = np.linspace(s.min(), s.max(), 300)
    cmap = plt.cm.viridis(np.linspace(0, 1, nbin))
    off = 0.9 * (xx.max() - xx.min()) * 0  # not used; vertical offset below
    peak_locs = []
    for i in range(nbin):
        lo, hi = edges[i], edges[i + 1]
        sel = (wk >= lo) & (wk < hi)
        if sel.sum() < 20:
            continue
        kde = gaussian_kde(s[sel])
        dens = kde(xx); dens = dens / dens.max()
        base = i
        axB.fill_between(xx, base, base + dens, color=cmap[i], alpha=0.75, lw=0.8,
                         edgecolor='k')
        peak_locs.append((f'{int(lo)}-{int(hi)-1}', xx[np.argmax(dens)]))
    axB.set_yticks(range(nbin))
    axB.set_yticklabels([f'wk {int(edges[i])}-{int(edges[i+1])-1}'
                         for i in range(nbin)], fontsize=8)
    axB.set_xlabel('drift-axis projection $s$')
    axB.set_title('(B) $s$ distribution per week-bin (ridgeline)\n'
                  'peaks fixed = H1; peaks slide right = H2', fontsize=10)

    # (C) reweight-vs-movement decomposition (K=5)
    axC.plot(weeks, obs5, '-o', color='k', ms=4, lw=1.8,
             label='observed centroid shift ($\\cdot u$)')
    axC.plot(weeks, rew5, '--s', color='#2980b9', ms=3, lw=1.6,
             label='reweight fixed modes only (H1)')
    axC.plot(weeks, obs5 - rew5, '-.^', color='#c0392b', ms=3, lw=1.4,
             label='residual = modes move (H2)')
    axC.axhline(0, color='0.6', lw=0.7)
    axC.set_xlabel('week of 2022')
    axC.set_ylabel('displacement along drift axis')
    axC.set_title(f'(C) what drives the drift? K=5\n'
                  f'reweight explains {frac5*100:.0f}% (K=10: {frac10*100:.0f}%)',
                  fontsize=10)
    axC.legend(fontsize=8, loc='upper left'); axC.grid(alpha=0.25)

    # (D) per-cluster mean-s over weeks (mode stationarity), K=5
    K = 5
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for c in range(K):
        mc = lab5 == c
        ms_c = [s[mc & (wk == w)].mean() if (mc & (wk == w)).sum() >= 5
                else np.nan for w in weeks]
        axD.plot(weeks, ms_c, '-o', ms=3, lw=1.3, color=colors[c],
                 label=f'mode {c} ($\\bar s$)')
        axD.axhline((mu5[c] - gmu) @ u, color=colors[c], ls=':', lw=0.8, alpha=0.6)
    axD.set_xlabel('week of 2022')
    axD.set_ylabel('within-mode mean $s$')
    axD.set_title('(D) does each fixed mode stay put? (K=5)\n'
                  'flat = stationary modes (H1); trending = modes move (H2)',
                  fontsize=10)
    axD.legend(fontsize=7, ncol=2, loc='best'); axD.grid(alpha=0.25)

    fig.suptitle(
        f'{APP}: discrete-reweighting (H1) vs smooth-translation (H2)  |  '
        f'$R^2_{{week}}$={r2_week:.2f}, bimodality={bc:.2f}, '
        f'reweight-fraction={frac5:.2f}(K5)/{frac10:.2f}(K10)',
        fontsize=12, y=1.005)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/avast_discrete_vs_smooth.{ext}',
                    dpi=170 if ext == 'png' else None, bbox_inches='tight')
    print('wrote avast_discrete_vs_smooth to', OUT)


if __name__ == '__main__':
    main()
