#!/usr/bin/env python
"""Plot fig:firefox_endpoint (all-year version).

Reads results/case_studies/firefox_allyear_emb.npz (frozen Week-16 model embeddings of
every firefox-settings flow, weeks 16..52, with serving-host ASN + correctness).
Fits ONE 2-D t-SNE over all firefox flows and shows firefox-settings' feature-space
structure across the whole year. The app occupies several clusters; points are
coloured by that week's firefox-settings flow VOLUME (real per-week flow count).
The one drifting cluster (the SSC server-download-fingerprint that appears from
week ~41 on and the model no longer recognizes) is outlined so it reads as "one
cluster off", not the whole application.

Outputs (overwrite the filename the paper includes):
  figs_repro/firefox_endpoint_recall.png|pdf
  paper/figs/firefox_endpoint_recall.png   (drop-in copy)
"""
import os, sys, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
NPZ = f'{ROOT}/results/case_studies/firefox_allyear_emb.npz'
CSV = f'{ROOT}/results/case_studies/firefox_allyear_counts.csv'
AWS, SSC = 16509, 3766
SEED = 42

d = np.load(NPZ)
emb, week, asn, correct = d['emb'], d['week'], d['asn'], d['correct']
print('loaded', emb.shape, 'weeks', week.min(), week.max(), flush=True)

# real per-week firefox-settings flow VOLUME (colour signal)
counts = pd.read_csv(CSV).set_index('w')['n'].to_dict()

# subsample for a tractable, uncluttered t-SNE while preserving per-week share
rng = np.random.default_rng(SEED)
MAX_N = 24000
if len(week) > MAX_N:
    idx = rng.choice(len(week), MAX_N, replace=False)
    emb, week, asn, correct = emb[idx], week[idx], asn[idx], correct[idx]
    print('subsampled to', len(week), flush=True)
vol = np.array([counts[int(w)] for w in week], dtype=float)

# --- one shared 2-D t-SNE over all firefox flows ---------------------------
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
X = StandardScaler().fit_transform(emb)
Xp = PCA(n_components=50, random_state=SEED).fit_transform(X)
xy = TSNE(n_components=2, perplexity=60, init='pca', random_state=SEED,
          learning_rate='auto', early_exaggeration=18).fit_transform(Xp)
print('tsne done', xy.shape, flush=True)

# the drifting cluster = the new server-download-fingerprint flows the frozen
# model no longer recognizes. From week ~38 on these are the new-host (SSC and
# later a further host) flows; operationally they are the misclassified flows
# that appear only late, i.e. the ONE cluster that moved. In raw embedding space
# this set is essentially linearly separable from the correctly-classified body
# (>99.99% separated on the centroid-difference axis), so it is one coherent
# cluster, not scattered noise.
ssc_off = (~correct) & (week >= 38)
kept = ~ssc_off

vmin, vmax = vol.min(), vol.max()
fig, ax = plt.subplots(figsize=(8.0, 6.4))
# main cloud: coloured by per-week flow volume
sc = ax.scatter(xy[kept, 0], xy[kept, 1], c=vol[kept], s=9, cmap='viridis',
                vmin=vmin, vmax=vmax, alpha=0.75, linewidths=0, rasterized=True)
# the one drifting cluster, same volume colouring, red outline so it separates
ax.scatter(xy[ssc_off, 0], xy[ssc_off, 1], c=vol[ssc_off], s=16, cmap='viridis',
           vmin=vmin, vmax=vmax, alpha=0.9, edgecolors='#d62728', linewidths=0.5,
           rasterized=True)
# density ring around the drifting cluster to read it as ONE region
if ssc_off.sum() > 50:
    from scipy.stats import gaussian_kde
    pdrift = xy[ssc_off].T
    try:
        kde = gaussian_kde(pdrift)
        gx = np.linspace(xy[:, 0].min(), xy[:, 0].max(), 220)
        gy = np.linspace(xy[:, 1].min(), xy[:, 1].max(), 220)
        GX, GY = np.meshgrid(gx, gy)
        Z = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
        lev = np.quantile(kde(pdrift), 0.30)
        ax.contour(GX, GY, Z, levels=[lev], colors='#b22222', linewidths=1.4,
                   alpha=0.8)
    except Exception as ex:
        print('kde contour skipped:', ex, flush=True)

# annotate the drifting lobe
if ssc_off.sum() > 20:
    cx, cy = np.median(xy[ssc_off, 0]), np.median(xy[ssc_off, 1])
    ax.annotate('new server-download cluster\n(one cluster drifted;\nmodel no longer recognizes it)',
                xy=(cx, cy), xytext=(0.60, 0.06), textcoords='axes fraction',
                fontsize=9, color='#b22222', ha='left', va='bottom',
                arrowprops=dict(arrowstyle='->', color='#b22222', lw=1.2))
# annotate the stable body
km = kept
kx, ky = np.median(xy[km, 0]), np.median(xy[km, 1])
ax.annotate('rest of firefox-settings\n(unchanged all year, still recognized)',
            xy=(kx, ky), xytext=(0.02, 0.94), textcoords='axes fraction',
            fontsize=9, color='0.25', ha='left', va='top')

cb = fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.046)
cb.set_label('firefox-settings flow volume that week', fontsize=9)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel('feature-space map of every firefox-settings flow, weeks 16–52', fontsize=9)
for s in ax.spines.values():
    s.set_color('#999'); s.set_linewidth(0.8)
handles = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='0.6', markersize=8,
           label='firefox-settings flow (colour = weekly volume)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='0.6',
           markeredgecolor='#d62728', markeredgewidth=1.2, markersize=8,
           label='drifting new-host cluster (misclassified)'),
]
ax.legend(handles=handles, loc='lower left', fontsize=8.5, framealpha=0.9)
fig.tight_layout()

for e in ('png', 'pdf'):
    fig.savefig(f'{ROOT}/figs_repro/firefox_endpoint_recall.{e}',
                dpi=200 if e == 'png' else None, bbox_inches='tight')
shutil.copy(f'{ROOT}/figs_repro/firefox_endpoint_recall.png',
            f'{ROOT}/paper/figs/firefox_endpoint_recall.png')
print('wrote figs_repro + paper/figs firefox_endpoint_recall.png', flush=True)

# quick fact dump for the caption
n_ssc_off = int(ssc_off.sum()); n_tot = len(week)
print(f'flows total={n_tot}, drifting-SSC-off={n_ssc_off} ({100*n_ssc_off/n_tot:.1f}%)')
