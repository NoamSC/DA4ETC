#!/usr/bin/env python
"""5x5 grid of onset heatmaps, one per flow feature, all in the embedding-panel
style (per-row-normalized |deviation from reference week|, YlOrRd), sorted by the
embedding jump week with the embedding onset dots overlaid. Lets us see which raw
features carry the discrete jump. Out: figs_repro/onset_feat25_grid.png
"""
import glob, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF = 'results/inference/cesnet_mm_repro_w16_vanilla'; SRC = 16
MIN_EMB, MIN_WEEKS, ONSET_FRAC = 12, 18, 0.55

def wk(p): return int(os.path.basename(p).replace('WEEK-2022-', '').replace('.npz', ''))
def centroids(path):
    d = np.load(path); emb = d['embeddings'].astype(np.float32); lab = d['true_labels'][d['embedding_indices']]
    return {int(c): np.median(emb[lab == c], 0) for c in np.unique(lab) if (lab == c).sum() >= MIN_EMB}
def build_drift():
    fs = sorted(glob.glob(str(ROOT/INF/'WEEK-2022-*.npz')), key=wk); fwd = [f for f in fs if wk(f) > SRC]
    ref = centroids(ROOT/INF/f'WEEK-2022-{SRC:02d}.npz'); weeks = np.array([wk(f) for f in fwd])
    classes = sorted(ref); ci = {c: i for i, c in enumerate(classes)}
    D = np.full((len(classes), len(weeks)), np.nan)
    for j, f in enumerate(fwd):
        for c, v in centroids(f).items():
            if c in ref: D[ci[c], j] = np.linalg.norm(v - ref[c])
    keep = np.isfinite(D).sum(1) >= MIN_WEEKS
    kept = np.array([classes[i] for i in range(len(classes)) if keep[i]])
    return D[keep], weeks, kept
def onset_step(D, weeks):
    n = D.shape[0]; on = np.full(n, len(weeks))
    for i in range(n):
        row = D[i]; fin = np.isfinite(row); mx = np.nanmax(row) if fin.any() else 0
        if mx <= 0: continue
        thr = ONSET_FRAC*mx; idx = np.where(fin & (row >= thr))[0]
        if not len(idx): continue
        o = idx[0]; tail = row[o:][np.isfinite(row[o:])]
        if len(tail) and (tail >= thr).mean() >= 0.6: on[i] = o
    return on
def rownorm_dev(mat, wall, weeks, kept):
    widx = {int(w): k for k, w in enumerate(wall)}; refc = widx[SRC]
    V = np.full((len(kept), len(weeks)), np.nan)
    for i, c in enumerate(kept):
        base = mat[c, refc]
        if not np.isfinite(base): continue
        for j, w in enumerate(weeks):
            v = mat[c, widx[int(w)]]
            if np.isfinite(v): V[i, j] = abs(v - base)
    rm = np.nanmax(V, 1, keepdims=True); rm[rm == 0] = 1
    return np.ma.masked_invalid(V/rm)

D, weeks, kept = build_drift(); onset = onset_step(D, weeks)
order = np.argsort(onset, kind='stable'); onset = onset[order]; kept = kept[order]
z = np.load(ROOT/'results/critics_repro/onset_feat25_repro.npz', allow_pickle=True)
wall = z['weeks']; feats = list(z['feats'])
oo = onset.astype(float); yv = np.arange(len(kept)); ok = oo < len(weeks)
xt = list(range(0, len(weeks), 12))

fig, axes = plt.subplots(5, 5, figsize=(13, 12), sharex=True, sharey=True)
for i, f in enumerate(feats):
    ax = axes.ravel()[i]
    M = rownorm_dev(z[f'm{i}'], wall, weeks, kept)
    cm = plt.cm.YlOrRd.copy(); cm.set_bad('white')
    ax.imshow(M, aspect='auto', cmap=cm, vmin=0, vmax=1, interpolation='nearest')
    ax.plot(oo[ok], yv[ok], '.', color='black', ms=0.8, alpha=0.5)
    ax.set_title(f, fontsize=8); ax.set_xticks(xt); ax.set_xticklabels([str(t) for t in xt], fontsize=6)
    ax.tick_params(labelsize=6)
for ax in axes[-1]: ax.set_xlabel('week', fontsize=7)
for ax in axes[:, 0]: ax.set_ylabel('app', fontsize=7)
fig.suptitle('Per-application onset in 25 raw flow features (sorted by embedding jump week; per-row normalized |deviation from ref|)', fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.98])
out = ROOT/'figs_repro/onset_feat25_grid.png'
fig.savefig(out, dpi=130, bbox_inches='tight')
print('saved', out)
