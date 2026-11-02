#!/usr/bin/env python
"""Compare normalization schemes for the raw-feature onset panels (mean packet
size, mean IAT), all under the shared embedding jump-week sort, to pick the one
that surfaces the discrete jumps most cleanly. Writes a comparison grid PNG.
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
    fs = sorted(glob.glob(str(ROOT / INF / 'WEEK-2022-*.npz')), key=wk); fwd = [f for f in fs if wk(f) > SRC]
    ref = centroids(ROOT / INF / f'WEEK-2022-{SRC:02d}.npz'); weeks = np.array([wk(f) for f in fwd])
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

D, weeks, kept = build_drift(); onset = onset_step(D, weeks)
order = np.argsort(onset, kind='stable'); onset = onset[order]; kept = kept[order]
ppi = np.load(ROOT/'results/critics_repro/onset_ppi_features_repro.npz'); wall = ppi['weeks']
widx = {int(w): k for k, w in enumerate(wall)}; refc = widx[SRC]

def raw_feature(mat):
    V = np.full((len(kept), len(weeks)), np.nan)
    for i, c in enumerate(kept):
        for j, w in enumerate(weeks):
            V[i, j] = mat[c, widx[int(w)]]
    r = mat[kept, refc]
    return V, r

def scheme(V, r, kind):
    dev = np.abs(V - r[:, None])
    if kind == 'perrow_abs':
        rm = np.nanmax(dev, 1, keepdims=True); rm[rm == 0] = 1; return dev/rm
    if kind == 'global_abs':
        g = np.nanpercentile(dev, 98); return np.clip(dev/g, 0, 1)
    if kind == 'relative':
        rel = dev/(np.abs(r[:, None])+1e-6); rm = np.nanmax(rel, 1, keepdims=True); rm[rm == 0] = 1; return rel/rm
    if kind == 'zscore':
        mu = np.nanmean(V, 1, keepdims=True); sd = np.nanstd(V, 1, keepdims=True); sd[sd == 0] = 1
        return np.clip(np.abs(V-mu)/sd/3.0, 0, 1)
    if kind == 'robust_perrow':
        p = np.nanpercentile(dev, 90, axis=1, keepdims=True); p[p == 0] = 1; return np.clip(dev/p, 0, 1)

PSv, PSr = raw_feature(ppi['ps_mat']); IATv, IATr = raw_feature(ppi['iat_mat'])
schemes = ['perrow_abs', 'global_abs', 'relative', 'zscore', 'robust_perrow']
oo = onset.astype(float); yv = np.arange(len(kept)); ok = oo < len(weeks)
fig, axes = plt.subplots(2, len(schemes), figsize=(3.2*len(schemes), 7), sharey=True)
for col, sc in enumerate(schemes):
    for row, (V, r, lab) in enumerate([(PSv, PSr, 'pkt size'), (IATv, IATr, 'IAT')]):
        M = np.ma.masked_invalid(scheme(V, r, sc)); ax = axes[row, col]
        cm = plt.cm.YlGnBu.copy() if row == 0 else plt.cm.PuRd.copy(); cm.set_bad('white')
        ax.imshow(M, aspect='auto', cmap=cm, vmin=0, vmax=1, interpolation='nearest')
        ax.plot(oo[ok], yv[ok], '.', color='black', ms=1.0, alpha=0.55)
        if row == 0: ax.set_title(sc, fontsize=9)
        if col == 0: ax.set_ylabel(f'{lab}\napplication', fontsize=8)
        ax.set_xticks([]);
fig.suptitle('onset feature-drift normalization variants (top=mean pkt size, bottom=mean IAT)', fontsize=10)
fig.tight_layout()
out = ROOT/'figs_repro/onset_ppi_normvariants.png'
fig.savefig(out, dpi=140, bbox_inches='tight')
print('saved', out)
