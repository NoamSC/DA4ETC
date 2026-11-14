#!/usr/bin/env python
"""Extended fig:onset (Figure 2): the SAME per-application onset heatmap, now in
THREE panels sharing one row order (sorted by embedding-drift onset week):
  (a) normalized embedding drift                    [original]
  (b) normalized change in MEAN PACKET SIZE (PPI)   [new]
  (c) normalized change in MEAN INTER-ARRIVAL TIME  [new]
Same 161 trackable apps, same Week-16 reference, same onset dots (from the
embedding panel) overlaid on all three so alignment of the jump is visible.

Reads embeddings from the frozen inference npz (embedding drift) and the raw-PPI
per-app features from onset_ppi_features_repro.npz (stage 1). Writes
figs_repro/fig_driftmap_single_big.{png,pdf} + copy to paper/figs/.
"""
import glob, os, shutil
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF = 'results/inference/cesnet_mm_repro_w16_vanilla'
SRC = 16
MIN_EMB, MIN_WEEKS, ONSET_FRAC = 12, 18, 0.55

def wk(p): return int(os.path.basename(p).replace('WEEK-2022-', '').replace('.npz', ''))

def centroids(path, stat='median'):
    d = np.load(path); emb = d['embeddings'].astype(np.float32)
    lab = d['true_labels'][d['embedding_indices']]
    agg = (lambda x: np.median(x, 0)) if stat == 'median' else (lambda x: x.mean(0))
    return {int(c): agg(emb[lab == c]) for c in np.unique(lab) if (lab == c).sum() >= MIN_EMB}

def build_drift():
    fs = sorted(glob.glob(str(ROOT / INF / 'WEEK-2022-*.npz')), key=wk)
    fwd = [f for f in fs if wk(f) > SRC]
    ref = centroids(ROOT / INF / f'WEEK-2022-{SRC:02d}.npz')
    weeks = np.array([wk(f) for f in fwd]); classes = sorted(ref); ci = {c: i for i, c in enumerate(classes)}
    D = np.full((len(classes), len(weeks)), np.nan)
    for j, f in enumerate(fwd):
        for c, v in centroids(f).items():
            if c in ref: D[ci[c], j] = np.linalg.norm(v - ref[c])
    keep = np.isfinite(D).sum(1) >= MIN_WEEKS
    kept = np.array([classes[i] for i in range(len(classes)) if keep[i]])
    return D[keep], weeks, kept

def onset_step(D, weeks):
    n = D.shape[0]; onset = np.full(n, len(weeks))
    for i in range(n):
        row = D[i]; fin = np.isfinite(row); mx = np.nanmax(row) if fin.any() else 0
        if mx <= 0: continue
        thr = ONSET_FRAC * mx; idx = np.where(fin & (row >= thr))[0]
        if not len(idx): continue
        o = idx[0]; tail = row[o:][np.isfinite(row[o:])]
        if len(tail) and (tail >= thr).mean() >= 0.6: onset[i] = o
    return onset

def rownorm(M):
    rm = np.nanmax(M, 1, keepdims=True); rm[rm == 0] = 1
    return np.ma.masked_invalid(M / rm)

def globalnorm(M, pct=98):
    """Global scale: clip abs-deviation to a global percentile so only genuinely
    large jumps read dark (per-row norm amplifies week-to-week noise into speckle)."""
    g = np.nanpercentile(M, pct)
    if not np.isfinite(g) or g == 0: g = 1.0
    return np.ma.masked_invalid(np.clip(M / g, 0, 1))

def feature_drift(mat, weeks_all, fwd_weeks, kept):
    """|value(week) - value(ref=16)| for kept classes over fwd_weeks."""
    widx = {int(w): k for k, w in enumerate(weeks_all)}
    ref_col = widx[SRC]
    out = np.full((len(kept), len(fwd_weeks)), np.nan)
    for i, c in enumerate(kept):
        base = mat[c, ref_col]
        if not np.isfinite(base): continue
        for j, w in enumerate(fwd_weeks):
            v = mat[c, widx[int(w)]]
            if np.isfinite(v): out[i, j] = abs(v - base)
    return out

def main():
    D, weeks, kept = build_drift()
    onset = onset_step(D, weeks)
    order = np.argsort(onset, kind='stable')
    D = D[order]; onset = onset[order]; kept = kept[order]

    z = np.load(ROOT / 'results/critics_repro/onset_feat25_repro.npz', allow_pickle=True)
    wall = z['weeks']
    PS = feature_drift(z['m0'], wall, weeks, kept)      # mean packet size
    LEN = feature_drift(z['m14'], wall, weeks, kept)    # PPI_LEN (number of packets)

    n_rows = D.shape[0]
    xt_idx = list(range(0, len(weeks), 6)); xt_lab = [str(i) for i in xt_idx]
    oo = onset.astype(float); yv = np.arange(n_rows); ok = oo < len(weeks)

    CMAP = plt.cm.YlOrRd     # same palette across all three panels
    panels = [(rownorm(D), 'norm. embedding drift', CMAP),
              (rownorm(PS), 'norm. $\\Delta$ mean packet size', CMAP),
              (rownorm(LEN), 'norm. $\\Delta$ number of packets', CMAP)]
    titles = ['(a) embedding', '(b) mean packet size', '(c) number of packets']

    # Single-column, stacked layout: large embedding panel on top spanning the
    # full width; (b) mean packet size and (c) number of packets side by side below.
    fig = plt.figure(figsize=(5.4, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1.0], hspace=0.38, wspace=0.55)
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0])]
    axes.append(fig.add_subplot(gs[1, 1], sharey=axes[1]))
    for ax, (M, cblab, cmap), title in zip(axes, panels, titles):
        cm = cmap.copy(); cm.set_bad('white')
        im = ax.imshow(M, aspect='auto', cmap=cm, vmin=0, vmax=1, interpolation='nearest')
        ax.plot(oo[ok], yv[ok], '.', color='black', ms=1.2, alpha=0.6)
        ax.set_xlabel('time [weeks]', fontsize=8); ax.set_xticks(xt_idx); ax.set_xticklabels(xt_lab, fontsize=7)
        ax.set_title(title, fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(cblab, fontsize=7.5)
        cb.ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel('application (sorted by jump week)', fontsize=8)
    axes[1].set_ylabel('application', fontsize=8)
    plt.setp(axes[2].get_yticklabels(), visible=False)

    out = ROOT / 'figs_repro/fig_driftmap_single_big.png'
    fig.savefig(out, dpi=200, bbox_inches='tight'); fig.savefig(str(out).replace('.png', '.pdf'), bbox_inches='tight')
    shutil.copy(out, ROOT / 'paper/figs/fig_driftmap_single_big.png')
    print('saved 3-panel', out, '+ copied to paper/figs/')
    for name, M in (('embedding', D), ('mean_pkt_size', PS), ('num_packets', LEN)):
        frac = np.isfinite(M).any(1).mean()
        print(f'  {name}: rows_with_data={100*frac:.0f}%')

if __name__ == '__main__':
    main()
