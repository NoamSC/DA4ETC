#!/usr/bin/env python
"""Single-panel onset heatmap for Sec. III-B (fig:onset), minimal-words version.

Faithful to the ORIGINAL paper figure: same data
(results/inference_auditfix/week_16_vanilla_bs64, Week-16 source), same
onset sort + onset dots, same actual-week x-ticks (17..52 step 4), same
near-square aspect. ONLY the axis text is trimmed to minimal words
(no "n=161", no "sorted by ...", no "(normalized to own max)").

Out: paper/figs/finding/fig_drift_onset_single_big.{png,pdf}
"""
import glob
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF = 'results/inference_auditfix/week_16_vanilla_bs64'
SRC = 16
MIN_EMB, MIN_WEEKS, ONSET_FRAC = 12, 18, 0.55


def wk(p):
    return int(os.path.basename(p).replace('WEEK-2022-', '').replace('.npz', ''))


def centroids(path, stat='mean'):
    d = np.load(path)
    emb = d['embeddings'].astype(np.float32)
    lab = d['true_labels'][d['embedding_indices']]
    agg = (lambda x: np.median(x, 0)) if stat == 'median' else (lambda x: x.mean(0))
    return {int(c): agg(emb[lab == c]) for c in np.unique(lab)
            if (lab == c).sum() >= MIN_EMB}


def build_drift():
    fs = sorted(glob.glob(str(ROOT / INF / 'WEEK-2022-*.npz')), key=wk)
    fwd = [f for f in fs if wk(f) > SRC]
    ref = centroids(ROOT / INF / f'WEEK-2022-{SRC:02d}.npz', stat='median')
    weeks = np.array([wk(f) for f in fwd])
    classes = sorted(ref)
    ci = {c: i for i, c in enumerate(classes)}
    D = np.full((len(classes), len(weeks)), np.nan)
    for j, f in enumerate(fwd):
        for c, v in centroids(f, stat='median').items():
            if c in ref:
                D[ci[c], j] = np.linalg.norm(v - ref[c])
    keep = np.isfinite(D).sum(1) >= MIN_WEEKS
    return D[keep], weeks


def onset_step(D, weeks):
    n = D.shape[0]
    onset = np.full(n, len(weeks))
    for i in range(n):
        row = D[i]
        fin = np.isfinite(row)
        mx = np.nanmax(row) if fin.any() else 0
        if mx <= 0:
            continue
        thr = ONSET_FRAC * mx
        idx = np.where(fin & (row >= thr))[0]
        if not len(idx):
            continue
        o = idx[0]
        tail = row[o:][np.isfinite(row[o:])]
        if len(tail) and (tail >= thr).mean() >= 0.6:
            onset[i] = o
    return onset


def main():
    D, weeks = build_drift()
    onset = onset_step(D, weeks)
    order = np.argsort(onset, kind='stable')
    D = D[order]
    onset = onset[order]

    n_rows = D.shape[0]

    plt.rcParams.update({'font.size': 10})
    # Near-square, matching the original single_big aspect (~1.18 w/h).
    fig, ax = plt.subplots(figsize=(5.2, 4.4))

    rm = np.nanmax(D, 1, keepdims=True)
    rm[rm == 0] = 1
    Dn = np.ma.masked_invalid(D / rm)
    cmap_d = plt.cm.YlOrRd.copy()
    cmap_d.set_bad('white')
    im = ax.imshow(Dn, aspect='auto', cmap=cmap_d, vmin=0, vmax=1,
                   interpolation='nearest')
    oo = onset.astype(float)
    yv = np.arange(n_rows)
    ok = oo < len(weeks)
    ax.plot(oo[ok], yv[ok], '.', color='black', ms=1.6, alpha=0.7)

    # x-axis = weeks from training (source week SRC -> 0), so the first
    # forward week (17) reads as 1. Label kept simply as "week".
    ax.set_xticks(range(0, len(weeks), 4))
    ax.set_xticklabels(weeks[::4] - SRC)
    ax.set_xlabel('week')
    ax.set_ylabel('application')

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label('normalized median-embedding drift', fontsize=8)
    cb.ax.tick_params(labelsize=8)

    fig.tight_layout()

    outdir = ROOT / 'paper/figs/finding'
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(outdir / f'fig_drift_onset_single_big.{ext}',
                    dpi=200 if ext == 'png' else None, bbox_inches='tight')

    n_onset = int((onset < len(weeks)).sum())
    print(f'rows_shown={n_rows}')
    print(f'forward_weeks={weeks.min()}..{weeks.max()} ({len(weeks)} cols)')
    print(f'n_with_onset={n_onset} ({100*n_onset/n_rows:.0f}%)')
    print(f'saved {outdir}/fig_drift_onset_single_big.{{png,pdf}}')


if __name__ == '__main__':
    main()
