#!/usr/bin/env python
"""Single-panel onset figure for Sec. III-B (label fig:onset).

Per-application embedding-drift heatmap only (the F1 panel from
fig_onset_sidebyside.py was dropped). Same data, same row set (161
trackable applications), same onset sort + onset dots, Week-16 source.

Weeks 17..52 reindexed so the x-axis starts at 0. Publication-clean,
single-column size (~3.5in wide).

Out: figs/finding/fig_onset_single_clean.{png,pdf}
     + copy to paper/figs/finding/ (on main.tex graphicspath).
"""
import glob
import os
import shutil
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
        for c, v in centroids(f).items():
            if c in ref:
                D[ci[c], j] = np.linalg.norm(v - ref[c])
    keep = np.isfinite(D).sum(1) >= MIN_WEEKS
    kept_classes = np.array([classes[i] for i in range(len(classes)) if keep[i]])
    return D[keep], weeks, kept_classes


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
    D, weeks, kept = build_drift()
    onset = onset_step(D, weeks)
    order = np.argsort(onset, kind='stable')
    D = D[order]
    onset = onset[order]

    n_rows = D.shape[0]
    xt_idx = list(range(0, len(weeks), 6))
    xt_lab = [str(i) for i in xt_idx]          # reindexed: first eval week = 0

    plt.rcParams.update({'font.size': 10})
    # Match original fig_drift_onset_single_big.png aspect (1037x876 px, ~1.18 w/h)
    fig, ax = plt.subplots(figsize=(3.6, 2.25))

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
    ax.plot(oo[ok], yv[ok], '.', color='black', ms=1.4, alpha=0.7)
    ax.set_xlabel('time [weeks]')
    ax.set_ylabel('application')
    ax.set_xticks(xt_idx)
    ax.set_xticklabels(xt_lab)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label('normalized embedding drift', fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.tight_layout()

    outdir = ROOT / 'figs/finding'
    outdir.mkdir(parents=True, exist_ok=True)
    png = outdir / 'fig_onset_single_clean.png'
    pdf = outdir / 'fig_onset_single_clean.pdf'
    fig.savefig(png, dpi=200, bbox_inches='tight')
    fig.savefig(pdf, bbox_inches='tight')

    # copy where main.tex graphicspath finds it
    paper_dir = ROOT / 'paper/figs/finding'
    paper_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(png, paper_dir / 'fig_onset_single_clean.png')
    shutil.copy(pdf, paper_dir / 'fig_onset_single_clean.pdf')

    # ---- report facts ----
    n_onset = int((onset < len(weeks)).sum())
    print(f'rows_shown={n_rows}')
    print(f'forward_weeks={weeks.min()}..{weeks.max()} ({len(weeks)} cols)')
    print(f'n_with_onset={n_onset} ({100*n_onset/n_rows:.0f}%)')
    print(f'saved {png}')
    print(f'saved {pdf}')
    print(f'copied to {paper_dir}')


if __name__ == '__main__':
    main()
