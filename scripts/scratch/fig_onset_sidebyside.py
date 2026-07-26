#!/usr/bin/env python
"""Side-by-side onset figure for Sec. III-B (label fig:onset).

LEFT panel  = existing per-application embedding-drift heatmap (reuse of
              plot_drift_onset_heatmap_cesnet.py logic, Week-16 source).
RIGHT panel = the model's per-application recall (F1) over the SAME weeks and
              the SAME application rows in the SAME onset sort order, taken from
              the cached per-week per-app metric array used by the step-vs-ramp
              analysis (figs/isolation_w16/isolation_scores_cache.npz).

Both panels: Week-16 reference, forward weeks 17..52 reindexed so the x-axis
starts at 0. Rows sorted by fitted embedding-drift onset week.

Out: figs/finding/fig_onset_sidebyside.{png,pdf}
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


def load_f1(kept_classes, weeks):
    """Per-app F1 (recall proxy) for the same classes/weeks, joined by class id."""
    cache = np.load(ROOT / 'figs/isolation_w16/isolation_scores_cache.npz',
                    allow_pickle=True)
    cwk = cache['week_nums']
    F1 = cache['F1_true']          # (52, 180) week x class
    Nt = cache['Ntrue']
    # column index in cache for each forward week
    wk2col = {int(w): j for j, w in enumerate(cwk)}
    P = np.full((len(kept_classes), len(weeks)), np.nan)
    for wi, w in enumerate(weeks):
        j = wk2col.get(int(w))
        if j is None:
            continue
        for ri, c in enumerate(kept_classes):
            if Nt[j, c] >= 30 and np.isfinite(F1[j, c]):
                P[ri, wi] = F1[j, c]
    return P


def main():
    D, weeks, kept = build_drift()
    onset = onset_step(D, weeks)
    order = np.argsort(onset, kind='stable')
    D = D[order]
    kept = kept[order]
    onset = onset[order]
    P = load_f1(kept, weeks)

    n_rows = D.shape[0]
    xt_idx = list(range(0, len(weeks), 6))
    xt_lab = [str(i) for i in xt_idx]          # reindexed: first eval week = 0

    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.4), sharey=True)

    # ---- LEFT: embedding drift ----
    ax = axes[0]
    rm = np.nanmax(D, 1, keepdims=True)
    rm[rm == 0] = 1
    Dn = np.ma.masked_invalid(D / rm)
    cmap_d = plt.cm.YlOrRd.copy()
    cmap_d.set_bad('white')
    im0 = ax.imshow(Dn, aspect='auto', cmap=cmap_d, vmin=0, vmax=1,
                    interpolation='nearest')
    oo = onset.astype(float)
    yv = np.arange(n_rows)
    ok = oo < len(weeks)
    ax.plot(oo[ok], yv[ok], '.', color='black', ms=1.4, alpha=0.7)
    ax.set_title('embedding drift', fontsize=11)
    ax.set_xlabel('time [weeks]')
    ax.set_ylabel('application')
    ax.set_xticks(xt_idx)
    ax.set_xticklabels(xt_lab)
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)
    cb0.set_label('drift (norm.)', fontsize=8)
    cb0.ax.tick_params(labelsize=7)

    # ---- RIGHT: recall / F1 ----
    ax = axes[1]
    Pm = np.ma.masked_invalid(P)
    cmap_p = plt.cm.viridis.copy()
    cmap_p.set_bad('lightgray')
    im1 = ax.imshow(Pm, aspect='auto', cmap=cmap_p, vmin=0, vmax=1,
                    interpolation='nearest')
    ax.plot(oo[ok], yv[ok], '.', color='red', ms=1.4, alpha=0.7)
    ax.set_title('per-application $F_1$', fontsize=11)
    ax.set_xlabel('time [weeks]')
    ax.set_xticks(xt_idx)
    ax.set_xticklabels(xt_lab)
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label('$F_1$', fontsize=8)
    cb1.ax.tick_params(labelsize=7)

    fig.tight_layout()

    outdir = ROOT / 'figs/finding'
    outdir.mkdir(parents=True, exist_ok=True)
    png = outdir / 'fig_onset_sidebyside.png'
    pdf = outdir / 'fig_onset_sidebyside.pdf'
    fig.savefig(png, dpi=200, bbox_inches='tight')
    fig.savefig(pdf, bbox_inches='tight')

    # copy png where main.tex graphicspath finds it
    paper_dir = ROOT / 'paper/figs/finding'
    paper_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(png, paper_dir / 'fig_onset_sidebyside.png')
    shutil.copy(pdf, paper_dir / 'fig_onset_sidebyside.pdf')

    # ---- report facts ----
    n_onset = int((onset < len(weeks)).sum())
    p_cov = float(np.isfinite(P).mean())
    # rows that never drift (no onset) and stay high recall
    never = onset >= len(weeks)
    tail_f1 = np.nanmean(np.where(np.isfinite(P), P, np.nan)[never]) if never.any() else float('nan')
    print(f'rows_shown={n_rows}')
    print(f'forward_weeks={weeks.min()}..{weeks.max()} ({len(weeks)} cols)')
    print(f'n_with_onset={n_onset} ({100*n_onset/n_rows:.0f}%)')
    print(f'never_drift_rows={int(never.sum())} mean_F1={tail_f1:.3f}')
    print(f'F1_cell_coverage={p_cov:.3f}')
    print(f'saved {png}')
    print(f'saved {pdf}')
    print(f'copied to {paper_dir}')


if __name__ == '__main__':
    main()
