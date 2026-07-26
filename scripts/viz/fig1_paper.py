#!/usr/bin/env python
"""FINAL paper Figure 1: encrypted-traffic drift is DISCRETE and per-application.

Two-panel single-IEEE-column figure rendered from the ONE shared t-SNE cache
(results/tsne_cache/tsne_shared_all_weeks.npz). Never fits a second t-SNE.

Panel (a): the frozen embedder separates applications at the source distribution
           (source-week points, one colour per application, other weeks grey).
Panel (b): a single application teleports over time - two separated occupied
           regions (early vs late) with almost no mass between, colour = week,
           centroids marked and joined by a faint arrow.

The reference / source week number is never written to any figure or file.

Usage:
  python scripts/viz/fig1_paper.py                 # render final fig1_paper + alts
  python scripts/viz/fig1_paper.py --exemplar docker-registry
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
DATASET_ROOT = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
CACHE = ROOT / 'results/tsne_cache/tsne_shared_all_weeks.npz'
OUT = ROOT / 'figs/tsne_hero'
SOURCE_WEEK = 16  # never printed on any figure

# exemplar id -> (name, onset week used to split early vs late)
EXEMPLARS = {
    'docker-registry': (49, 27),
    'eset-edf': (56, 34),
    'xiaomi-tracking': (176, 26),
}

GREY = '#d9d9d9'


def load_names():
    from data_utils.cesnet_labels import load_label_mapping
    m = load_label_mapping(Path(DATASET_ROOT))
    name2idx = m[0] if isinstance(m, tuple) else m
    return {int(v): k for k, v in name2idx.items()}


def glasbey_like(n):
    import colorsys
    cols = []
    for i in range(n):
        h = (i * 0.61803398875) % 1.0
        s = 0.55 + 0.35 * (i % 3) / 2.0
        v = 0.70 + 0.28 * ((i + 1) % 2)
        cols.append(colorsys.hsv_to_rgb(h, s, v))
    return np.array(cols)


def _load():
    d = np.load(CACHE)
    return d['xy'], d['app'], d['week']


def _focus_view(ax, pts, pad_frac=0.28):
    """Crop the axes to the dense body of the focal application's points,
    dropping a few far-flung singletons so the two clusters dominate."""
    lo = np.percentile(pts, 2, axis=0)
    hi = np.percentile(pts, 98, axis=0)
    span = hi - lo
    lo = lo - pad_frac * span
    hi = hi + pad_frac * span
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    return lo, hi


def render_temporal(ax, xy, app, week, cid, onset, label, show_cbar_ax=None):
    m = app == cid
    fw = week[m]
    fp = xy[m]

    # crop to the dense body of this application
    lo, hi = _focus_view(ax, fp)

    # grey context, only what's inside the crop, faint
    ctx = ~m
    inview = ((xy[:, 0] > lo[0]) & (xy[:, 0] < hi[0]) &
              (xy[:, 1] > lo[1]) & (xy[:, 1] < hi[1]))
    cm = ctx & inview
    ax.scatter(xy[cm, 0], xy[cm, 1], s=3.5, c=GREY, alpha=0.55,
               linewidths=0, zorder=1, rasterized=True)

    norm = plt.Normalize(week.min(), week.max())
    sc = ax.scatter(fp[:, 0], fp[:, 1], s=14, c=fw, cmap='viridis',
                    norm=norm, alpha=0.95, linewidths=0, zorder=3,
                    rasterized=True)

    # ORIGINAL point = the application at the SOURCE distribution — the state the
    # frozen embedder was trained on and separates applications at (cf. panel a),
    # i.e. the source-week centroid — NOT the median over all pre-onset weeks.
    # Fall back to the pre-onset median if the focal application has too few
    # source-week points for a stable centroid.
    src_pts = fp[fw == SOURCE_WEEK]
    early = src_pts if len(src_pts) >= 5 else fp[fw < onset]
    late = fp[fw >= onset]
    if len(early) >= 5 and len(late) >= 5:
        ce = np.median(early, axis=0)
        cl = np.median(late, axis=0)
        arr = FancyArrowPatch(ce, cl, arrowstyle='-|>', mutation_scale=11,
                              lw=1.4, color='0.15', alpha=0.85, zorder=4,
                              shrinkA=6, shrinkB=6)
        ax.add_patch(arr)
        for c in (ce, cl):
            ax.scatter([c[0]], [c[1]], s=70, marker='o', facecolors='none',
                       edgecolors='0.12', linewidths=1.3, zorder=5)

    # single tasteful label for the focal application
    ax.text(0.03, 0.97, label, transform=ax.transAxes, fontsize=8.5,
            fontweight='bold', va='top', ha='left', color='0.12',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.7', lw=0.6,
                      alpha=0.9), zorder=6)

    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#999'); s.set_linewidth(0.7)
    return sc


def render_separation(ax, xy, app, week):
    src = week == SOURCE_WEEK
    uniq = np.unique(app[src])
    pal = glasbey_like(len(uniq))
    cmap = {c: pal[i] for i, c in enumerate(uniq)}
    ax.scatter(xy[~src, 0], xy[~src, 1], s=2.5, c=GREY, alpha=0.35,
               linewidths=0, zorder=1, rasterized=True)
    ax.scatter(xy[src, 0], xy[src, 1], s=6.5, c=[cmap[c] for c in app[src]],
               alpha=0.92, linewidths=0, zorder=3, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#999'); s.set_linewidth(0.7)


def build(exemplar='docker-registry', stem='fig1_paper'):
    xy, app, week = _load()
    names = load_names()
    cid, onset = EXEMPLARS[exemplar]
    label = names.get(cid, exemplar)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})

    # IEEE single column ~3.5in wide; two stacked panels keeps each square-ish
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.35))
    render_separation(axes[0], xy, app, week)
    sc = render_temporal(axes[1], xy, app, week, cid, onset, label)

    axes[0].set_title('(a) applications separate at the source distribution',
                      fontsize=8.5, pad=4)
    axes[1].set_title('(b) one application teleports over time',
                      fontsize=8.5, pad=4)

    cb = fig.colorbar(sc, ax=axes[1], pad=0.02, fraction=0.046)
    cb.set_label('week', fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.subplots_adjust(left=0.01, right=0.93, bottom=0.03, top=0.92, wspace=0.06)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=400, bbox_inches='tight',
                    facecolor='white')
    plt.close(fig)
    print(f'saved -> {OUT}/{stem}.png|pdf  (exemplar={exemplar})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exemplar', default='eset-edf',
                    choices=list(EXEMPLARS))
    ap.add_argument('--stem', default='fig1_paper')
    ap.add_argument('--all', action='store_true',
                    help='render the final fig plus alts for each exemplar')
    args = ap.parse_args()
    if args.all:
        # eset-edf is the primary exemplar: cleanest gap (1.9% bridge mass),
        # early cluster includes the source and is stable ~18 weeks, then jumps.
        build('eset-edf', 'fig1_paper')
        build('docker-registry', 'fig1_paper_alt_docker-registry')
        build('xiaomi-tracking', 'fig1_paper_alt_xiaomi')
    else:
        build(args.exemplar, args.stem)
