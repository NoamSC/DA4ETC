#!/usr/bin/env python
"""ONE shared t-SNE map over all sampled flows of all applications across all
forward weeks (source through the last forward week). Fit ONCE, cache the 2-D
coordinates with each point's application id and week, then render every figure
as a DIFFERENT COLORING of that same shared map. Never fit a second t-SNE.

Two stages, selectable with --stage:
  compute : build the single point set (documented per-(application, week) caps),
            standardize + L2-normalize, PCA to 50 dims, t-SNE once, cache to
            results/tsne_cache/tsne_shared_all_weeks.npz (keys xy, app, week).
            Heavy step; run via SLURM on cpu-killable (CPU-only, NO gres).
  render  : draw all figures from the cache (fast, inline).

Figures (figs/tsne_hero/):
  shared_separation_sourceweek.{png,pdf}  - source-week points coloured one
      colour per application, all other-week points as grey context behind.
  shared_temporal_<name>.{png,pdf}         - one per featured application:
      that application's points across all weeks coloured by week (viridis),
      everything else as grey context behind.

Alignment: application label of embedding row i = true_labels[embedding_indices[i]]
(verified in results/critics/error_anatomy.md). The source / reference week is
never named on any figure, title, or file name.
"""
import sys
import re
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os as _os
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF_DIR = ROOT / _os.environ.get('TSNE_INF_DIR', 'results/inference_auditfix/week_16_vanilla_bs64')
DATASET_ROOT = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
CACHE = ROOT / _os.environ.get('TSNE_CACHE', 'results/tsne_cache/tsne_shared_all_weeks.npz')
OUT = ROOT / _os.environ.get('TSNE_OUT', 'figs/tsne_hero')
SEED = int(_os.environ.get('TSNE_SEED', '42'))

# The source / reference week (its number is never written to any figure or file).
SOURCE_WEEK = 16

# Featured applications: the three required plus the extra largest degraders found
# by the source-vs-late per-application recall drop.
FEATURED = {
    49: 'docker-registry',
    56: 'eset-edf',
    57: 'eset-edtd',
    176: 'xiaomi-tracking',
    59: 'eset-esa',
    48: 'docker-authentication',
}

# per-(application, week) caps
CAP_SOURCE = 50          # source week: dense so the separation figure has solid clusters
CAP_OTHER = 12           # every other forward week: grey context + track material
CAP_FEATURED = 60        # featured applications: dense temporal tracks at every week


def week_num(p):
    return int(re.search(r'(\d+)$', Path(p).stem).group(1))


def load_names():
    from data_utils.cesnet_labels import load_label_mapping
    m = load_label_mapping(Path(DATASET_ROOT))
    name2idx = m[0] if isinstance(m, tuple) else m
    return {int(v): k for k, v in name2idx.items()}


def glasbey_like(n):
    """n visually distinct colours via golden-ratio hue spacing with alternating
    lightness/saturation so neighbours differ."""
    import colorsys
    cols = []
    for i in range(n):
        h = (i * 0.61803398875) % 1.0
        s = 0.55 + 0.35 * (i % 3) / 2.0
        v = 0.70 + 0.28 * ((i + 1) % 2)
        cols.append(colorsys.hsv_to_rgb(h, s, v))
    return np.array(cols)


# ---------------------------------------------------------------------------
# Stage 1: build the single shared point set and fit t-SNE once
# ---------------------------------------------------------------------------

def _build_pointset():
    fs = sorted(INF_DIR.glob('WEEK-2022-*.npz'), key=week_num)
    fs = [f for f in fs if week_num(f) >= SOURCE_WEEK]
    rng = np.random.RandomState(SEED)
    featured_ids = set(FEATURED)

    chunks, app_ids, week_ids = [], [], []
    for f in fs:
        wn = week_num(f)
        d = np.load(f)
        emb = d['embeddings']
        lab = d['true_labels'][d['embedding_indices']]
        for c in np.unique(lab):
            idx = np.where(lab == c)[0]
            if int(c) in featured_ids:
                budget = CAP_FEATURED
            elif wn == SOURCE_WEEK:
                budget = CAP_SOURCE
            else:
                budget = CAP_OTHER
            if len(idx) > budget:
                idx = rng.choice(idx, budget, replace=False)
            if len(idx):
                chunks.append(emb[idx])
                app_ids.append(np.full(len(idx), int(c)))
                week_ids.append(np.full(len(idx), wn))
    X = np.concatenate(chunks).astype(np.float32)
    app = np.concatenate(app_ids)
    week = np.concatenate(week_ids)
    return X, app, week


def compute(backend='sklearn'):
    X, app, week = _build_pointset()
    print(f'shared point set: {len(X)} points, {len(np.unique(app))} applications, '
          f'weeks {week.min()}..{week.max()}', flush=True)

    # standardize then L2-normalize (cosine geometry), then PCA to 50 dims
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-8)
    from sklearn.decomposition import PCA
    Xp = PCA(n_components=50, random_state=SEED).fit_transform(Xn)
    print(f'PCA -> {Xp.shape}', flush=True)

    xy = None
    lib = None
    if backend == 'opentsne':
        try:
            from openTSNE import TSNE as OpenTSNE
            from openTSNE.affinity import Multiscale
            from openTSNE import initialization
            print('running openTSNE (multiscale perplexity 30/50, cosine, PCA init)', flush=True)
            aff = Multiscale(Xp, perplexities=[30, 50], metric='cosine',
                             n_jobs=-1, random_state=SEED, verbose=True)
            init = initialization.pca(Xp, random_state=SEED)
            tsne = OpenTSNE(n_jobs=-1, verbose=True, random_state=SEED, n_iter=2000)
            emb2d = tsne.fit(affinities=aff, initialization=init)
            xy = np.asarray(emb2d)
            lib = 'openTSNE multiscale perplexity=[30,50] metric=cosine init=pca n_iter=2000'
        except Exception as e:
            print(f'openTSNE failed ({e}); falling back to sklearn TSNE', flush=True)

    if xy is None:
        # sklearn is the reliable path at this scale (openTSNE multiscale+2000-iter
        # did not converge quickly on ~85k points, per the spec's stated fallback).
        from sklearn.manifold import TSNE as SK
        print('running sklearn TSNE (perplexity 30, euclidean, PCA init, 1000 iters)', flush=True)
        xy = SK(n_components=2, perplexity=30, init='pca', random_state=SEED,
                metric='euclidean', n_iter=1000, n_jobs=-1).fit_transform(Xp)
        lib = 'sklearn TSNE perplexity=30 metric=euclidean init=pca n_iter=1000'

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, xy=xy.astype(np.float32), app=app, week=week)
    print(f'library used: {lib}', flush=True)
    print(f'cached -> {CACHE}  ({len(xy)} points)', flush=True)


# ---------------------------------------------------------------------------
# Stage 2: render figures from the shared cache
# ---------------------------------------------------------------------------

GREY = '#cfcfcf'


def _save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=350, bbox_inches='tight',
                    facecolor='white')
    plt.close(fig)
    print(f'  saved -> {OUT}/{stem}.png|pdf', flush=True)


def render():
    d = np.load(CACHE)
    xy, app, week = d['xy'], d['app'], d['week']
    names = load_names()

    # ---- Figure 1: source-week separation ----
    src_mask = week == SOURCE_WEEK
    src_app = app[src_mask]
    uniq = np.unique(src_app)
    pal = glasbey_like(len(uniq))
    cmap = {c: pal[i] for i, c in enumerate(uniq)}

    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    # non-source points first, light grey, behind
    ax.scatter(xy[~src_mask, 0], xy[~src_mask, 1], s=5, c=GREY, alpha=0.45,
               linewidths=0, zorder=1, rasterized=True)
    # source-week points, one colour per application, in front
    ax.scatter(xy[src_mask, 0], xy[src_mask, 1], s=11,
               c=[cmap[c] for c in src_app], alpha=0.9, linewidths=0,
               zorder=3, rasterized=True)
    ax.set_title('Applications are well separated in feature space',
                 fontsize=13, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#888'); s.set_linewidth(0.8)
    fig.tight_layout()
    _save(fig, 'shared_separation_sourceweek')

    # ---- Figures 2..: per featured application, coloured by week ----
    for cid, cname in FEATURED.items():
        m = app == cid
        if not m.any():
            print(f'  WARNING: no points for {cname} ({cid}); skipping', flush=True)
            continue
        fw = week[m]
        fig, ax = plt.subplots(figsize=(7.4, 6.6))
        ax.scatter(xy[~m, 0], xy[~m, 1], s=5, c=GREY, alpha=0.45,
                   linewidths=0, zorder=1, rasterized=True)
        norm = plt.Normalize(week.min(), week.max())
        sc = ax.scatter(xy[m, 0], xy[m, 1], s=22, c=fw, cmap='viridis',
                        norm=norm, alpha=0.92, linewidths=0, zorder=3,
                        rasterized=True)
        ax.set_title(cname, fontsize=13, fontweight='bold')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color('#888'); s.set_linewidth(0.8)
        cb = fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.045)
        cb.set_label('week', fontsize=11)
        fig.tight_layout()
        _save(fig, f'shared_temporal_{cname}')
    print('done', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['compute', 'render', 'both'], default='both')
    ap.add_argument('--backend', choices=['sklearn', 'opentsne'], default='sklearn')
    args = ap.parse_args()
    if args.stage in ('compute', 'both'):
        compute(backend=args.backend)
    if args.stage in ('render', 'both'):
        render()
