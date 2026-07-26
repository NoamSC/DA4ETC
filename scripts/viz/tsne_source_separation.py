#!/usr/bin/env python
"""Source-week embedding separation figure: proof the frozen embedder cleanly
separates applications BEFORE any drift. t-SNE of the source-week (16) cached
embeddings, one colour per application, each application forming its own compact
island. This is the "the features are good in the first place" panel that must
precede the discrete-jump figure.

Two variants, both white background, 350 dpi PNG + PDF to figs/tsne_hero/:
  V1  all present applications, each its own colour (glasbey-style palette).
  V2  the top-K applications by sample count in bold distinct colours + names,
      every other application in light grey (the clean-islands version).

Data: results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-16.npz
      embeddings[i] <-> true_labels[embedding_indices[i]]  (canonical alignment).
The reference/source week is never named in any figure text.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
SRC = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64/WEEK-2022-16.npz'
DATASET_ROOT = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
CACHE = ROOT / 'results/tsne_cache/tsne_source_sep_w16.npz'
OUT = ROOT / 'figs/tsne_hero'
TOPK = 15


def load_names():
    from data_utils.cesnet_labels import load_label_mapping
    m = load_label_mapping(Path(DATASET_ROOT))
    # load_label_mapping returns a tuple whose first element is {name: idx}
    name2idx = m[0] if isinstance(m, tuple) else m
    if isinstance(name2idx, dict):
        try:
            return {int(v): k for k, v in name2idx.items()}
        except Exception:
            pass
    return {}


def glasbey_like(n):
    """n visually distinct colours via evenly spaced hues with alternating
    lightness/saturation so neighbours differ."""
    import colorsys
    cols = []
    for i in range(n):
        h = (i * 0.61803398875) % 1.0          # golden-ratio hue spacing
        s = 0.55 + 0.35 * (i % 3) / 2.0
        v = 0.70 + 0.28 * ((i + 1) % 2)
        cols.append(colorsys.hsv_to_rgb(h, s, v))
    return np.array(cols)


def compute():
    d = np.load(SRC)
    emb = d['embeddings'].astype(np.float32)
    lab = d['true_labels'][d['embedding_indices']].astype(int)
    print(f'source-week embeddings: {emb.shape}, {len(np.unique(lab))} applications', flush=True)
    # L2-normalize (cosine geometry) then PCA to 50 dims for a fast, stable t-SNE.
    Xn = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    from sklearn.decomposition import PCA
    Xp = PCA(n_components=50, random_state=42).fit_transform(Xn)
    from sklearn.manifold import TSNE as SK
    print('running sklearn TSNE on', Xp.shape, flush=True)
    xy = SK(n_components=2, perplexity=30, init='pca', random_state=42,
            metric='euclidean', n_iter=1000).fit_transform(Xp)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, xy=xy, lab=lab)
    print(f'cached -> {CACHE}')
    return xy, lab


def render():
    if CACHE.exists():
        c = np.load(CACHE); xy, lab = c['xy'], c['lab']
    else:
        xy, lab = compute()
    names = load_names()
    OUT.mkdir(parents=True, exist_ok=True)
    uniq, counts = np.unique(lab, return_counts=True)

    def save(fig, stem):
        for ext in ('png', 'pdf'):
            fig.savefig(OUT / f'{stem}.{ext}', dpi=350, bbox_inches='tight',
                        facecolor='white')
        plt.close(fig)
        print(f'  saved -> {OUT}/{stem}.png|pdf')

    # ---- V1: every application its own colour ----
    pal = glasbey_like(len(uniq))
    cmap = {c: pal[i] for i, c in enumerate(uniq)}
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.scatter(xy[:, 0], xy[:, 1], s=9, c=[cmap[c] for c in lab],
               alpha=0.85, linewidths=0, rasterized=True)
    ax.set_title('The frozen embedder separates applications at the source week\n'
                 f'(t-SNE; {len(uniq)} applications, one colour each)',
                 fontsize=12, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#888'); s.set_linewidth(0.8)
    fig.tight_layout()
    save(fig, 'source_separation_V1_allclasses')

    # ---- V2: top-K bold + named, rest grey ----
    top = uniq[np.argsort(counts)[::-1][:TOPK]]
    pal2 = glasbey_like(TOPK)
    tcmap = {c: pal2[i] for i, c in enumerate(top)}
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    other = ~np.isin(lab, top)
    ax.scatter(xy[other, 0], xy[other, 1], s=6, c='#cfcfcf', alpha=0.55,
               linewidths=0, rasterized=True, zorder=1)
    for c in top:
        m = lab == c
        ax.scatter(xy[m, 0], xy[m, 1], s=16, c=[tcmap[c]], alpha=0.9,
                   linewidths=0.2, edgecolors='white', rasterized=True, zorder=3)
        cx, cy = xy[m, 0].mean(), xy[m, 1].mean()
        nm = names.get(int(c), f'app{c}')
        ax.annotate(nm, (cx, cy), fontsize=8.5, fontweight='bold',
                    ha='center', va='center', color='#1a1a1a', zorder=5,
                    path_effects=[pe.withStroke(linewidth=2.4, foreground='white')])
    ax.set_title('The frozen embedder separates applications at the source week\n'
                 f'(t-SNE; {TOPK} highest-volume applications named, others in grey)',
                 fontsize=12, fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color('#888'); s.set_linewidth(0.8)
    fig.tight_layout()
    save(fig, 'source_separation_V2_top{}_named'.format(TOPK))
    print('done')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['compute', 'render', 'both'], default='both')
    args = ap.parse_args()
    if args.stage in ('compute', 'both'):
        compute()
    if args.stage in ('render', 'both'):
        render()
