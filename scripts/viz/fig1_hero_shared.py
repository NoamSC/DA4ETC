#!/usr/bin/env python
"""Rebuild the four fig:hero panels from the ONE shared all-weeks t-SNE cache
(results/tsne_cache/tsne_shared_all_weeks.npz). Every panel recolors the SAME
2-D map with the SAME axis extent, so nothing is zoomed or re-fit per panel.

Panel (a): all applications on the reference week, one colour per application,
           restyled for clean, legible per-application regions (small alpha
           points, glasbey-like palette, grey context behind, no legend spill,
           no on-plot text).
Panels (b,c,d): one featured application each, its flows across all weeks
           coloured by week (viridis), all other flows grey behind; two white
           markers show the pre-jump and post-jump region centres so the
           single-week teleportation reads as discrete, not a slide.

Outputs (figs/, drop-in filenames matching main.tex, plus _v3 aliases):
  tsne_background_w16_16to52_week16_byclass_v2.png  (panel a)
  tsne_temporal_w16_16to52_057_eset-edtd_v2.png     (panel b)
  tsne_temporal_w16_16to52_049_docker-registry_v2.png (panel c)
  tsne_temporal_w16_16to52_056_eset-edf_v2.png      (panel d)
  tsne_temporal_w16_16to52_067_firefox-settings_v2.png (panel e)
and matching .pdf. No week number is written on any figure.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os as _os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
CACHE = ROOT / _os.environ.get('TSNE_CACHE', 'results/tsne_cache/tsne_shared_all_weeks.npz')
DATASET_ROOT = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
FIGS = ROOT / _os.environ.get('TSNE_OUT', 'figs')
SEED = 42
SOURCE_WEEK = 16

# featured applications (id -> name, output stem) and their approximate jump week.
# Panel (a) is a STABLE application (microsoft-diagnostic, FQ ~= its source-week
# F1): its week-coloured flows stay in one region, so the pre/post centroids
# overlap - the contrast case for the three jumping applications (b,c,d).
PANELS = [
    (99, 'microsoft-diagnostic', 'tsne_temporal_w16_16to52_099_microsoft-diagnostic_v2', 34),
    (57, 'eset-edtd', 'tsne_temporal_w16_16to52_057_eset-edtd_v2', 17),
    (49, 'docker-registry', 'tsne_temporal_w16_16to52_049_docker-registry_v2', 27),
    (56, 'eset-edf', 'tsne_temporal_w16_16to52_056_eset-edf_v2', 34),
    # firefox-settings (SNI firefox.settings.services.mozilla.com) is multimodal:
    # a stable main mode plus a second region. At week 44 the app's flows migrate
    # wholesale into that second region (weeks 44-48 sit ~100% there), so the
    # week-44 pre/post medians land in the two modes and read as one cluster
    # moving off - a clean discrete jump. FQ 0.30 (macro-F1 over weeks 41-52).
    (67, 'firefox-settings', 'tsne_temporal_w16_16to52_067_firefox-settings_v2', 44),
]
PANEL_A_STEM = 'tsne_background_w16_16to52_week16_byclass_v2'  # legacy, no longer emitted

GREY = '#d2d2d6'


def load_names():
    from data_utils.cesnet_labels import load_label_mapping
    m = load_label_mapping(Path(DATASET_ROOT))
    name2idx = m[0] if isinstance(m, tuple) else m
    return {int(v): k for k, v in name2idx.items()}


def glasbey_like(n):
    """n visually distinct colours via golden-ratio hue spacing."""
    import colorsys
    cols = []
    for i in range(n):
        h = (i * 0.61803398875) % 1.0
        s = 0.60 + 0.30 * (i % 3) / 2.0
        v = 0.72 + 0.24 * ((i + 1) % 2)
        cols.append(colorsys.hsv_to_rgb(h, s, v))
    return np.array(cols)


def _save(fig, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(FIGS / f'{stem}.{ext}', dpi=350, bbox_inches='tight',
                    facecolor='white')
    plt.close(fig)
    print(f'  saved -> {FIGS}/{stem}.png|pdf', flush=True)


def main():
    d = np.load(CACHE)
    xy, app, week = d['xy'], d['app'], d['week']
    names = load_names()

    # shared frame: identical axis extent for every panel (never zoomed/re-fit)
    xlo, xhi = xy[:, 0].min(), xy[:, 0].max()
    ylo, yhi = xy[:, 1].min(), xy[:, 1].max()
    px, py = 0.03 * (xhi - xlo), 0.03 * (yhi - ylo)
    XLIM = (xlo - px, xhi + px)
    YLIM = (ylo - py, yhi + py)
    FIGSIZE = (7.6, 6.6)

    def frame(ax):
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('auto')
        for s in ax.spines.values():
            s.set_color('#999')
            s.set_linewidth(0.8)

    # Panel (a) is now a stable-application temporal panel (see PANELS[0]); the
    # legacy by-class separation map is no longer emitted.

    # ---------------- Panels (a,b,c,d): per-application temporal jump ----------
    norm = plt.Normalize(week.min(), week.max())
    for cid, cname, stem, jw in PANELS:
        m = app == cid
        if not m.any():
            print(f'  WARNING: no points for {cname} ({cid}); skipping', flush=True)
            continue
        w = week[m]
        pts = xy[m]
        # pre/post jump region centres (robust median) -> white markers
        early = pts[w < jw]
        late = pts[w >= jw]
        c_early = np.median(early, axis=0) if len(early) else None
        c_late = np.median(late, axis=0) if len(late) else None

        fig, ax = plt.subplots(figsize=FIGSIZE)
        ax.scatter(xy[~m, 0], xy[~m, 1], s=3, c=GREY, alpha=0.30,
                   linewidths=0, zorder=1, rasterized=True)
        # draw earlier weeks first so late-week (bright) points sit on top
        srt = np.argsort(w)
        sc = ax.scatter(pts[srt, 0], pts[srt, 1], s=16, c=w[srt], cmap='viridis',
                        norm=norm, alpha=0.9, linewidths=0.15,
                        edgecolors='white', zorder=3, rasterized=True)
        if c_early is not None:
            ax.scatter(*c_early, marker='o', s=170, facecolor='none',
                       edgecolor='white', linewidths=2.4, zorder=6)
            ax.scatter(*c_early, marker='o', s=170, facecolor='none',
                       edgecolor='black', linewidths=0.9, zorder=6)
        if c_late is not None:
            ax.scatter(*c_late, marker='s', s=170, facecolor='none',
                       edgecolor='white', linewidths=2.4, zorder=6)
            ax.scatter(*c_late, marker='s', s=170, facecolor='none',
                       edgecolor='black', linewidths=0.9, zorder=6)
        frame(ax)
        # NO per-panel colorbar: a single shared horizontal colorbar is emitted
        # separately (tsne_hero_colorbar_v2) and placed once under the 2x2 grid.
        fig.tight_layout()
        _save(fig, stem)

    # ---------------- one shared horizontal colorbar for the whole figure ------
    # Same viridis mapping as the panels, displayed as weeks-since-retrain
    # (0 at the reference/retrain week -> whi-wlo at year end).
    import matplotlib as mpl
    wlo, whi = int(week.min()), int(week.max())
    span = whi - wlo
    cbfig, cbax = plt.subplots(figsize=(6, 0.4))
    cb = mpl.colorbar.ColorbarBase(
        cbax, cmap=plt.get_cmap('viridis'),
        norm=plt.Normalize(0, span), orientation='horizontal',
        ticks=[0, span // 2, span])
    cb.set_label('time since retrain [weeks]', fontsize=11)
    cb.ax.tick_params(labelsize=10, width=0.6, length=2.5)
    cb.outline.set_linewidth(0.6)
    for ext in ('png', 'pdf'):
        cbfig.savefig(FIGS / f'tsne_hero_colorbar_v2.{ext}', dpi=350,
                      bbox_inches='tight', facecolor='white')
    plt.close(cbfig)
    print(f'  saved -> {FIGS}/tsne_hero_colorbar_v2.png|pdf', flush=True)

    print('done', flush=True)


if __name__ == '__main__':
    main()
