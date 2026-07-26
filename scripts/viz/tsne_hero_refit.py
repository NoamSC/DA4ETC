#!/usr/bin/env python
"""High-quality t-SNE hero figure for Fig 1: teleport + collision destination.

Two stages, selectable with --stage:
  compute : fit ONE shared openTSNE map (cached) containing
              - the featured drifted applications dense across all forward weeks
                (eset-edf 56, docker-registry 49, eset-edtd 57), coloured later by week
              - the destination applications' reference clusters dense
                (instagram 87, adobe-cloud 5)
              - a background sample of every other application at every week
            openTSNE, perplexity 30/50 multiscale affinities, >=2000 iters, PCA init,
            fixed seed. Cached to results/tsne_cache/tsne_hero_w16.npz .
  render  : draw the three candidate designs from the cache (fast to iterate).

Reference week = 16 (never named in any label; shown as "reference").
Alignment: true label of embedding row i = true_labels[embedding_indices[i]]
(verified in results/critics/error_anatomy.md).
"""
import sys, re, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF_DIR = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
DATASET_ROOT = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
CACHE = ROOT / 'results/tsne_cache/tsne_hero_w16.npz'
OUT = ROOT / 'figs/tsne_hero'
REF_WEEK = 16

# featured drifted applications (traced across all weeks) and their destinations
DRIFTERS = {56: 'eset-edf', 49: 'docker-registry', 57: 'eset-edtd'}
DESTS = {87: 'instagram', 5: 'adobe-cloud'}
SEED = 42


def week_num(p):
    return int(re.search(r'(\d+)$', Path(p).stem).group(1))


def load_names():
    from data_utils.cesnet_labels import load_label_mapping
    mapping, _ = load_label_mapping(Path(DATASET_ROOT))
    return {v: k for k, v in mapping.items()}


# ---------------------------------------------------------------------------
# Stage 1: build the shared sample and fit openTSNE once
# ---------------------------------------------------------------------------

def _reference_centroids():
    """Reference-week (16) centroid of every application, for neighbour selection."""
    d = np.load(INF_DIR / f'WEEK-2022-{REF_WEEK:02d}.npz')
    emb = d['embeddings']
    lab = d['true_labels'][d['embedding_indices']]
    return {int(c): emb[lab == c].mean(0) for c in np.unique(lab)}


def _neighbour_apps(cents, anchors, k_each=14):
    """Union of the k nearest reference-week applications to each anchor centroid.

    Anchors = the drifters plus their destinations plus each drifter's post-jump
    mean, so the focused map keeps exactly the applications that share the
    collision neighbourhood and drops the far-away 170 that would only scatter it."""
    apps = np.array(list(cents))
    C = np.array([cents[a] for a in apps])
    keep = set()
    for a in anchors:
        dist = np.linalg.norm(C - a, axis=1)
        for i in np.argsort(dist)[:k_each]:
            keep.add(int(apps[i]))
    return keep


def compute():
    from openTSNE import TSNE as OpenTSNE
    from openTSNE.affinity import Multiscale
    from openTSNE import initialization

    fs = sorted(INF_DIR.glob('WEEK-2022-*.npz'), key=week_num)
    fs = [f for f in fs if week_num(f) >= REF_WEEK]
    rng = np.random.RandomState(SEED)

    drifter_ids = set(DRIFTERS)
    dest_ids = set(DESTS)
    MAX_DRIFTER_PER_WEEK = 60      # dense track per week
    MAX_DEST_PER_WEEK = 90         # dense destination cluster (its own reference + own drift)
    MAX_NBR_PER_WEEK = 26          # dense neighbour background
    MAX_FAR_PER_CLASS_WEEK = 2     # very sparse far context (keeps a global frame)

    # focused neighbourhood: drifters + dests + each drifter's post-jump mode
    cents = _reference_centroids()
    anchors = [cents[c] for c in list(drifter_ids) + list(dest_ids) if c in cents]
    for c in drifter_ids:
        post = [np.load(f)['embeddings'][
                    np.load(f)['true_labels'][np.load(f)['embedding_indices']] == c]
                for f in fs if week_num(f) >= 34]
        post = np.concatenate([p for p in post if len(p)])
        if len(post):
            anchors.append(post.mean(0))
    neighbour_ids = _neighbour_apps(cents, anchors) - drifter_ids - dest_ids
    print(f'{len(neighbour_ids)} neighbour applications kept dense; the rest stay sparse')

    chunks, cls_ids, week_ids, role_ids = [], [], [], []
    # role: 0 far-context, 1 drifter, 2 destination, 3 neighbour
    for f in fs:
        wn = week_num(f)
        d = np.load(f)
        emb = d['embeddings']
        lab = d['true_labels'][d['embedding_indices']]
        for c in np.unique(lab):
            idx = np.where(lab == c)[0]
            if c in drifter_ids:
                budget, role = MAX_DRIFTER_PER_WEEK, 1
            elif c in dest_ids:
                budget, role = MAX_DEST_PER_WEEK, (2 if wn == REF_WEEK else 0)
            elif c in neighbour_ids:
                budget, role = MAX_NBR_PER_WEEK, 3
            else:
                budget, role = MAX_FAR_PER_CLASS_WEEK, 0
            if len(idx) > budget:
                idx = rng.choice(idx, budget, replace=False)
            if len(idx):
                chunks.append(emb[idx])
                cls_ids.append(np.full(len(idx), c))
                week_ids.append(np.full(len(idx), wn))
                role_ids.append(np.full(len(idx), role))

    X = np.concatenate(chunks).astype(np.float32)
    cls = np.concatenate(cls_ids)
    week = np.concatenate(week_ids)
    role = np.concatenate(role_ids)
    print(f'fitting openTSNE on {len(X)} points '
          f'(drifter={int((role==1).sum())}, dest-ref={int((role==2).sum())}, '
          f'bg={int((role==0).sum())})')

    # standardize before PCA-init / affinities
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
    aff = Multiscale(Xs, perplexities=[30, 50], metric='cosine',
                     n_jobs=-1, random_state=SEED, verbose=True)
    init = initialization.pca(Xs, random_state=SEED)
    tsne = OpenTSNE(n_jobs=-1, verbose=True, random_state=SEED)
    emb2d = tsne.fit(affinities=aff, initialization=init)
    xy = np.asarray(emb2d)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, xy=xy, cls=cls, week=week, role=role,
             drifters=np.array(list(DRIFTERS)), dests=np.array(list(DESTS)),
             ref_week=REF_WEEK)
    print(f'saved cache -> {CACHE}  ({len(xy)} points)')


# ---------------------------------------------------------------------------
# Stage 2: rendering helpers
# ---------------------------------------------------------------------------

GREY = '#c9c9d0'
CMAP = 'viridis'
DEST_COLORS = {87: '#d1495b', 5: '#5d3a9b'}   # instagram=warm, adobe-cloud=purple


def _hull(ax, pts, color, label, zorder=2):
    """Shaded hull + label for a destination reference cluster.

    The hull is drawn on the dense CORE of the cluster (points within the central
    80 percent by distance to the medoid) so a few t-SNE outliers do not inflate a
    huge diffuse polygon. All points are still scattered."""
    from scipy.spatial import ConvexHull
    from matplotlib.patches import Polygon
    med = np.median(pts, axis=0)
    r = np.linalg.norm(pts - med, axis=1)
    core = pts[r <= np.percentile(r, 80)]
    if len(core) >= 3:
        try:
            h = ConvexHull(core)
            poly = core[h.vertices]
            ax.add_patch(Polygon(poly, closed=True, facecolor=color, alpha=0.22,
                                 edgecolor=color, lw=2.2, zorder=zorder))
        except Exception:
            pass
    ax.scatter(pts[:, 0], pts[:, 1], s=13, c=color, alpha=0.60,
               linewidths=0, zorder=zorder + 1, rasterized=True)
    return float(med[0]), float(med[1])


def _panel(ax, xy, cls, week, role, drifter_id, drifter_name, dest_id, dest_name,
           title, show_cbar_ref=None, focus_pad=0.30, label_home=False,
           home_offset=(12, 12), home_ha='left'):
    """One collision panel: grey background, destination hull, drifter coloured by week,
    home->late arrow. Returns the scatter handle (for a shared colorbar)."""
    is_focal = cls == drifter_id
    fxy, fwk = xy[is_focal], week[is_focal]
    uw = np.array(sorted(np.unique(fwk)))
    cent = np.array([fxy[fwk == w].mean(0) for w in uw])

    # background: everything that is not the focal drifter and not the shown dest cluster
    is_destref = (role == 2) & (cls == dest_id) if dest_id is not None else np.zeros(len(cls), bool)
    bg = ~is_focal & ~is_destref
    ax.scatter(xy[bg, 0], xy[bg, 1], s=4, c=GREY, alpha=0.30, linewidths=0,
               zorder=1, rasterized=True)

    dest_cxy = None
    if dest_id is not None:
        dcolor = DEST_COLORS[dest_id]
        dpts = xy[is_destref]
        dcx, dcy = _hull(ax, dpts, dcolor, dest_name, zorder=2)
        dest_cxy = (dcx, dcy)

    norm = plt.Normalize(uw.min(), uw.max())
    sc = ax.scatter(fxy[:, 0], fxy[:, 1], s=20, c=fwk, cmap=CMAP, norm=norm,
                    alpha=0.90, linewidths=0.25, edgecolors='white', zorder=5,
                    rasterized=True)
    seg = np.stack([cent[:-1], cent[1:]], axis=1)
    ax.add_collection(LineCollection(seg, cmap=CMAP, norm=norm, array=uw[:-1],
                                     linewidths=2.2, alpha=0.85, zorder=6))
    ax.scatter(*cent[0], marker='o', s=150, facecolor='none', edgecolor='k',
               linewidths=2.0, zorder=7)
    ax.scatter(*cent[-1], marker='s', s=150, facecolor='none', edgecolor='k',
               linewidths=2.0, zorder=7)

    # arrow from home (reference) centroid to late centroid
    ax.add_patch(FancyArrowPatch(tuple(cent[0]), tuple(cent[-1]),
                                 arrowstyle='-|>', mutation_scale=22,
                                 lw=2.2, color='k', alpha=0.85, zorder=8,
                                 shrinkA=8, shrinkB=8))

    # destination label near its cluster
    if dest_cxy is not None:
        ax.annotate(dest_name, xy=dest_cxy, xytext=(0, 14), textcoords='offset points',
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    color=DEST_COLORS[dest_id], zorder=9,
                    path_effects=_stroke())

    # label the drifter's own reference (home) region
    if label_home:
        ax.annotate(f'{drifter_name}\n(reference)', xy=tuple(cent[0]), xytext=home_offset,
                    textcoords='offset points', ha=home_ha, va='bottom',
                    fontsize=10, fontweight='bold', color='#1a1a1a', zorder=9,
                    path_effects=_stroke())

    # focus the view on the action (drifter track + its destination)
    pts = [fxy]
    if dest_id is not None:
        pts.append(xy[is_destref])
    focus = np.concatenate(pts)
    xlo, xhi = focus[:, 0].min(), focus[:, 0].max()
    ylo, yhi = focus[:, 1].min(), focus[:, 1].max()
    px, py = focus_pad * (xhi - xlo + 1e-6), focus_pad * (yhi - ylo + 1e-6)
    ax.set_xlim(xlo - px, xhi + px)
    ax.set_ylim(ylo - py, yhi + py)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=13, fontweight='bold', pad=8)
    for s in ax.spines.values():
        s.set_color('#888'); s.set_linewidth(0.8)
    return sc, norm


def _stroke():
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=2.6, foreground='white')]


def _legend(ax, has_dest=True):
    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor='none',
               markeredgecolor='k', markersize=9, markeredgewidth=2,
               label='reference centroid'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='none',
               markeredgecolor='k', markersize=9, markeredgewidth=2,
               label='late-week centroid'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=GREY,
               markersize=7, label='other applications'),
    ]
    ax.legend(handles=handles, loc='lower left', fontsize=8.5, framealpha=0.9,
              facecolor='white', edgecolor='#bbb')


# ---------------------------------------------------------------------------
# Candidate designs
# ---------------------------------------------------------------------------

def render():
    d = np.load(CACHE)
    xy, cls, week, role = d['xy'], d['cls'], d['week'], d['role']
    names = load_names()
    OUT.mkdir(parents=True, exist_ok=True)

    def save(fig, stem):
        for ext in ('png', 'pdf'):
            fig.savefig(OUT / f'{stem}.{ext}', dpi=350, bbox_inches='tight',
                        facecolor='white')
        plt.close(fig)
        print(f'  saved -> {OUT}/{stem}.png|pdf')

    # ---- Candidate A: single hero, docker-registry -> adobe-cloud ----
    # The geometrically clean collision: the late-week track lands inside the
    # destination cluster in the t-SNE map (verified: late centroid ~21 from the
    # adobe-cloud reference cluster vs ~176 for the home centroid).
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sc, norm = _panel(ax, xy, cls, week, role, 49, 'docker-registry', 5, 'adobe-cloud',
                      'A drifted application teleports out of its own\n'
                      'region and into another application\'s region',
                      label_home=True)
    _legend(ax)
    cb = fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.045)
    cb.set_label('week', fontsize=10)
    fig.tight_layout()
    save(fig, 'candidate_A_hero_docker_adobe')

    # ---- Candidate B: 2-panel contrast, collision vs scatter ----
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))
    _panel(axes[0], xy, cls, week, role, 49, 'docker-registry', 5, 'adobe-cloud',
           'Collision: lands in adobe-cloud')
    _legend(axes[0])
    # scatter panel: eset-edtd, no coherent destination -> no dest hull
    sc2, _ = _panel(axes[1], xy, cls, week, role, 57, 'eset-edtd', None, None,
                    'Scatter: disperses, no single destination',
                    focus_pad=0.16)
    cb = fig.colorbar(sc2, ax=axes, pad=0.012, fraction=0.035)
    cb.set_label('week', fontsize=10)
    save(fig, 'candidate_B_contrast_collision_vs_scatter')

    # ---- Candidate C: 3-panel ----
    # docker->adobe (clean landing), eset-edf->instagram (moves toward instagram
    # but stays partly resolved), eset-edtd (scatter).
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4))
    _panel(axes[0], xy, cls, week, role, 49, 'docker-registry', 5, 'adobe-cloud',
           'Collision: lands in adobe-cloud')
    _legend(axes[0])
    _panel(axes[1], xy, cls, week, role, 56, 'eset-edf', 87, 'instagram',
           'Collision: moves toward instagram')
    sc3, _ = _panel(axes[2], xy, cls, week, role, 57, 'eset-edtd', None, None,
                    'Scatter: no single destination', focus_pad=0.16)
    cb = fig.colorbar(sc3, ax=axes, pad=0.010, fraction=0.028)
    cb.set_label('week', fontsize=10)
    save(fig, 'candidate_C_three_panel')

    # ---- Candidate D: discrete-jump ONLY (no destination, no confuser) ----
    # Demonstrates the single concept: an application sits in its own region and
    # then jumps out of it. No destination cluster is shaded or named, so nothing
    # but the discrete per-application teleport is asserted. docker-registry gives
    # the cleanest home cluster and the tightest post-jump landing.
    for did, dname, stem in ((49, 'docker-registry', 'candidate_D_discrete_jump'),
                             (57, 'eset-edtd', 'candidate_D_discrete_jump_edtd')):
        fig, ax = plt.subplots(figsize=(6.8, 5.8))
        sc, norm = _panel(ax, xy, cls, week, role, did, dname, None, None,
                          'Drift is a discrete, per-application jump:\n'
                          'an application leaves its own region',
                          focus_pad=0.22, label_home=True,
                          home_offset=(-14, 10), home_ha='right')
        _legend(ax)
        cb = fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.045)
        cb.set_label('week', fontsize=10)
        fig.tight_layout()
        save(fig, stem)

    print('done')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['compute', 'render', 'both'], default='both')
    args = ap.parse_args()
    if args.stage in ('compute', 'both'):
        compute()
    if args.stage in ('render', 'both'):
        render()
