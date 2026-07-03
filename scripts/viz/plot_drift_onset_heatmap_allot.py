#!/usr/bin/env python
"""
Discrete per-class drift on the closed-world dataset — classes sorted by drift week.
===================================================================================

The closed-world analogue of the CESNET per-class centroid-drift heatmap
(archive/plot_feature_drift.py), but rows are ordered by **teleportation onset
window** instead of max drift. If drift is discrete & asynchronous (the paper's
thesis), the onset-sorted heatmap shows a clean staircase: each class holds a
stable (pale) signature for months, then jumps (dark) and stays dark — with the
jump week marching down the rows. A smooth global drift would instead show a
uniform left-to-right gradient with no per-row step.

Per-class centroid drift in frozen-embedding space:
  d(c,w) = || mean_emb(c, window w) - mean_emb(c, ref window) ||_2
computed on the stored ~1% embedding subsample (true labels via embedding_indices).
Onset(c) = first forward window where d(c,w) >= ONSET_FRAC * max_w d(c,w) AND the
drift stays above that level for the rest of the timeline (a sustained jump, not a
transient). Classes that never cross are placed last (no discrete teleportation).

Anonymized: opaque class indices only, "closed-world dataset (anonymized)".
Output: figs/repair/fig_drift_onset_allot.{png,pdf} + a printed step-vs-smooth stat.
"""
import glob
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
MIN_EMB = 12          # need >= this many embedding rows for a class-window centroid
MIN_WINDOWS = 20      # class must be measurable in >= this many forward windows
ONSET_FRAC = 0.55     # fraction of a class's own max drift that counts as "jumped"
PANELS = [
    ('quarter_eq', 13, 'Quarter source (clean regime)'),
    ('early_eq', 1, 'Early source'),
]


def win_num(p):
    return int(os.path.basename(p).replace('window_', '').replace('.npz', ''))


def class_centroids(path):
    """{class -> centroid} from a window's embedding subsample (true labels)."""
    d = np.load(path)
    emb = d['embeddings'].astype(np.float32)
    lab = d['true_labels'][d['embedding_indices']]
    out = {}
    for c in np.unique(lab):
        m = lab == c
        if m.sum() >= MIN_EMB:
            out[int(c)] = emb[m].mean(0)
    return out


def build_matrix(panel, src):
    fs = sorted(glob.glob(str(ROOT / f'exps/allot_multimodal/{panel}/inference/window_*.npz')),
                key=win_num)
    fwd = [f for f in fs if win_num(f) > src]
    ref_path = ROOT / f'exps/allot_multimodal/{panel}/inference/window_{src:02d}.npz'
    ref = class_centroids(ref_path)
    weeks = [win_num(f) for f in fwd]
    classes = sorted(ref.keys())
    cidx = {c: i for i, c in enumerate(classes)}
    D = np.full((len(classes), len(weeks)), np.nan)
    for j, f in enumerate(fwd):
        cur = class_centroids(f)
        for c, v in cur.items():
            if c in ref:
                D[cidx[c], j] = np.linalg.norm(v - ref[c])
    # keep classes measurable in enough windows
    keep = np.isfinite(D).sum(1) >= MIN_WINDOWS
    return D[keep], np.array(weeks), np.array(classes)[keep]


def onset_and_stepness(D, weeks):
    """Per class: onset window index, and a step-vs-smooth score in [0,1].
    step score = (drift right after onset) / (drift is monotone-gradient baseline);
    operationally: 1 - (pre-onset mean / post-onset mean), high = clean step."""
    n = D.shape[0]
    onset = np.full(n, len(weeks))       # default: never (placed last)
    is_step = np.zeros(n, bool)
    for i in range(n):
        row = D[i]
        fin = np.isfinite(row)
        if fin.sum() < MIN_WINDOWS:
            continue
        mx = np.nanmax(row)
        if mx <= 0:
            continue
        thr = ONSET_FRAC * mx
        above = fin & (row >= thr)
        idx = np.where(above)[0]
        if len(idx) == 0:
            continue
        o = idx[0]
        # sustained: >= 60% of finite windows at/after o stay above thr
        tail = row[o:][np.isfinite(row[o:])]
        if len(tail) and (tail >= thr).mean() >= 0.6:
            onset[i] = o
            pre = row[:o][np.isfinite(row[:o])]
            post = tail
            if len(pre) >= 2 and post.mean() > 0:
                # clean step = low, flat pre level relative to post
                is_step[i] = (pre.mean() / post.mean()) < 0.6
            else:
                is_step[i] = o <= 2  # jumped almost immediately
    return onset, is_step


def main():
    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (panel, src, title) in zip(axes, PANELS):
        D, weeks, classes = build_matrix(panel, src)
        onset, is_step = onset_and_stepness(D, weeks)
        order = np.argsort(onset, kind='stable')
        Dp = D[order]
        # normalize each row to [0,1] by its own max so the staircase is visible
        rowmax = np.nanmax(Dp, axis=1, keepdims=True)
        rowmax[rowmax == 0] = 1
        Dn = Dp / rowmax
        Dn_masked = np.ma.masked_invalid(Dn)
        cmap = plt.cm.YlOrRd.copy()
        cmap.set_bad('white')
        im = ax.imshow(Dn_masked, aspect='auto', cmap=cmap, vmin=0, vmax=1,
                       interpolation='nearest')
        ax.set_xticks(range(0, len(weeks), 4))
        ax.set_xticklabels(weeks[::4], fontsize=7)
        ax.set_xlabel('Window (time →)')
        ax.set_ylabel(f'Class (sorted by drift-onset window), n={len(classes)}')
        # mark onset per row with a dot
        oo = onset[order].astype(float)
        yv = np.arange(len(oo))
        valid = oo < len(weeks)
        ax.plot(oo[valid], yv[valid], '.', color='black', ms=1.6, alpha=0.7)
        stepfrac = is_step.mean()
        drifted = (onset < len(weeks)).mean()
        ax.set_title(f'{title}\n{drifted*100:.0f}% of classes teleport; '
                     f'{stepfrac*100:.0f}% clean step-like', fontsize=10)
        results[panel] = dict(n=len(classes), drifted=float(drifted),
                              stepfrac=float(stepfrac), weeks=weeks.tolist())
        print(f'{panel}: {len(classes)} classes | {drifted*100:.0f}% teleport '
              f'| {stepfrac*100:.0f}% clean step | onset windows '
              f'{sorted(set(int(weeks[int(o)]) for o in onset if o < len(weeks)))[:12]}...')
    fig.colorbar(im, ax=axes, label='per-class drift (normalized to own max)',
                 fraction=0.025, pad=0.02)
    fig.suptitle('Discrete per-class drift on a closed-world dataset (anonymized) — '
                 'classes sorted by teleportation window', fontsize=11)
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'figs/repair/fig_drift_onset_allot.{ext}',
                    dpi=160 if ext == 'png' else None, bbox_inches='tight')
    print('saved figs/repair/fig_drift_onset_allot.{png,pdf}')
    import json
    with open(ROOT / 'results/allot_maintenance/drift_onset_stats.json', 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
