#!/usr/bin/env python
"""Single-panel (clean-regime-only) variants of two paper figures, for the lean
rewrite where the second regime and the week-10 event are parked out of scope.
New output files; the two-panel originals are untouched.
  figs/repair/fig_maintenance_strategies_single.{png,pdf}
  figs/repair/fig_drift_onset_single.{png,pdf}
Wording rules: "application" (not class), no week-16 / regime / teleportation
labels anywhere in the rendered image.
"""
import glob, os, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')

# ---------------- maintenance (from fig_maintenance_strategies.py, W16 cfg) ---
CACHE, REF = 'figs/isolation_w16/isolation_scores_cache.npz', 16
DANN_DIR = 'results/inference/dann_fwd_w16_diagonal'
COTTA_DIR = 'results/inference_auditfix/week_16_cotta_bs256'
FWD_DIR, RETRAIN_WK = 'results/inference/retrain_w42_fwd', 42
OURS_PAT = 'logs/*discdetv5_637345*.out'


def parse_log(pat):
    fs = sorted(glob.glob(str(ROOT / pat)))
    A = {}
    if fs:
        for line in open(fs[-1]):
            m = re.match(r'\[wk\s*(\d+)\].*globalF1 ([\d.]+) -> ([\d.]+)', line)
            if m:
                A[int(m.group(1))] = float(m.group(3))
    return A


def panel_data(cache, ref):
    z = np.load(ROOT / cache, allow_pickle=True)
    wn = z['week_nums']
    fwd = wn > ref
    F1t = z['F1_true'][fwd]
    Nt = z['Ntrue'][fwd]
    f1ref = z['f1_ref']
    pres = (Nt >= 30) & np.isfinite(f1ref)[None, :] & (f1ref[None, :] > 0)
    return [int(x) for x in wn[fwd]], F1t, pres


def per_class_f1(true, pred, n=180):
    f1 = np.full(n, np.nan)
    for c in np.unique(true):
        tm, pm = true == c, pred == c
        tp = np.sum(tm & pm)
        d = 2 * tp + np.sum(~tm & pm) + np.sum(tm & ~pm)
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


def npz_curve(inf_dir, weeks, pres):
    out = {}
    for t, w in enumerate(weeks):
        p = ROOT / inf_dir / f'WEEK-2022-{w:02d}.npz'
        if not p.exists():
            continue
        d = np.load(p)
        out[w] = float(np.nanmean(per_class_f1(d['true_labels'], d['pred_labels'])[pres[t]]))
    return out


def sixmonth_curve(weeks, froz, fwd_dir, first_retrain, pres, diag):
    fwd = npz_curve(fwd_dir, weeks, pres)

    def val(w):
        if w < first_retrain:
            return froz[w]
        if w == first_retrain:
            return diag.get(w, np.nan)
        return fwd.get(w, np.nan)
    return {w: val(w) for w in weeks}


def maintenance_single():
    weeks, F1t, pres = panel_data(CACHE, REF)
    froz = {w: float(np.nanmean(F1t[t][pres[t]])) for t, w in enumerate(weeks)}
    rt1 = npz_curve('results/inference/weekly_retrain_diagonal', weeks, pres)
    rt26 = sixmonth_curve(weeks, froz, FWD_DIR, RETRAIN_WK, pres, rt1)
    dann = npz_curve(DANN_DIR, weeks, pres)
    cotta = npz_curve(COTTA_DIR, weeks, pres)
    ours = parse_log(OURS_PAT)

    fig, ax = plt.subplots(figsize=(6.6, 4.2))

    def line(cur, *a, **kw):
        w = sorted(k for k in cur if np.isfinite(cur[k]))
        if w:
            ax.plot(w, [cur[x] for x in w], *a, **kw)

    line(rt1, '--', color='#95a5a6', lw=1.4, label='Retrain weekly')
    line(rt26, '--', color='#b57edc', lw=1.4, label='Retrain every 6 months')
    line(dann, '-', color='#2980b9', lw=1.6, label='DANN')
    line(cotta, '-', color='#e67e22', lw=1.4, label='CoTTA')
    line(froz, '-', color='#c0392b', lw=1.8, label='Deployed model')
    line(ours, '-', color='#145a32', lw=2.2, marker='o', ms=3, label='Ours')
    ax.set_xlabel('Week of 2022')
    ax.set_ylabel('Macro-$F_1$')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc='lower left', framealpha=0.9)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'figs/repair/fig_maintenance_strategies_single.{ext}',
                    dpi=200 if ext == 'png' else None)
    plt.close(fig)
    print('saved fig_maintenance_strategies_single.{png,pdf}', flush=True)


# ---------------- drift onset (from plot_drift_onset_heatmap_cesnet.py) -------
MIN_EMB, MIN_WEEKS, ONSET_FRAC = 12, 18, 0.55
INF, SRC = 'results/inference_auditfix/week_16_vanilla_bs64', 16


def wk(p):
    return int(os.path.basename(p).replace('WEEK-2022-', '').replace('.npz', ''))


def centroids(path):
    d = np.load(path)
    emb = d['embeddings'].astype(np.float32)
    lab = d['true_labels'][d['embedding_indices']]
    return {int(c): emb[lab == c].mean(0) for c in np.unique(lab)
            if (lab == c).sum() >= MIN_EMB}


def build(inf, src):
    fs = sorted(glob.glob(str(ROOT / inf / 'WEEK-2022-*.npz')), key=wk)
    fwd = [f for f in fs if wk(f) > src]
    ref = centroids(ROOT / inf / f'WEEK-2022-{src:02d}.npz')
    weeks = [wk(f) for f in fwd]
    classes = sorted(ref)
    ci = {c: i for i, c in enumerate(classes)}
    D = np.full((len(classes), len(weeks)), np.nan)
    for j, f in enumerate(fwd):
        for c, v in centroids(f).items():
            if c in ref:
                D[ci[c], j] = np.linalg.norm(v - ref[c])
    keep = np.isfinite(D).sum(1) >= MIN_WEEKS
    return D[keep], np.array(weeks)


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


def onset_single():
    D, weeks = build(INF, SRC)
    onset = onset_step(D, weeks)
    order = np.argsort(onset, kind='stable')
    Dp = D[order]
    rm = np.nanmax(Dp, 1, keepdims=True)
    rm[rm == 0] = 1
    Dn = np.ma.masked_invalid(Dp / rm)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad('white')
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(Dn, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
    oo = onset[order].astype(float)
    yv = np.arange(len(oo))
    ok = oo < len(weeks)
    ax.plot(oo[ok], yv[ok], '.', color='black', ms=1.6, alpha=0.7)
    ax.set_xticks(range(0, len(weeks), 4))
    ax.set_xticklabels(weeks[::4], fontsize=7)
    ax.set_xlabel('Week of 2022 (time →)')
    ax.set_ylabel(f'Application (sorted by drift-onset week), n={D.shape[0]}')
    fig.colorbar(im, ax=ax, label='per-application drift (normalized to own max)',
                 fraction=0.04, pad=0.02)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / f'figs/repair/fig_drift_onset_single.{ext}',
                    dpi=160 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)
    print('saved fig_drift_onset_single.{png,pdf}', flush=True)


if __name__ == '__main__':
    maintenance_single()
    onset_single()
