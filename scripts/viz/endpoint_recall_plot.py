#!/usr/bin/env python
"""Plot recall-vs-week per serving endpoint (ASN) for one or more apps, the
generalized 'firefox_endpoint' figure. Serving endpoints are DISCOVERED per app
(top ASNs by total flow volume), coloured by that endpoint's share of the week's
traffic. Reads results/case_studies/<app>_allyear_endpoints.npz. Writes figs_repro/.
"""
import sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
TRAIN_WEEK = 16   # reference/train week; x-axis is plotted as weeks from train (week - 16)
# best-effort ASN -> provider name for common cloud/CDN/serving networks
ASN_NAMES = {
    16509:'AWS', 14618:'AWS', 15169:'Google', 396982:'Google Cloud', 8075:'Microsoft',
    13335:'Cloudflare', 20940:'Akamai', 16625:'Akamai', 54113:'Fastly',
    31898:'Oracle Cloud', 792:'Oracle', 2906:'Netflix', 40027:'Netflix', 55095:'Netflix',
    394406:'Zoom', 398453:'Zoom', 32871:'Zoom', 3766:'SSC', 2852:'CESNET',
}
COLORS = ['#1f77b4','#d62728','#2ca02c','#9467bd','#ff7f0e']
MARKS  = ['o','s','^','D','v']

def name(a):
    return ASN_NAMES.get(int(a), f'AS{int(a)}')

import os, glob
def app_metrics_by_week(app_idx, weeks):
    """Overall per-week precision P, recall R, and F1 for the app class, from the
    frozen Week-16 full-test predictions. These are class-level (all endpoints
    pooled): the 'overall app F1' curve and the shared precision used for the
    per-endpoint F1 both come from here."""
    P, R, F1 = {}, {}, {}
    for w in weeks:
        f = glob.glob(f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla/WEEK-2022-{w:02d}.npz')
        if not f: P[w] = R[w] = F1[w] = np.nan; continue
        v = np.load(f[0], allow_pickle=True); tl = v['true_labels']; pl = v['pred_labels']
        predA = int((pl == app_idx).sum()); trueA = int((tl == app_idx).sum())
        tp = int(((tl == app_idx) & (pl == app_idx)).sum())
        p = (tp / predA) if predA >= 10 else np.nan
        r = (tp / trueA) if trueA >= 10 else np.nan
        P[w] = p; R[w] = r
        F1[w] = (2 * p * r / (p + r)) if (np.isfinite(p) and np.isfinite(r) and p + r > 0) else np.nan
    return P, R, F1

def load_cache(app):
    p = f'{ROOT}/results/case_studies/{app}_allyear_endpoints.npz'
    if os.path.exists(p):
        z = np.load(p); return z['week'].astype(int), z['asn'].astype(int), z['correct'].astype(float), int(z['app_idx'])
    if app == 'firefox-settings':
        z = np.load(f'{ROOT}/results/case_studies/firefox_allyear_emb.npz')
        return z['week'].astype(int), z['asn'].astype(int), z['correct'].astype(float), int(z['ff_idx'])
    raise FileNotFoundError(f'no endpoint cache for {app}')

def draw_app(ax, app, metric='recall', max_end=4, min_total=300, min_week=15, title=None):
    """Draw the endpoint-recall/F1 panel for one app onto `ax`. Returns the
    scatter mappable (for a shared colorbar)."""
    wk, asn, cor, app_idx = load_cache(app)
    weeks = np.array(sorted(set(wk.tolist())))
    P, _, appF1 = app_metrics_by_week(app_idx, weeks)
    # discover serving endpoints: top ASNs by total volume
    uniq, cnt = np.unique(asn, return_counts=True)
    order = np.argsort(-cnt)
    majors = [int(uniq[i]) for i in order if cnt[i] >= min_total][:max_end]
    print(f'\n{app}: {len(wk)} flows, top endpoints:')
    for i in order[:8]:
        print(f'  AS{int(uniq[i])} ({name(uniq[i])}): {int(cnt[i])} flows')

    dx = np.linspace(-0.18, 0.18, len(majors)) if len(majors) > 1 else [0.0]
    DX = {a: d for a, d in zip(majors, dx)}
    cmap = plt.cm.plasma
    nz = len(majors)
    sc = None
    # majors is ordered high->low total traffic; draw so higher-traffic endpoints
    # sit in front (higher z-order = more visible).
    for k, a in enumerate(majors):
        rec = np.full(len(weeks), np.nan); shr = np.full(len(weeks), np.nan)
        for i, w in enumerate(weeks):
            mw = wk == w; me = mw & (asn == a)
            if mw.sum() > 0: shr[i] = me.sum() / mw.sum()
            if me.sum() >= min_week:
                R = cor[me].mean()
                if metric == 'f1':
                    pw = P[w]
                    rec[i] = (2 * pw * R / (pw + R)) if (np.isfinite(pw) and pw + R > 0) else np.nan
                else:
                    rec[i] = R
        ok = np.isfinite(rec); xo = (weeks[ok] - TRAIN_WEEK) + DX[a]
        zline = 2 + (nz - k); zpts = 2 + nz + (nz - k)   # more traffic -> more in front
        ax.plot(xo, rec[ok], '-', color=COLORS[k], lw=1.6, alpha=0.55, zorder=zline)
        sc = ax.scatter(xo, rec[ok], c=shr[ok], cmap=cmap, vmin=0, vmax=1, s=70,
                        marker=MARKS[k], edgecolor=COLORS[k], linewidth=1.6, zorder=zpts)
    # overall app F1 over time (all endpoints pooled), drawn on top for context
    f1arr = np.array([appF1[w] for w in weeks]); okf = np.isfinite(f1arr)
    ax.plot(weeks[okf] - TRAIN_WEEK, f1arr[okf], 'k--', lw=1.8, marker='.', ms=7, zorder=3 * nz + 6, alpha=0.9)
    ylab = f'F1 on {app}' if metric == 'f1' else f'Recall on {app}'
    ax.set_ylabel(ylab); ax.set_ylim(-0.03, 1.03); ax.set_xlim(-1, 37); ax.grid(alpha=0.25)
    if title: ax.set_title(title, fontsize=10, loc='left')
    handles = [Line2D([0],[0], color=COLORS[k], lw=2, marker=MARKS[k], mfc='white',
               mec=COLORS[k], label=f'{name(a)} (AS{a})') for k, a in enumerate(majors)]
    handles.append(Line2D([0],[0], color='k', ls='--', lw=1.8, marker='.', label='overall app F1'))
    ax.legend(handles=handles, loc='center left', fontsize=8.5, title='Serving endpoint')
    return sc

def plot_app(app, metric='recall'):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sc = draw_app(ax, app, metric)
    ax.set_xlabel('Time from train [weeks]')
    if sc is not None:
        fig.colorbar(sc, ax=ax).set_label('Relative traffic share that week (endpoints sum to 1)')
    fig.tight_layout()
    suffix = 'f1' if metric == 'f1' else 'recall'
    out = f'{ROOT}/figs_repro/{app}_endpoint_{suffix}.png'
    fig.savefig(out, dpi=140); fig.savefig(out.replace('.png', '.pdf'))
    print('saved', out)

def plot_stacked(apps, metric='recall', titles=None, out_name='firefox_zoom_endpoint_recall'):
    fig, axes = plt.subplots(len(apps), 1, figsize=(8.2, 4.3 * len(apps)), sharex=True)
    if len(apps) == 1: axes = [axes]
    sc = None
    for i, app in enumerate(apps):
        t = titles[i] if titles else None
        sc = draw_app(axes[i], app, metric, title=t) or sc
    axes[-1].set_xlabel('Time from train [weeks]')
    if sc is not None:
        cb = fig.colorbar(sc, ax=axes, fraction=0.046, pad=0.02)
        cb.set_label('Relative traffic share that week (endpoints sum to 1)')
    for p in [f'{ROOT}/figs_repro/{out_name}.png', f'{ROOT}/figs_repro/{out_name}.pdf',
              f'{ROOT}/paper/figs/{out_name}.png']:
        fig.savefig(p, dpi=140)
    print('saved stacked', out_name)

if __name__ == '__main__':
    args = sys.argv[1:]
    if args and args[0] == 'stacked':
        plot_stacked(['firefox-settings', 'zoom'], metric='recall',
                     titles=['(a) firefox-settings', '(b) zoom'],
                     out_name='firefox_zoom_endpoint_recall')
    else:
        for a in (args or ['netflix', 'zoom', 'firefox-settings']):
            plot_app(a, metric='recall'); plot_app(a, metric='f1')
