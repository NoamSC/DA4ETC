#!/usr/bin/env python
"""IMC27 STEP 2.4: one figure per dataset - several apps' weekly F1 under the frozen source model,
each jumping in a different week, over the all-apps macro-F1 (gray).

TLS: week-16 source, MM backbone, weeks 16-52 (figs_repro/isolation_scores_cache.npz; class-week shown
only if Ntrue >= 30, the panel rule). QUIC: source 2024-W41, 2024-W41..2025-W22 (excluded weeks left as
gaps; model quic_data.SRC_RUN = source_final, via b1_anatomy.panel). Dashed line = the canonical e4 step fit
(anat_common.fit_all). Apps chosen as gated step apps (paper rule: drop > 0.15, BIC step, fitted loss >= GATE) with
changepoints in different weeks, listed in step order; TLS avoids the weeks 25-26 cluster (22 June artifact, NUMBERS A9);
QUIC includes one 17 Feb app (google-calendar). 15 Nov (N15): QUIC openx -> uber (openx is not degraded on source_final,
NUMBERS A7b); main() asserts every shown app is a gated step.

Output: figs/anatomy/paper/fig_jumps.png (TLS and QUIC panels; PNG only), and
results/anatomy/paper/p4_fig_jumps.json (plotted values + fits).
"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, N_PRESENT, GATE, fit_all, flatten_png  # noqa: E402
import b1_anatomy as B  # noqa: E402

sys.path.insert(0, ROOT)
from data_utils.cesnet_labels import load_label_mapping  # noqa: E402

OUT = f'{ROOT}/figs/anatomy/paper'
OUTJ = f'{ROOT}/results/anatomy/paper/p4_fig_jumps.json'
TLS_APPS = ['adobe-notifications', 'docker-registry', 'adobe-updater', 'firefox-settings']
QUIC_APPS = ['google-pay', 'google-hangouts', 'google-calendar', 'uber']
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']   # validated categorical slots 1-4 (light)
MARKERS = ['o', 's', '^', 'D']
GRAY, INK, INK2, SURF = '#8a8985', '#0b0b0b', '#52514e', '#fcfcfb'


def gated(f, thr=0.15):
    """Paper step rule (p1_side_by_side 'gated'): degraded (drop > thr), BIC step, fitted loss at the step >= GATE."""
    return bool(f['drop'] > thr and f['step_wins'] and f['step_pre'] - f['step_post'] >= GATE)


def monday(year, week):
    return dt.date.fromisocalendar(year, week, 1)


def tls_data():
    c = np.load(f'{ROOT}/figs_repro/isolation_scores_cache.npz', allow_pickle=True)
    wk, F1, N, ref = c['week_nums'], c['F1_true'], c['Ntrue'], c['f1_ref']
    m = (wk >= 17) & (wk <= 52)
    W, F1, N = wk[m], F1[m], N[m]
    fits = fit_all(W, F1, N, ref)
    lm = load_label_mapping(Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))
    lm = lm[0] if isinstance(lm, tuple) else lm
    idx = {k: v for k, v in lm.items()}
    dates = [monday(2022, 16)] + [monday(2022, int(w)) for w in W]
    macro = [float(np.nanmean(np.where(N[0] >= 0, ref, np.nan)))] + [float(np.nanmean(F1[i])) for i in range(len(W))]
    series = {}
    for a in TLS_APPS:
        k = idx[a]
        y = [float(ref[k])] + [float(F1[i, k]) if N[i, k] >= N_PRESENT else np.nan for i in range(len(W))]
        f = fits[k]
        series[a] = dict(y=y, step_date=monday(2022, f['step_week']), pre=f['step_pre'], post=f['step_post'],
                         drop=f['drop'], step=f['step_wins'], step_label=f'2022-W{f["step_week"]:02d}',
                         gated=gated(f))
    return dates, macro, series


def quic_data():
    weeks, C, classes = B.panel(B.Q.SRC_RUN)
    idx = {w: i for i, w in enumerate(weeks)}
    src = '2024-W41'
    ref = np.where(C[idx[src]][3] > 0, B.f1(C[idx[src]]), np.nan)
    fwd = [w for w in weeks if w > src and w not in B.EXCL]
    Wq = np.array([idx[w] for w in fwd], float)
    F1q = np.stack([B.f1(C[idx[w]]) for w in fwd])
    Nq = np.stack([C[idx[w]][3] for w in fwd])
    fits = fit_all(Wq, F1q, Nq, ref)
    span = [w for w in weeks if w >= src]
    dates = [monday(int(w[:4]), int(w[-2:])) for w in span]
    macro = [np.nan if w in B.EXCL else float(B.f1(C[idx[w]]).mean()) for w in span]
    series = {}
    for a in QUIC_APPS:
        k = classes.index(a)
        y = [np.nan if (w in B.EXCL or C[idx[w]][3][k] < N_PRESENT) else float(B.f1(C[idx[w]])[k]) for w in span]
        f = fits[k]
        sw = weeks[int(f['step_week'])]
        series[a] = dict(y=y, step_date=monday(int(sw[:4]), int(sw[-2:])), pre=f['step_pre'], post=f['step_post'],
                         drop=f['drop'], step=f['step_wins'], step_label=sw, gated=gated(f))
    return dates, macro, series


def panel(ax, dates, macro, series, title, event=None):
    """One dataset: the apps' weekly F1 (markers), their fitted step (dashed) and the all-apps macro-F1 (gray)."""
    ax.grid(axis='y', color='#e4e3df', lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.plot(dates, macro, color=GRAY, lw=2.2, label='macro-F1, all apps', zorder=2, solid_capstyle='round')
    d0, d1 = dates[0], dates[-1]
    for (a, s), col, mk in zip(series.items(), COLORS, MARKERS):
        ax.plot(dates, s['y'], color=col, lw=1.1, marker=mk, ms=3.5, mew=0, label=a, zorder=3)
        sd = s['step_date']
        ax.plot([d0, sd, sd, d1], [s['pre'], s['pre'], s['post'], s['post']], color=col, lw=0.9, ls=(0, (3, 2)), zorder=2.5)
    if event:
        ax.axvline(event[0], color=INK2, lw=0.7, ls=':', zorder=1)
        ax.text(event[0], 1.0, event[1] + ' ', color=INK2, ha='right', va='top')
    ax.set_ylim(-0.02, 1.02)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
    ax.set_title(title, loc='left')
    ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.08), ncol=2, frameon=False, handlelength=1.8, columnspacing=1.0,
              borderaxespad=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    td, tm, ts = tls_data()
    qd, qm, qs = quic_data()
    bad = [a for a, v in {**ts, **qs}.items() if not v['gated']]
    assert not bad, f'not gated step apps: {bad}'
    # IMC '27: drawn at the printed two-column width (7.0 in); no text below 9 pt
    plt.rcParams.update({'font.size': 9, 'legend.fontsize': 9, 'axes.titlesize': 9, 'font.family': 'DejaVu Sans',
                         'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    # N20 (15 Nov): titles = dataset names only (training week in the text); y title as the approved caption ('weekly F1')
    panel(a1, td, tm, ts, 'CESNET-TLS-Year22')
    panel(a2, qd, qm, qs, 'CESNET-QUICEXT-25', event=(dt.date(2025, 2, 17), '17 Feb'))
    a1.set_ylabel('weekly F1')
    for a in (a1, a2):
        a.set_xlabel('week')
    fig.tight_layout(pad=0.3, w_pad=1.5)
    fig.savefig(f'{OUT}/fig_jumps.png', dpi=300, facecolor='white')
    flatten_png(f'{OUT}/fig_jumps.png')
    plt.close(fig)
    conv = lambda o: o.isoformat() if isinstance(o, dt.date) else (None if isinstance(o, float) and np.isnan(o) else o)  # noqa: E731
    rec = {}
    for k, (d, m, s) in dict(TLS=(td, tm, ts), QUIC=(qd, qm, qs)).items():
        rec[k] = dict(dates=[x.isoformat() for x in d], macro_f1=[conv(x) for x in m],
                      apps={a: {kk: ([conv(v) for v in vv] if kk == 'y' else conv(vv)) for kk, vv in v.items()} for a, v in s.items()})
    os.makedirs(os.path.dirname(OUTJ), exist_ok=True)
    json.dump(rec, open(OUTJ, 'w'), indent=1, default=float)
    for k in ('TLS', 'QUIC'):
        print(k, {a: (v['step_label'], round(v['pre'], 2), round(v['post'], 2), round(v['drop'], 2), v['step']) for a, v in rec[k]['apps'].items()})


if __name__ == '__main__':
    main()
