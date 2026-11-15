#!/usr/bin/env python
"""IMC27: the summary figures of the lean report / paper, drawn from existing outputs. fig_repair compares the lab-label
repair heads only with the label-free baselines (no update; label-free DANN, scored on the same eval rows from its saved
predictions); gap closed is stated against weekly retraining with every flow labeled, which is not plotted (different labels).

  fig_steps.png       step fraction of degraded apps vs the shuffled-week control (paper step rule; p1, p9)
  fig_causes.png      cause shares of the F1 lost in steps (p2)
  fig_adaptation.png  unsupervised adaptation: mean dF1 on apps that never changed, 95% CI (p5: a1_tls_v2, p5_a1_quic)
  fig_repair.png      TLS (+ QUIC panel) repair with lab labels vs label-free baselines: FQ macro-F1 vs lab labels/week, frozen source prior,
                      seeds 0-2 (R1 sources)
  fig_prior.png       no correction vs corrected held-out BBSE vs frozen source prior vs oracle, refit heads (p7)
  fig_stepweeks.png   when steps happen: step apps per changepoint week, TLS (artifact steps hatched) and QUIC (p1)
  fig_medic.png       MEDIC's weekly loop as a cycle: lab band (week t) -> network band (week t+1) -> every week
  fig_week10.png      appendix: week-10 exporter change, week-1 model (p11 w1)
  fig_june22.png      appendix: 22 June 2022 export/curation artifact timeline (a11)
  fig_decomp.png      TLS and QUIC: observed vs traffic-change-only vs app-mix-only (and x1e4) macro-F1 change (p11)
  fig_examples.png    six apps' weekly F1 with the step and ramp fits the rule compares (TLS + QUIC)
  fig_stepmap.png     every degraded app as a row sorted by step week, color = F1 lost (TLS w/o 22 June artifact steps, QUIC)
  fig_cases.png       firefox-settings (server network share) and docker-registry (packet sizes), one column (c1 JSONs)
  fig_google_weekly.png  17 Feb 2025 over the QUIC year: recall full vs resumed, full-size server datagrams (p13)
  fig_maintenance.png static vs every unsupervised method vs weekly retraining, weekly macro-F1, TLS + QUIC (NUMBERS A5b)
  fig_detector.png    label-free change detectors: per-app operating points + macro-F1 by recording schedule (NUMBERS D)
Output: figs/anatomy/paper/<name>.png. Run: python scripts/anatomy/p10_report_figs.py [function ...] (default: all)
Switch (N30): ANAT_NO_W50=1 also removes the week-50 collection-change steps (anat_common.W50_MECH, NUMBERS A9c) from the
corrected TLS anatomy of steps, causes, stepweeks and stepmap (p25_w50_anatomy.json A9_w50mech), written as fig_<name>_no_w50.png.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, EXCL_W50, W50_SFX, flatten_png  # noqa: E402

R = f'{ROOT}/results/anatomy/paper'
LL = f'{ROOT}/results/critics_repro/lab_labels'
OUT = f'{ROOT}/figs/anatomy/paper'
BLUE, ORANGE, GREEN, YELLOW, GRAY, INK = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#9aa0a6', '#333333'
PID = 'all_equal_K{}_S1_I1_L1_client-asn-day_none_shipped_gnone_mp_s{}'
# IMC '27: figures are drawn at their printed size (one column 3.33 in, two columns 7.0 in) and no text is smaller than 9 pt
COL, FULL, FS = 3.33, 7.0, 9
TLS_DS, QUIC_DS = 'CESNET-TLS-Year22', 'CESNET-QUICEXT-25'   # dataset names in every title, legend and label (author, 14 Nov)
DSN = {'TLS': TLS_DS, 'QUIC': QUIC_DS}
WO = 'w/o artifacts' if EXCL_W50 else 'w/o artifact'   # corrected TLS: without the measurement-artifact steps (+ week 50 if EXCL_W50)
XW = {'TLS': 'week (2022)', 'QUIC': 'week (2024-2025)'}   # x-axis title of weekly panels whose ticks show months only
plt.rcParams.update({'font.size': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS,
                     'axes.titlesize': FS, 'font.family': 'DejaVu Sans', 'axes.edgecolor': '#999999', 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'legend.handlelength': 1.6, 'legend.columnspacing': 1.0})


def J(path):
    return json.load(open(path))


def style(ax, grid='x'):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid, color='#e5e5e5', lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name, rect=None):
    fig.tight_layout(rect=rect)
    fig.savefig(f'{OUT}/{name}', dpi=300)
    flatten_png(f'{OUT}/{name}')
    plt.close(fig)


def pct_axis(ax, axis='x'):
    from matplotlib.ticker import PercentFormatter
    (ax.xaxis if axis == 'x' else ax.yaxis).set_major_formatter(PercentFormatter(1.0, decimals=0))


def steps():
    p1, p9 = J(f'{R}/p1_side_by_side.json'), J(f'{R}/p9_robustness.json')
    if EXCL_W50:
        p1['TLS_wo_cluster'] = J(f'{R}/p25_w50_anatomy.json')['p1']['A9_w50mech']
    rows = [(TLS_DS, p1['TLS']['gated']), (f'{TLS_DS}\n{WO}', p1['TLS_wo_cluster']['gated']), (QUIC_DS, p1['QUIC']['gated']),
            (f'{TLS_DS}\nFS-Net', p9['FS-w16']['gated']), (f'{TLS_DS}\nweek-1 model', p9['MM-w1 no break']['gated'])] \
        + ([(f'{QUIC_DS}\nW33 model', p9['QUIC-W33']['gated'])] if 'QUIC-W33' in p9 else []) \
        + ([(f'{QUIC_DS}\nfirst-trained', p9['QUIC-W41-first']['gated'])] if 'QUIC-W41-first' in p9 else [])
    fig, ax = plt.subplots(figsize=(COL, 0.8 + 0.42 * len(rows)))
    y = np.arange(len(rows))[::-1]
    obs = [r['stats']['step_fraction'] for _, r in rows]
    lo = [r['stats']['step_fraction'] - r['ci_cluster']['step_fraction_ci95'][0] for _, r in rows]
    hi = [r['ci_cluster']['step_fraction_ci95'][1] - r['stats']['step_fraction'] for _, r in rows]
    ax.barh(y + 0.19, obs, 0.36, color=BLUE, xerr=[lo, hi], error_kw=dict(lw=0.8, ecolor=INK, capsize=0), label='observed')
    ax.barh(y - 0.19, [r['null']['null_mean'] for _, r in rows], 0.36, color='#d8dadd', edgecolor=GRAY, hatch='////', lw=0.5,
            label='weeks shuffled')
    ax.set_yticks(y, [n for n, _ in rows])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    pct_axis(ax)
    ax.set_xlabel('degraded apps that step (95% CI)')
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=2, frameon=False, borderaxespad=0.2)
    style(ax)
    save(fig, f'fig_steps{W50_SFX}.png', rect=(0, 0, 1, 1 - 0.32 / (0.8 + 0.42 * len(rows))))


def causes():
    p2 = J(f'{R}/p2_taxonomy.json')
    if EXCL_W50:
        p2['TLS_wo_22Jun'] = J(f'{R}/p25_w50_anatomy.json')['p2']['A9_w50mech']
    groups = [('same client & network', ['server'], BLUE, ''), ('collateral', ['collateral'], ORANGE, '////'),
              ('client / server moved', ['client', 'endpoint', 'mixed'], YELLOW, '....'),
              ('unexplained', ['unexplained', 'insufficient'], GRAY, 'xxx')]
    cols = [('TLS', TLS_DS), ('TLS_wo_22Jun', f'{TLS_DS}\n{WO}'), ('QUIC', QUIC_DS)]
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for i, (k, lab) in enumerate(cols[::-1]):
        left = 0.0
        for name, cl, c, h in groups:
            v = sum(p2[k]['classes'][x]['mass_share'] for x in cl)
            ax.barh(i, v, 0.62, left=left, color=c, edgecolor='white', hatch=h, lw=1, label=name if i == 0 else None)
            if v >= 0.15:
                ax.text(left + v / 2, i, f'{100 * v:.0f}%', ha='center', va='center', fontsize=FS, color=INK,
                        bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9))
            left += v
    ax.set_yticks(range(len(cols)), [lab for _, lab in cols[::-1]])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    pct_axis(ax)
    ax.set_xlabel('share of the F1 lost in steps')
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=2, frameon=False, borderaxespad=0.2, handlelength=1.1, handletextpad=0.4,
               columnspacing=0.7)
    style(ax)
    save(fig, f'fig_causes{W50_SFX}.png', rect=(0, 0, 1, 0.74))


def adaptation():
    """Mean F1 change on apps that never changed (95% CI); the axis is cut at -0.3, values beyond are written at the edge.
    QUIC: against the converged source (quic_data.SRC_RUN); DANN = the same 10 extra epochs plus the adversarial loss."""
    t, q = J(f'{R}/a1_tls_v2.json'), J(f'{R}/p5_a1_quic.json')
    short = {}
    rows = []
    for name, m in t['MM-w16']['methods'].items():
        if 'REF ONLY' not in name:
            n = name.split(' (')[0].replace(' last epoch', '')
            rows.append((short.get(n, n), m['fq']['stable'], 'TLS'))
    q15 = J(f'{R}/p15_quic_neverchanged.json')['rows']['pool']      # QUIC: all 8 methods on the same pool rows (p15)
    qn = {'adabn': 'AdaBN', 'tent': 'TENT', 'cotta': 'CoTTA', 'selftrain': 'Self-training', 'unialign': 'UniAlign',
          'droidevolver': 'DroidEvolver++', 'proteus': 'Proteus', 'dann': 'DANN'}
    rows += [(qn[k], dict(mean_dF1=q15[k]['fq']['never_changed_mean_dF1'], ci95=q15[k]['fq']['never_changed_ci95']), 'QUIC') for k in qn]
    col, mk, lo_x = {'TLS': BLUE, 'QUIC': ORANGE}, {'TLS': 'o', 'QUIC': '^'}, -0.3
    fig, ax = plt.subplots(figsize=(COL, 4.6))
    n_tls = sum(r[2] == 'TLS' for r in rows)
    y = np.arange(len(rows) + 2)[::-1]                    # one header row above each dataset's methods
    hdr = (y[0], y[n_tls + 1])
    y = np.concatenate([y[1:n_tls + 1], y[n_tls + 2:]])
    for yi, (name, s, tag) in zip(y, rows):
        a, b = max(s['ci95'][0], lo_x), s['ci95'][1]
        ax.plot([a, b], [yi, yi], color=col[tag], lw=1.2)
        m = s['mean_dF1']
        if m < lo_x:
            ax.plot(lo_x, yi, '<', color=col[tag], ms=5)
            ax.text(lo_x + 0.015, yi, f'{m:.2f}', va='center', fontsize=FS, color=INK)
        else:
            ax.plot(m, yi, mk[tag], color=col[tag], ms=5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axhline(y[n_tls - 1] - 0.5, color=GRAY, lw=0.6, ls=':')
    for lab, yy in zip(('TLS', 'QUIC'), hdr):
        ax.text(lo_x + 0.006, yy, DSN[lab], ha='left', va='center', fontsize=FS, color=INK, fontweight='bold')
    ax.set_ylim(-0.6, hdr[0] + 0.6)
    ax.set_xlim(lo_x, 0.05)
    ax.set_xticks([-0.3, -0.2, -0.1, 0])
    ax.set_xlabel('F1 change, unchanged apps')
    style(ax)
    save(fig, 'fig_adaptation.png')


def labelfree_dann_fq():
    """Label-free DANN (last-epoch checkpoint) FQ on the repair heads' eval rows (the standard rows of each FQ week)."""
    sys.path.insert(0, f'{ROOT}/scripts/analysis')
    import lab_labels_grid as G
    import joint_repair_allflagged as jr
    f = []
    for w in G.FQ_WEEKS:
        z = np.load(f'{ROOT}/results/inference_repro/dann_fwd_w16_lastepoch_diagonal/WEEK-2022-{w}.npz')
        ev = G.eidx_dense(w)
        f.append(jr.macro_f1_all(z['true_labels'][ev], z['pred_labels'][ev], np.arange(180)))
    return float(np.mean(f))


REFS = (('every flow labeled', INK, '-'), ('unsupervised (DANN)', GRAY, ':'), ('no update', INK, '--'))  # reference lines, both panels
# The solid top line is a different reference in each panel (N10 c7, N24): CESNET-TLS-Year22 = weekly retraining with every flow of
# the week labeled (not lab labels, millions a week, off this axis); CESNET-QUICEXT-25 = fine-tuning on every flow of the recording
# pool, i.e. the rightmost fine-tuning point itself. So it is named inside each panel (top_label) and left out of the shared legend.


def ref_lines(ax, vals, right=3.5e5, top_label=None):
    """Reference lines (styles in REFS) with their value tagged at the right edge, above the line (below for the lowest);
    top_label names the solid top line inside the panel, at the left edge below the line."""
    lo = min(vals)
    for (lab, c, ls), v in zip(REFS, vals):
        ax.axhline(v, color=c, lw=0.9, ls=ls, zorder=1)
        ax.text(right, v + (-0.005 if v == lo else 0.005), f'{v:.3f}', fontsize=FS, color=INK, ha='right', va='top' if v == lo else 'bottom')
    if top_label:
        ax.text(115, vals[0] - 0.007, top_label, fontsize=FS, color=INK, ha='left', va='top', linespacing=1.1)


def repair():
    """MEDIC repair heads vs lab labels per week, TLS (left) and QUIC (right) on one y-scale, between the no-label baselines and
    a solid top reference named inside each panel (TLS: weekly retraining with every flow of the week labeled, not lab labels;
    QUIC: fine-tuning on every flow of the recording pool = the rightmost fine-tune point)."""
    anc = J(f'{LL}/corrected_anchor.json')
    static, retrain = anc['static_eval_rows'], anc['corrected_eval_rows']
    dann = labelfree_dann_fq()
    heads = [('last layer', 'points_dense_gpu/{}.json', (1, 2, 3, 5, 10, 25, 50, 100, 250, 1000, 1000000), BLUE, 'o', '-'),
             ('fine-tune', 'points_net/ft_ep16__{}.json', (5, 25, 100, 1000), ORANGE, 's', '--'),
             ('from scratch', 'points_net/scratch__{}.json', (5, 25, 100, 1000, 1000000), GREEN, '^', '-.')]
    gap = lambda v: 100 * (v - static) / (retrain - static)  # noqa: E731
    fig, (ax, axq) = plt.subplots(1, 2, figsize=(FULL, 2.9), sharey=True)
    gaps = []
    for name, pat, Ks, c, mk, ls in heads:
        xs, ys = [], []
        for K in Ks:
            v = [J(f'{LL}/' + pat.format(PID.format(K, s))) for s in range(3)]
            xs.append(np.mean([x['labels_per_week'] for x in v]))
            ys.append(np.mean([x['fq_by_prior']['w16_frozen'] for x in v]))
        ax.plot(xs, ys, marker=mk, ls=ls, color=c, lw=1.4, ms=4, label=name, zorder=3)
        gaps.append(f"{name} {gap(max(ys)):.0f}%")
    s4 = [J(f'{LL}/points_net/scratch__' + PID.replace('_S1_', '_S4_').format(K, s) + '.json') for K in (1000, 1000000) for s in range(3)]
    xs4 = [np.mean([x['labels_per_week'] for x in s4[i:i + 3]]) for i in (0, 3)]
    ys4 = [np.mean([x['fq_by_prior']['w16_frozen'] for x in s4[i:i + 3]]) for i in (0, 3)]
    ax.plot(xs4, ys4, '^', mfc='white', mec=GREEN, mew=1.3, ms=6, ls='none', label='from scratch, 4 sessions per app', zorder=4)
    gaps.append(f'scratch, 4 sessions/app {gap(max(ys4)):.0f}%')
    ref_lines(ax, (retrain, dann, static), top_label='weekly retraining,\nevery flow labeled')
    print('fig_repair: label-free DANN %.4f; best gap closed (vs weekly retrain on all flows %.4f): %s' % (dann, retrain, '; '.join(gaps)))
    ax.set_ylabel('macro-F1, last 12 weeks')
    ax.set_title(TLS_DS, fontsize=FS, loc='left')
    quic_repair(axq)
    for a in (ax, axq):
        a.set_xscale('log')
        a.set_xlim(100, 4e5)
        a.set_xlabel('lab labels per week')
        style(a, 'y')
    h, lab = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], color=c, lw=0.9, ls=ls) for _, c, ls in REFS[1:]]   # solid top line: named in each panel
    lab += [r[0] for r in REFS[1:]]
    ymin = min(np.min(l.get_ydata()) for a in (ax, axq) for l in a.get_lines() if len(l.get_xdata()) > 0)
    ax.set_ylim(min(0.5, np.floor(ymin * 20) / 20), 0.95)        # lower edge drops below 0.5 only if a point would be hidden
    fig.legend(h, lab, loc='upper center', ncol=3, frameon=False, fontsize=FS, columnspacing=1.2)
    save(fig, 'fig_repair.png', rect=(0, 0, 1, 0.85))


def quic_repair(ax):
    """QUIC panel of fig_repair: R4 heads (b1_repair outputs, from quic_data.SRC_RUN), frozen source prior with uniform pi_s for the
    class-balanced heads; no update and DANN on the same pool rows (quic_pool_scores); points not on disk yet are skipped."""
    Q = f'{ROOT}/results/anatomy/quic/repair'
    heads = [('last layer', 'refit_K{}_S1_seed{}_v2.json', (5, 25, 100, 1000000), (0, 1, 2), BLUE, 'o', '-'),
             ('fine-tune', 'ft_K{}_S1_seed{}.json', (25, 100, 1000000), (0, 1, 2), ORANGE, 's', '--'),
             ('from scratch', 'scratch_K{}_S1_seed{}_lr1e-3.json', (5, 25, 100, 1000000), (0, 1, 2), GREEN, '^', '-.')]
    for name, pat, Ks, seeds, c, mk, ls in heads:
        xs, ys = [], []
        for K in Ks:
            v = [J(f'{Q}/' + pat.format(K, s)) for s in seeds if os.path.exists(f'{Q}/' + pat.format(K, s))]
            v = [x for x in v if x.get('fq_by_prior')]
            if v:
                xs.append(np.mean([x['labels_per_week'] for x in v]))
                ys.append(np.mean([x['fq_by_prior']['src_frozen_unif_s'] for x in v]))
        ax.plot(xs, ys, marker=mk, ls=ls, color=c, lw=1.4, ms=4, zorder=3)
        print('quic', name, [(round(a), round(b, 3)) for a, b in zip(xs, ys)])
    qs, _, fqw = quic_pool_scores()                        # no update / DANN on the same pool rows (quic_data.SRC_RUN)
    top = float(np.mean([J(f'{Q}/ft_K1000000_S1_seed{s}.json')['fq_by_prior']['src_frozen_unif_s'] for s in range(3)]))  # 3 seeds
    ref_lines(ax, (top, float(np.mean([qs['DANN'][w] for w in fqw])),                # = the rightmost fine-tune point; no QUIC retraining anchor beats it (R4)
                   float(np.mean([qs['static (no update)'][w] for w in fqw]))), top_label='fine-tuning,\nevery pool flow labeled')
    ax.set_title(QUIC_DS, fontsize=FS, loc='left')


def prior():
    """Refit heads only: the network rows were scored with the shipped (clipped) BBSE, not comparable (NUMBERS R5)."""
    r = J(f'{R}/p7_bbse_heldout.json')
    rows = []
    for key, lab, s in (('tls_K5', f'{TLS_DS}\n900 labels/week', ''), ('tls_K100', f'{TLS_DS}\n17k labels/week', ''),
                        ('tls_K1000', f'{TLS_DS}\n100k labels/week', ''), ('quic_K5', f'{QUIC_DS}\n250 labels/week', '_unif_s'),
                        ('quic_K1000000', f'{QUIC_DS}\n77k labels/week', '_unif_s')):
        f = r.get(key, {}).get('fq', {})
        if 'bbse_fixed' + s in f:
            rows.append((lab, f['none'], f['frozen' + s], f['bbse_fixed' + s], f['oracle' + s]))
    fig, ax = plt.subplots(figsize=(COL, 3.4))
    y = np.arange(len(rows))[::-1]
    for yi, (_, no, fr, bb, orc) in zip(y, rows):
        ax.plot([no, orc], [yi, yi], color='#dddddd', lw=1)
    ax.plot([x[1] for x in rows], y, 'x', color=GRAY, ms=6, label='none')
    ax.plot([x[3] for x in rows], y, 's', color=ORANGE, ms=5, label='estimated (BBSE)')
    ax.plot([x[2] for x in rows], y, 'o', color=BLUE, ms=5, label='training week')
    ax.plot([x[4] for x in rows], y, '|', color=INK, ms=10, mew=1.5, label='true (oracle)')
    ax.set_yticks(y, [x[0] for x in rows])
    ax.set_xlabel('macro-F1, last 12 weeks')
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=2, frameon=False, borderaxespad=0.2, title='application-mix correction',
               title_fontsize=FS)
    style(ax)
    save(fig, 'fig_prior.png', rect=(0, 0, 1, 0.8))


def decomp():
    """Macro-F1 change from the source week, TLS (week 16) and QUIC (2024-W41); each curve minus the source week scored on the
    same classes (p11). Accuracy and volume-weighted F1 are in the JSON / NUMBERS A8."""
    import datetime as dt
    import matplotlib.dates as mdates
    r = J(f'{R}/p11_decomp.json')
    iso = lambda w: dt.date.fromisocalendar(*(int(x) for x in w.split('-W')), 1) if isinstance(w, str) else dt.date.fromisocalendar(2022, w, 1)  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.5), sharey=True)
    for ax, key, title in zip(axs, ('w16', 'quic'), (TLS_DS, QUIC_DS)):
        d, m = r[key], 'macro_f1'
        c, x = d['curves'], [iso(w) for w in d['weeks']]
        ref, ref_c, ref_a = d['reference'][m], np.array(c['ref_same_cls'][m]), np.array(c['ref_amp_cls'][m])
        for y, name, col, ls, mk in ((np.array(c['real'][m]) - ref, 'observed', INK, '-', 'o'),
                                     (np.array(c['feature_only'][m]) - ref_c, 'feature drift only', BLUE, '--', 's'),
                                     (np.array(c['mix_only'][m]) - ref_c, 'label-distribution drift only', GREEN, '-.', '^'),
                                     (np.array(c['mix_amplified'][m]) - ref_a, 'label-distribution drift x10$^4$', ORANGE, ':', 'v')):
            ax.plot(x, y, color=col, ls=ls, marker=mk, markevery=5, ms=3.5, lw=1.3, label=name)
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.set_title(title, fontsize=FS, loc='left')
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.set_xlabel('week')
        style(ax, 'y')
    axs[0].set_ylabel('macro-F1 change\nvs training week')
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=4, frameon=False, fontsize=FS)
    save(fig, 'fig_decomp.png', rect=(0, 0, 1, 0.88))


def iso(w):
    import datetime as dt
    return dt.date.fromisocalendar(*(int(x) for x in w.split('-W')), 1) if isinstance(w, str) else dt.date.fromisocalendar(2022, int(w), 1)


def month_axis(ax, months=(1, 4, 7, 10), fmt='%b %Y'):
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def quic_series():
    """QUIC source 2024-W41: weeks, forward weeks (outages excluded), counts, classes (b1_anatomy panel)."""
    import b1_anatomy as B
    weeks, C, classes = B.panel(B.Q.SRC_RUN)
    return weeks, [w for w in weeks if w > '2024-W41' and w not in B.EXCL], C, classes


def macro_present(c):
    """Macro-F1 over the apps present that week (Ntrue > 0)."""
    from anat_common import f1_from_counts
    return float(np.mean(f1_from_counts(c)[0][c[3] > 0]))


def examples():
    """Per-app F1 over the year with the two fits the step rule compares (step: piecewise constant; ramp: straight line, BIC):
    two step apps and one ramp app per dataset."""
    from anat_common import fit_all
    from a3_anatomy_robustness import from_cache
    import b1_anatomy as B
    lm = J('/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json')
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    tls = (fit_all(W, F1, N, ref), W, F1, N, lambda w: iso(int(w)))
    weeks, fwd, C, classes = quic_series()
    idx = {w: i for i, w in enumerate(weeks)}
    Wq = np.array([idx[w] for w in fwd], float)
    F1q, Nq = np.stack([B.f1(C[idx[w]]) for w in fwd]), np.stack([C[idx[w]][3] for w in fwd])
    refq = np.where(C[idx['2024-W41']][3] > 0, B.f1(C[idx['2024-W41']]), np.nan)
    quic = (fit_all(Wq, F1q, Nq, refq), Wq, F1q, Nq, lambda w: iso(weeks[int(w)]))
    panels = [('TLS', tls, lm[a], a) for a in ('docker-registry', 'firefox-settings', 'avast')] + \
             [('QUIC', quic, classes.index(a), a) for a in ('google-calendar', 'google-hangouts', 'google-recaptcha')]
    fig, axs = plt.subplots(2, 3, figsize=(FULL, 4.4), sharey=True)
    for ax, (ds, (fits, Wx, F, Nx, dt), c, name) in zip(axs.flat, panels):
        r = fits[c]
        m = (Nx[:, c] >= 30) & np.isfinite(F[:, c])
        x, y = Wx[m], F[m, c]
        d = [dt(v) for v in x]
        ax.plot(d, y, 'o', color=INK, ms=2.8, label='weekly F1')
        pre = x < r['step_week']
        ax.plot(d, np.where(pre, r['step_pre'], r['step_post']), color=ORANGE, lw=1.6, drawstyle='steps-pre', label='step fit')
        ax.plot(d, np.polyval(np.polyfit(x, y, 1), x), color=BLUE, lw=1.3, ls='--', label='ramp fit')
        ax.set_title(f"{DSN[ds]}\n{name} ({'step' if r['step_wins'] else 'ramp'})", fontsize=FS, loc='left')
        ax.set_ylim(-0.05, 1.05)
        month_axis(ax, (5, 9) if ds == 'TLS' else (11, 3), '%b')
        ax.set_xlabel(XW[ds], labelpad=1)
        style(ax, 'y')
    for a in axs[:, 0]:
        a.set_ylabel('F1')
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=3, frameon=False, fontsize=FS)
    save(fig, 'fig_examples.png', rect=(0, 0, 1, 0.94))


def stepmap():
    """Every degraded app (drop > 0.15) as a row, sorted by its step week; color = F1 lost vs the training week. Step apps
    (paper rule) carry a dot at the step week. TLS without the 22 June artifact steps (A9), QUIC 2024-W41."""
    from matplotlib.colors import LinearSegmentedColormap
    from anat_common import fit_all, gate_steps, exposed_apps, w50_steps
    from a3_anatomy_robustness import from_cache
    import b1_anatomy as B
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    ft = fit_all(W, F1, N, ref)
    ex = exposed_apps()
    ft = {c: r for c, r in ft.items() if not (c in ex and r['step_wins'] and r['step_week'] in (25, 26) and r['drop'] > 0.15
                                               and r['step_pre'] - r['step_post'] >= 0.10)}
    if EXCL_W50:
        w50 = {c for c in w50_steps(ft) if ft[c]['step_pre'] - ft[c]['step_post'] >= 0.10}
        ft = {c: r for c, r in ft.items() if c not in w50}
    chk = J(f'{R}/p25_w50_anatomy.json')['p1']['A9_w50mech'] if EXCL_W50 else J(f'{R}/p1_side_by_side.json')['TLS_wo_cluster']
    g = gate_steps({c: r for c, r in ft.items() if r['drop'] > 0.15})
    assert (len(ft), len(g), sum(r['step_wins'] for r in g.values())) == tuple(chk['gated']['stats'][k] for k in ('n_eligible', 'n_degraded', 'n_step'))
    weeks, fwd, C, classes = quic_series()
    idx = {w: i for i, w in enumerate(weeks)}
    Wq = np.array([idx[w] for w in fwd], float)
    F1q, Nq = np.stack([B.f1(C[idx[w]]) for w in fwd]), np.stack([C[idx[w]][3] for w in fwd])
    refq = np.where(C[idx['2024-W41']][3] > 0, B.f1(C[idx['2024-W41']]), np.nan)
    fq = fit_all(Wq, F1q, Nq, refq)
    cmap = LinearSegmentedColormap.from_list('loss', ['#f7f7f7', '#f4c09a', '#eb6834', '#8a2a0a'])
    cmap.set_bad('white')
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 3.4), gridspec_kw=dict(width_ratios=(36, 30)))
    for ax, (fits, Wx, F, Nx, lab, title) in zip(axs, ((ft, W, F1, N, lambda w: iso(int(w)), TLS_DS),
                                                       (fq, Wq, F1q, Nq, lambda w: iso(weeks[int(w)]), QUIC_DS))):
        deg = {c: r for c, r in fits.items() if r['drop'] > 0.15}
        st = {c for c, r in gate_steps(deg).items() if r['step_wins']}
        order = sorted(deg, key=lambda c: (c not in st, deg[c]['step_week'] if c in st else 0, -deg[c]['drop']))
        M = np.array([[deg[c]['ref'] - F[i, c] if Nx[i, c] >= 30 else np.nan for i in range(len(Wx))] for c in order])
        M = np.ma.masked_invalid(np.clip(M, 0, 1))
        x = np.arange(len(Wx))
        im = ax.imshow(M, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
        for k, c in enumerate(order):
            if c in st:
                ax.plot(list(Wx).index(deg[c]['step_week']) - 0.5, k, 'o', color=INK, ms=1.8)
        nst = sum(c in st for c in order)
        ax.axhline(nst - 0.5, color=INK, lw=0.8)
        ax.text(0, nst - 1, f'{nst} step apps', ha='left', va='bottom', fontsize=FS, color=INK)
        ax.text(0, len(order) - 1.5, f'{len(order) - nst} other', ha='left', va='bottom', fontsize=FS, color=INK)
        tk = [i for i in x if lab(Wx[i]).day <= 7 and lab(Wx[i]).month in ((5, 7, 9, 11) if title == TLS_DS else (11, 1, 3, 5))]
        ax.set_xticks(tk)
        ax.set_xticklabels([lab(Wx[i]).strftime('%b') for i in tk])
        ax.set_xlabel(XW['TLS' if title == TLS_DS else 'QUIC'])
        ax.set_yticks([])
        ax.set_ylabel(f'degraded apps ({len(order)}), by step week')
        ax.set_title(title, fontsize=FS, loc='left')
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label('F1 lost vs training week')
    cb.outline.set_visible(False)
    fig.savefig(f'{OUT}/fig_stepmap{W50_SFX}.png', dpi=300, bbox_inches='tight')
    flatten_png(f'{OUT}/fig_stepmap{W50_SFX}.png')
    plt.close(fig)


def cases():
    """Two TLS cases side by side (p20_case_splits.json): weekly F1 of firefox-settings on flows to AS16509 (its training-week
    server network) vs other networks, and of docker-registry on flows whose first server packet is large (>= 1,000 B) vs small.
    A week is drawn for a subset with >= 30 of the app's flows. Bottom row: docker-registry's median size of its k-th client and
    k-th server packet (c1 case JSON), before vs after its step."""
    r = J(f'{R}/p20_case_splits.json')
    fig, grid = plt.subplots(2, 2, figsize=(COL, 3.7), gridspec_kw=dict(height_ratios=(1, 0.9)))
    axs = grid[0]
    spec = (('firefox', 'firefox-settings', (('AS16509', 'to AS16509'), ('other', 'to others'))),
            ('docker', 'docker-registry', (('large_first_server_packet', 'profile 1'),
                                           ('small_first_server_packet', 'profile 2'))))
    for ax, (key, app, subs) in zip(axs, spec):
        wk = sorted(r[key])
        d = [iso(w) for w in wk]
        allw = J(f'{ROOT}/results/anatomy/cases/tls_{app}.json')['weekly']      # the app's F1 on all its flows
        ax.plot([iso(x['week']) for x in allw], [x['F1'] if x['Ntrue'] >= 30 and x['F1'] is not None else np.nan for x in allw],
                color=INK, lw=1.0, label='_all', zorder=5)
        for (sk, lab), col, ls, mk in zip(subs, (BLUE, ORANGE), ('-', '--'), ('o', 's')):
            c = [r[key][w][sk] for w in wk]
            ax.plot(d, [x['F1'] if x['n_true'] >= 30 and x['F1'] is not None else np.nan for x in c], color=col, ls=ls, lw=1.3,
                    marker=mk, ms=2, label=lab)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(app, fontsize=FS, loc='left')
        month_axis(ax, (5, 9), '%b')
        ax.set_xlabel('2022')
        ax.legend(frameon=False, loc='center left', bbox_to_anchor=(0.0 if key == 'firefox' else 0.3, 0.55), handlelength=1.0,
                  handletextpad=0.4, borderaxespad=0.1, fontsize=FS - 1, labelspacing=0.2)
        style(ax, 'y')
    axs[0].set_ylabel('weekly F1')
    axs[1].tick_params(labelleft=False)
    bp = J(f'{ROOT}/results/anatomy/cases/tls_docker-registry.json')['inputs']['by_position_first12']
    for ax, (key, who) in zip(grid[1], (('median_kth_client_size', 'client'), ('median_kth_server_size', 'server'))):
        k = np.arange(1, len(bp['pre'][key]) + 1)
        for per, col, ls, mk, lab in (('pre', BLUE, '-', 'o', 'before the step'), ('post', ORANGE, '--', 's', 'after the step')):
            ax.plot(k, [np.nan if v is None else v for v in bp[per][key]], color=col, ls=ls, lw=1.2, marker=mk, ms=2.4, label=lab)
        ax.set_xlim(0.6, len(k) + 0.4)
        ax.set_ylim(0, 1600)
        ax.set_xticks([1, 4, 8])
        ax.set_xlabel(f'k-th {who} packet')
        ax.set_title(f'docker-registry, {who}', fontsize=FS - 1, loc='left')
        style(ax, 'y')
    grid[1][0].set_ylabel('median size (B)')
    grid[1][1].tick_params(labelleft=False)
    h, lab = grid[1][0].get_legend_handles_labels()
    h, lab = [plt.Line2D([], [], color=INK, lw=1.0)] + h, ['all flows'] + [x.replace(' the step', '') for x in lab]
    fig.legend(h, lab, loc='lower center', ncol=3, frameon=False, fontsize=FS - 1, handlelength=1.4, columnspacing=1.0,
               bbox_to_anchor=(0.5, 0))
    save(fig, 'fig_cases.png', rect=(0, 0.05, 1, 1))


def google_weekly():
    """17 Feb 2025 over the QUIC year (p13): recall of the Google apps that stepped in 2025-W08 on full vs resumed handshakes, and
    the mean number of leading full-size (>= 1,000 B) server datagrams (Google full / resumed, Cloudflare full). With the converged
    source the stepped set includes youtube / dns-doh, whose bigger flights hide the change in the median server bytes; the mean
    datagram count shows it (and an earlier rise from late December that did not hurt recall)."""
    import datetime as dt
    r = J(f'{R}/p13_google_weekly.json')
    import b1_anatomy as B
    ws = [w for w in sorted(r['weeks']) if w not in B.EXCL]
    d = [iso(w) for w in ws]
    g = lambda grp, k: [r['weeks'][w][grp][k] for w in ws]  # noqa: E731
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL, 3.9), sharex=True)
    ax.plot(d, g('google_full_jumpers', 'recall'), color=BLUE, lw=1.4, marker='o', ms=2.2, label='Google, full handshake')   # colors as fig_feb17_hourly (p8)
    ax.plot(d, g('google_resumed_jumpers', 'recall'), color=GREEN, lw=1.4, ls='--', marker='s', ms=2.2, label='Google, resumed')
    ax.set_ylabel('recall')
    ax.set_ylim(0, 1)
    ax.set_title(f"Weekly recall of {len(r['jumper_apps'])} Google applications", fontsize=FS, loc='left')
    bx.plot(d, g('google_full_jumpers', 'lead_fullsize_mean'), color=BLUE, lw=1.4, marker='o', ms=2.2)
    bx.plot(d, g('google_resumed_jumpers', 'lead_fullsize_mean'), color=GREEN, lw=1.4, ls='--', marker='s', ms=2.2)
    bx.plot(d, g('cloudflare_full', 'lead_fullsize_mean'), color=ORANGE, lw=1.4, ls=':', marker='^', ms=2.2, label='Cloudflare, full handshake')
    bx.set_ylabel('mean per flow')
    bx.set_title('Max-size datagrams sent by the server', fontsize=FS, loc='left')
    bx.set_ylim(0, 6.5)
    for a in (ax, bx):
        a.axvline(dt.date(2025, 2, 17), color=GRAY, lw=0.8, ls=':')
        style(a, 'y')
    month_axis(bx, (11, 1, 3, 5), '%b')
    bx.set_xlabel(XW['QUIC'])
    h = ax.get_legend_handles_labels()
    h2 = bx.get_legend_handles_labels()
    fig.legend(h[0] + h2[0][-1:], h[1] + h2[1][-1:], loc='lower center', ncol=1, frameon=False, fontsize=FS - 1, handlelength=1.6,
               labelspacing=0.2, columnspacing=0.8, borderaxespad=0.1)          # below the figure: inside, it covered the drop
    save(fig, 'fig_google_weekly.png', rect=(0, 0.15, 1, 1))


def google_restore():
    """Google full handshakes after the 2025-W08 step (p18 interventions, source_final): recall of the post-step flows when one
    part of each flow's input is set back to its value in a matched flow (same app, hostname and client fingerprint where
    possible) from the training week (filled) or from the two weeks before the step (hollow). Dashed: recall before the step."""
    r = J(f'{R}/p18_google_input.json')['interventions']
    tr, pre = r['gfull/POST<-TRAIN'], r['gfull/POST<-PRE']
    rows = (('NONE', 'none'), ('FLOWSTATS', 'flow statistics'), ('COUNT', 'one full datagram'), ('AFTER', 'later packets'),
            ('TAIL', 'last datagram size'), ('FLIGHT', 'server handshake'), ('ALL', 'all inputs'))
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    y = np.arange(len(rows))[::-1]
    before = r['gfull/PRE<-TRAIN']['NONE']
    ax.axvline(before, color=GRAY, lw=0.9, ls='--', zorder=1)
    for yy, (k, _) in zip(y, rows):
        ax.plot([min(tr[k], pre[k]), max(tr[k], pre[k])], [yy, yy], color='#cccccc', lw=1, zorder=2)
    ax.scatter([tr[k] for k, _ in rows], y, color=ORANGE, s=20, zorder=3, label='values from the training week')
    ax.scatter([pre[k] for k, _ in rows], y, facecolor='white', edgecolor=BLUE, s=20, lw=1.1, zorder=4,
               label='values from the weeks before the step')
    ax.plot([], [], color=GRAY, lw=0.9, ls='--', label='recall before the step')
    ax.set_yticks(y, [t for _, t in rows])
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel('recall after the step')
    ax.set_ylabel('input part set back')
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=1, frameon=False, fontsize=FS - 1, handletextpad=0.3, labelspacing=0.15,
               borderaxespad=0.1)
    style(ax, 'x')
    save(fig, 'fig_google_restore.png', rect=(0, 0, 1, 0.78))


def quic_pool_scores():
    """Per-week macro-F1 (all 50 apps, absent app = 0) on the repair-pool rows (fixed 1/10 sample of each week's real test split)
    for the QUIC source (quic_data.SRC_RUN) and every label-free method, read from p14_quic_uda.json (one evaluation for every QUIC
    model-level number, as R4 and fig_repair). Returns ({'static (no update)' | 'DANN' | p14 key: {week: F1}}, weeks, last-12 weeks)."""
    r = J(f'{R}/p14_quic_uda.json')
    out = {k: m['per_week'] for k, m in r['methods'].items()}
    out['static (no update)'], out['DANN'] = out['static'], out['dann']
    return out, r['forward_weeks'], J(f'{ROOT}/results/anatomy/quic/fq_weeks.json')


def maintenance():
    """Weekly macro-F1 of the frozen model and of every unsupervised adaptation method, scored as the repair figure: the real test
    split's evaluation rows (a fixed 10% sample, lab_labels_grid.eidx_dense), macro over all apps (an absent app scores 0).
    TLS: week-16 source, a1_tls_v2 method dirs (DroidEvolver++ predicts exactly these rows); weekly retraining = the corrected
    anchor (checkpoint chosen on a 5% split of the training week), which exists for weeks 41-52 only. QUIC: AdaBN / TENT over the
    year, DANN on the final quarter (b6)."""
    sys.path.insert(0, f'{ROOT}/scripts/analysis')
    import lab_labels_grid as G
    from anat_common import counts_from_labels, f1_from_counts
    a1 = J(f'{R}/a1_tls_v2.json')['MM-w16']
    fwd = list(range(17, 53))
    cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#8e5bd0', '#d6559b', '#18a3b8', '#a0603a']
    rows = [('static (no update)', a1['static'], INK, '-', 2.0)]
    for k, (name, key) in enumerate((('AdaBN', 'AdaBN (bs256)'), ('TENT', 'TENT (bs64)'), ('CoTTA', 'CoTTA (bs64)'), ('Self-training', 'Self-training'),
                                     ('UniAlign', 'UniAlign'), ('DroidEvolver++', 'DroidEvolver++'), ('Proteus', 'Proteus (35/36 wk; wk 17 diverged)'),
                                     ('DANN', 'DANN last epoch (label-free, Agent-1 P1)'))):
        rows.append((name, a1['methods'][key]['dir'], cols[k], '-', 1.1))
    cp = f'{ROOT}/results/anatomy/cache/maintenance_tls_evalrows.json'
    cache = J(cp) if os.path.exists(cp) else {}
    fig, (ax, axq) = plt.subplots(1, 2, figsize=(FULL, 3.4), sharey=True, gridspec_kw=dict(width_ratios=(36, 30)))
    fq = {}
    for name, d, c, ls, lw in rows:
        if name not in cache:
            cache[name] = {}
            for w in fwd:
                f = f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz'
                if os.path.exists(f):
                    z = np.load(f)
                    t, p = z['true_labels'].astype(int), z['pred_labels'].astype(int)
                    ev = G.eidx_dense(w)
                    if len(t) != len(ev):                  # full test rows -> the evaluation rows (DroidEvolver++ has only these)
                        t, p = t[ev], p[ev]
                    cache[name][str(w)] = float(f1_from_counts(counts_from_labels(t, p))[0].mean())
        ws = sorted(int(w) for w in cache[name])
        y = [cache[name][str(w)] for w in ws]
        fq[name] = float(np.mean([v for w, v in zip(ws, y) if w >= 41]))
        ax.plot([iso(w) for w in ws], y, color=c, ls=ls, lw=lw, label=name, zorder=3 if c == INK else 2)
    json.dump(cache, open(cp, 'w'))
    anc = J(f'{LL}/corrected_anchor.json')
    wr = sorted(int(w) for w in anc['per_week'])
    yr = [anc['per_week'][str(w)]['corrected_eval'] for w in wr]
    fq['weekly retraining, all labels'] = float(np.mean(yr))
    ax.plot([iso(w) for w in wr], yr, color=GRAY, ls='--', lw=1.6, label='weekly retraining, all labels')
    print('maintenance TLS final-quarter macro-F1:', {k: round(v, 3) for k, v in fq.items()})
    ax.set_title(TLS_DS, fontsize=FS, loc='left')
    month_axis(ax, (5, 7, 9, 11), '%b')
    ax.set_xlabel(XW['TLS'])
    # QUIC: every method on the repair-pool rows, all-50-app macro (R4), the same evaluation as fig_repair (p14_quic_uda.json;
    # Proteus covers 21 of 30 weeks, gaps left open)
    q = J(f'{R}/p14_quic_uda.json')
    qfwd = q['forward_weeks']
    qfq = {}
    for key, name, c, lw in (('static', 'static (no update)', INK, 2.0), ('adabn', 'AdaBN', cols[0], 1.1), ('tent', 'TENT', cols[1], 1.1),
                             ('cotta', 'CoTTA', cols[2], 1.1), ('selftrain', 'Self-training', cols[3], 1.1), ('unialign', 'UniAlign', cols[4], 1.1),
                             ('droidevolver', 'DroidEvolver++', cols[5], 1.1), ('proteus', 'Proteus', cols[6], 1.1), ('dann', 'DANN', cols[7], 1.1)):
        pw = q['methods'][key]['per_week']
        qfq[name] = q['methods'][key]['last12_mean']
        axq.plot([iso(w) for w in qfwd], [pw.get(w, np.nan) for w in qfwd], color=c, lw=lw, zorder=3 if c == INK else 2)
    for n in [n for n, v in qfq.items() if v < 0.3]:
        axq.annotate(f'{n} falls below 0.3', xy=(iso('2024-W50'), 0.31), fontsize=FS, color=INK, ha='center', va='bottom')
    print('maintenance QUIC last-12 macro-F1:', {k: round(v, 3) for k, v in qfq.items()})
    axq.set_title(QUIC_DS, fontsize=FS, loc='left')
    month_axis(axq, (11, 1, 3, 5), '%b')
    axq.set_xlabel(XW['QUIC'])
    ax.set_ylabel('macro-F1')
    ax.set_ylim(0.3, 1.0)
    for a in (ax, axq):
        style(a, 'y')
    for n in [n for n, v in fq.items() if v < 0.3]:
        ax.annotate(f'{n} falls below 0.3', xy=(iso(36), 0.31), fontsize=FS, color=INK, ha='center', va='bottom')
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=4, frameon=False, fontsize=FS)
    save(fig, 'fig_maintenance.png', rect=(0, 0.2, 1, 1))


def week10():
    """Appendix: the week-10 exporter change seen by the week-1 model (p11 'w1'): observed vs traffic-only vs app-mix-only."""
    d = J(f'{R}/p11_decomp.json')['w1']
    c, w, m = d['curves'], d['weeks'], 'macro_f1'
    ref, ref_c = d['reference'][m], np.array(c['ref_same_cls'][m])
    fig, ax = plt.subplots(figsize=(COL, 2.8))
    for y, name, col, ls, mk in ((np.array(c['real'][m]) - ref, 'observed', INK, '-', 'o'),
                                 (np.array(c['feature_only'][m]) - ref_c, 'feature drift only', BLUE, '--', 's'),
                                 (np.array(c['mix_only'][m]) - ref_c, 'label-distribution drift only', GREEN, '-.', '^')):
        ax.plot(w, y, color=col, ls=ls, marker=mk, markevery=5, ms=3.5, lw=1.3, label=name)
    ax.axvline(10, color=GRAY, lw=0.8, ls=':')
    sy = d['synchrony']['week10']
    ax.text(10.6, -0.02, f"week 10: exporter update\n{100 * sy['share_drop_gt0']:.0f}% of apps lose F1", fontsize=FS, color=INK, va='top')
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xlabel('week of 2022')
    ax.set_ylabel('macro-F1 change\nvs training week')
    ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.77), frameon=False, borderaxespad=0.2, handlelength=1.8,
              labelspacing=0.3)   # free space right of the drop, under the annotation
    style(ax, 'y')
    save(fig, 'fig_week10.png')


def june22():
    """Appendix: the 22 June 2022 export/curation artifact (a11): daily share of flows that fill the 30-packet sequence."""
    import datetime as dt
    import matplotlib.dates as mdates
    r = J(f'{ROOT}/results/anatomy/a11_link_artifact.json')
    x = [dt.date.fromisoformat(d) for d in r['days']]
    fig, ax = plt.subplots(figsize=(FULL, 2.3))
    a, o = np.array(r['daily_share_affected']), np.array(r['daily_share_other'])
    gap = (a == 0) & (o == 0)                                     # days without data in the published files
    a, o = np.where(gap, np.nan, a), np.where(gap, np.nan, o)
    ax.plot(x, 100 * a, color=BLUE, lw=1.2, label=f"apps on the three links ({r['n_affected']})")
    ax.plot(x, 100 * o, color=GRAY, lw=1.2, ls='--', label='other apps')
    for d, lab in (('2022-01-19', '19 Jan'), ('2022-04-11', '11 Apr'), ('2022-05-13', '13 May'), ('2022-06-22', '22 Jun')):
        ax.axvline(dt.date.fromisoformat(d), color=INK, lw=0.6, ls=':')
        ax.text(dt.date.fromisoformat(d), 39.5, ' ' + lab, fontsize=FS, color=INK, va='top')   # above the highest value (34%)
    ax.axvspan(dt.date(2022, 4, 18), dt.date(2022, 4, 24), color='#e8e8e8', lw=0)
    ax.annotate('training week', xy=(dt.date(2022, 4, 21), 17), xytext=(dt.date(2022, 3, 12), 21), fontsize=FS, color=INK,
                ha='center', va='center', arrowprops=dict(arrowstyle='-', color=GRAY, lw=0.8))   # free space, clear of the date lines
    ax.set_ylim(0, 40)
    ax.set_yticks(range(0, 36, 5))
    ax.set_xlabel('day (2022)')
    ax.set_ylabel('flows with 30 packets\nin the sequence (%)')
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.55), frameon=False, fontsize=FS)
    style(ax, 'y')
    save(fig, 'fig_june22.png')


def stepweeks():
    """When steps happen: step apps per changepoint week, TLS (22 June artifact steps of exposed apps hatched) and QUIC (p1)."""
    import datetime as dt
    import matplotlib.dates as mdates
    r = J(f'{R}/p1_side_by_side.json')
    day = lambda w: dt.date.fromisocalendar(int(w[:4]), int(w[-2:]), 1)  # noqa: E731
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 2.9))
    if EXCL_W50:
        r['TLS_wo_cluster'] = J(f'{R}/p25_w50_anatomy.json')['p1']['A9_w50mech']
    allw, clean = r['TLS']['gated']['timing']['step_week_hist'], r['TLS_wo_cluster']['gated']['timing']['step_week_hist']
    ws = sorted(allw)
    x = [day(w) for w in ws]
    c = np.array([clean.get(w, 0) for w in ws])
    a = np.array([allw[w] for w in ws]) - c
    a1.bar(x, c, width=5, color=BLUE, label='step apps')
    k = a > 0
    a1.bar(np.array(x)[k], a[k], width=5, bottom=c[k], color='white', edgecolor=GRAY, hatch='////', lw=0.6, label='measurement artifacts' if EXCL_W50 else '22 June artifact')
    a1.set_xlim(dt.date(2022, 4, 18), dt.date(2023, 1, 2))
    a1.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(5, 7, 9, 11)))
    a1.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    a1.set_title(TLS_DS, loc='left')
    a1.legend(loc='upper right', frameon=False, borderaxespad=0)
    q = r['QUIC']['gated']['timing']['step_week_hist']
    a2.bar([day(w) for w in q], list(q.values()), width=5, color=ORANGE)
    a2.set_xlim(dt.date(2024, 10, 7), dt.date(2025, 6, 2))
    a2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(11, 1, 3, 5)))
    a2.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    a2.set_title(QUIC_DS, loc='left')
    a2.annotate('17 Feb 2025', xy=(day('2025-W08'), 14), xytext=(dt.date(2025, 3, 20), 12), fontsize=FS, color=INK,
                arrowprops=dict(arrowstyle='-', color=GRAY, lw=0.8))
    for ax in (a1, a2):
        ax.set_ylabel('step apps')
        style(ax, 'y')
    save(fig, f'fig_stepweeks{W50_SFX}.png')


def medic():
    """MEDIC's weekly loop (Sec. 7) as a cycle: the lab pipeline of week t (record, bank, retrain, correct mix) feeds the model that
    classifies the live traffic of week t+1, and the loop repeats every week. Drawn in inches at print size with matplotlib patches."""
    from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
    Wf, Hf, T = COL, 1.75, FS - 2                                  # figure size (in) and the single text size (7 pt)
    fig = plt.figure(figsize=(Wf, Hf))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, Wf)
    ax.set_ylim(0, Hf)
    ax.axis('off')
    LBLUE, LGRAY, DGRAY, LW = '#edf3fc', '#f2f2f2', '#666666', 0.8
    mx, bw, bh, s = 0.10, 0.64, 0.40, 0.19                         # side margin for the loop, box size, icon size
    cw = (Wf - 2 * mx) / 4
    cx = [mx + cw * (i + 0.5) for i in range(4)]

    def line(xy, c, lw=LW, **kw):
        ax.plot(*zip(*xy), color=c, lw=lw, solid_capstyle='round', **kw)

    def laptop(x, y, c):
        ax.add_patch(Rectangle((x - 0.42 * s, y - 0.22 * s), 0.84 * s, 0.6 * s, fc='white', ec=c, lw=LW))
        ax.add_patch(Polygon([(x - 0.55 * s, y - 0.4 * s), (x + 0.55 * s, y - 0.4 * s), (x + 0.45 * s, y - 0.26 * s),
                              (x - 0.45 * s, y - 0.26 * s)], closed=True, fc=c, ec=c, lw=LW))

    def cylinder(x, y, c):
        w, h, e = 0.8 * s, 0.75 * s, 0.22 * s
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc='white', ec='none'))
        line([(x - w / 2, y - h / 2), (x - w / 2, y + h / 2)], c)
        line([(x + w / 2, y - h / 2), (x + w / 2, y + h / 2)], c)
        for yy in (y - h / 2, y):
            ax.add_patch(matplotlib.patches.Arc((x, yy), w, e, theta1=180, theta2=360, ec=c, lw=LW))
        ax.add_patch(Ellipse((x, y + h / 2), w, e, fc='white', ec=c, lw=LW))

    def net(x, y, c):
        L = [(-0.45, 0.32), (-0.45, -0.32)], [(0, 0.38), (0, 0), (0, -0.38)], [(0.45, 0.2), (0.45, -0.2)]
        for A, B in zip(L[:-1], L[1:]):
            for p in A:
                for q in B:
                    line([(x + p[0] * s, y + p[1] * s), (x + q[0] * s, y + q[1] * s)], c, lw=0.45)
        for col in L:
            for p in col:
                ax.add_patch(Circle((x + p[0] * s, y + p[1] * s), 0.1 * s, fc=c, ec=c, lw=0))

    def bars(x, y, c):
        for i, h in enumerate((0.45, 0.8, 0.3, 0.6)):
            ax.add_patch(Rectangle((x + (i - 2) * 0.26 * s + 0.03 * s, y - 0.4 * s), 0.2 * s, h * s, fc=c, ec='none'))
        line([(x - 0.6 * s, y - 0.4 * s), (x + 0.6 * s, y - 0.4 * s)], c)

    def globe(x, y, c):
        r = 0.4 * s
        ax.add_patch(Circle((x, y), r, fc='white', ec=c, lw=LW))
        ax.add_patch(Ellipse((x, y), 0.9 * r, 2 * r, fc='none', ec=c, lw=0.5))
        line([(x - r, y), (x + r, y)], c, lw=0.5)

    def node(x, yb, title, sub, icon, ec):
        ax.add_patch(FancyBboxPatch((x - bw / 2, yb), bw, bh, boxstyle='round,pad=0,rounding_size=0.05', fc='white', ec=ec, lw=LW))
        icon(x, yb + bh * 0.66, ec)
        ax.text(x, yb + bh * 0.2, title, ha='center', va='center', fontsize=T, color=INK)
        ax.text(x, yb - 0.035, sub, ha='center', va='top', fontsize=T, color='#555555', linespacing=1.1)

    def arrow(path, c=INK, label=None):
        for p, q in zip(path[:-2], path[1:-1]):
            line([p, q], c)
        ax.add_patch(FancyArrowPatch(path[-2], path[-1], arrowstyle='-|>', mutation_scale=6, lw=LW, color=c, shrinkA=0, shrinkB=0))

    # bands: lab (week t) on top, network (week t+1) below
    xn = cx[2] - cw / 2                                            # the network band covers the two right columns
    for (x0, y0, y1, fc, lab, c) in ((mx, 0.87, 1.72, LBLUE, 'Lab, week $t$', BLUE), (xn, 0.04, 0.82, LGRAY, 'Network, week $t{+}1$', DGRAY)):
        ax.add_patch(Rectangle((x0, y0), Wf - mx - x0, y1 - y0, fc=fc, ec='none'))
        ax.text(x0 + 0.05, y1 - 0.04, lab, ha='left', va='top', fontsize=T, fontweight='bold', color=c)
    yt, yb = 1.13, 0.26
    for x, (t, sub, ic) in zip(cx, (('Record', 'every app,\nfew sessions', laptop), ('Bank', 'recordings +\ntraining week', cylinder),
                                    ('Retrain', 'fine-tune or\nfrom scratch', net), ('Correct mix', "to training\nweek's mix", bars))):
        node(x, yt, t, sub, ic, BLUE)
    for a, b in zip(cx[:-1], cx[1:]):
        arrow([(a + bw / 2, yt + bh / 2), (b - bw / 2, yt + bh / 2)])
    node(cx[3], yb, 'Deploy', 'new model', net, DGRAY)
    node(cx[2], yb, 'Classify', 'live traffic', globe, DGRAY)
    arrow([(cx[3] - bw / 2, yb + bh / 2), (cx[2] + bw / 2, yb + bh / 2)])
    xr, xl = Wf - mx / 2, mx / 2
    arrow([(cx[3] + bw / 2, yt + bh / 2), (xr, yt + bh / 2), (xr, yb + bh / 2), (cx[3] + bw / 2, yb + bh / 2)], BLUE)
    arrow([(cx[2] - bw / 2, yb + bh / 2), (xl, yb + bh / 2), (xl, yt + bh / 2), (cx[0] - bw / 2, yt + bh / 2)], BLUE)
    ax.text((xl + xn) / 2, yb + bh / 2 + 0.04, 'every week', ha='center', va='bottom', fontsize=T, color=BLUE)
    fig.savefig(f'{OUT}/fig_medic.png', dpi=300)
    flatten_png(f'{OUT}/fig_medic.png')
    plt.close(fig)


def detector():
    """Label-free change detectors (NUMBERS D): per-app operating points (p16) and macro-F1 by recording schedule at equal labels
    (TLS medic_target_summary 'schedules', frozen prior; QUIC repair/schedules_summary.json, R4 prior)."""
    d = J(f'{R}/p16_detector.json')
    ts = J(f'{LL}/medic_target_summary.json')['schedules']
    qs = J(f'{ROOT}/results/anatomy/quic/repair/schedules_summary.json')['rows']
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(FULL, 3.0), gridspec_kw=dict(width_ratios=(1.15, 1, 1)))
    for ds, col, lab in (('tls', BLUE, TLS_DS), ('quic', ORANGE, QUIC_DS)):
        N = d[ds]['n_apps']
        for fam, ls, mk, nm in (('conf_threshold', '-', 'o', 'confidence'), ('shift_threshold', '--', 's', 'share')):
            o = d[ds]['ops'][fam]
            ks = sorted(o, key=float)
            ax.plot([o[k]['flags_per_week'] / N for k in ks], [o[k]['recall_same_week'] for k in ks], ls=ls, marker=mk, ms=3.5,
                    color=col, lw=1.2)
        ax.plot([], [], color=col, lw=1.2, label=lab)                       # legend: color = dataset, line style = detector
        o = d[ds]['ops']['conf_threshold']
        ks = sorted(o, key=float)
        ax.plot([o[k]['flags_per_week'] / N for k in ks], [o[k]['recall_same_week_chance'] for k in ks], ls=':', color=col, lw=1.0)
    for ls, mk, nm in (('-', 'o', 'confidence drop'), ('--', 's', 'share change')):
        ax.plot([], [], ls=ls, marker=mk, ms=3.5, color=GRAY, lw=1.2, label=nm)
    ax.plot([], [], ls=':', color=GRAY, label='random flags')
    ax.set_xlabel('apps flagged per week')
    ax.set_ylabel('steps flagged in their week', labelpad=1)
    pct_axis(ax, 'x'); pct_axis(ax, 'y')
    ax.set_xlim(0, 0.45); ax.set_ylim(0, 1)
    ax.set_title('Both datasets', loc='left')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.3), ncol=2, handlelength=1.4, labelspacing=0.2,
              columnspacing=0.6)
    style(ax, 'both')
    for axx, rows, ns, wk, st, title in ((bx, ts, (5, 9, 18), ts['weekly36_K5']['mean_fq'], 0.6246, 'TLS'),
                                         (cx, qs, (4, 5, 8, 15), qs['weekly29']['mean_fq'], qs['weekly29']['static_fq'], 'QUIC')):
        key = (lambda nm, n: f'{nm}{n}_K5') if title == 'TLS' else (lambda nm, n: f'{nm}{n}')
        for nm, col, mk, ls, lab in (('even', INK, 'o', '-', 'fixed interval'), ('random', GRAY, 'o', '-', 'random weeks'),
                                     ('conf', GREEN, '^', '--', 'largest confidence drop*'), ('oracle', YELLOW, 'v', ':', 'most steps*')):
            pts = [(n, rows[key(nm, n)]['mean_fq']) for n in ns if key(nm, n) in rows]
            axx.plot(*zip(*pts), ls=ls, marker=mk, ms=3.5, color=col, lw=1.2, label=lab)
        c = [(len(r['rec_weeks']), r['mean_fq']) for k, r in rows.items() if k.startswith('causal')]
        axx.plot(*zip(*c), ls='none', marker='*', ms=9, color=ORANGE, label='trigger')
        axx.axhline(wk, color=INK, lw=0.8, ls='-.')
        axx.axhline(st, color=INK, lw=0.8, ls='--')   # no update: black dashed, as in fig_repair
        axx.set_title(DSN[title], loc='left')
        axx.set_ylabel('macro-F1, last 12 weeks')
        axx.set_xlabel('recording weeks')
        style(axx, 'y')
    bx.text(1, ts['weekly36_K5']['mean_fq'] + 0.003, 'every week', ha='left', va='bottom', fontsize=FS, color=INK)
    bx.set_ylim(top=0.79)
    cx.set_ylim(top=0.709)
    bx.text(18, 0.6246 + 0.003, 'no update', ha='right', va='bottom', fontsize=FS, color=INK)
    cx.text(15, qs['weekly29']['mean_fq'] + 0.0007, 'every week', ha='right', va='bottom', fontsize=FS, color=INK)
    cx.text(15, qs['weekly29']['static_fq'] + 0.0007, 'no update', ha='right', va='bottom', fontsize=FS, color=INK)
    h, l = cx.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc='lower center', bbox_to_anchor=(0.72, 0.0), ncol=2, handlelength=1.4,
               labelspacing=0.2, columnspacing=0.8)
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.36, top=0.91, wspace=0.55)
    fig.savefig(f'{OUT}/fig_detector.png', dpi=300)
    flatten_png(f'{OUT}/fig_detector.png')
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for f in sys.argv[1:] and [globals()[a] for a in sys.argv[1:]] or (steps, stepweeks, causes, adaptation, repair, prior, decomp, week10, june22, medic, examples, stepmap, cases,
                                                                        google_weekly, maintenance, detector):
        f()
        print('wrote', f.__name__)
