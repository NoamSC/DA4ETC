#!/usr/bin/env python
"""Tables + figures for the lab-labels study from results/critics_repro/lab_labels/points*/.

Writes docs/results/LAB_LABELS_RESULTS.md and figs/lab_labels/{fq_vs_labels,fq_vs_sessions}.png.
Numbers are reported as they come out (mean +- std over seeds where >1 seed).

RUN: python scripts/analysis/lab_labels_report.py [--points_dir results/critics_repro/lab_labels/points]
"""
import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STATIC_FQ, RETRAIN_FQ = 0.6246, 0.9161   # eval rows; retrain = corrected anchor (corrected_anchor.json)
PAPER = {  # current paper rows / shipped arms, for reference
    'MEDIC all-apps (paper, PREDICTED-class)': (0.786, 900),
    'MEDIC degraded-apps (paper, gated; 305 reported / 607 distinct)': (0.757, 305),
    'all-apps true-app, prop. BBSE (flat_bbse, shipped-like)': (0.706, 900),
    'all-apps true-app, prop. week-16 (flat_src, shipped-like)': (0.741, 900),
    'all-apps true-app, equal (flat_perapp, shipped-like)': (0.718, 900),
}
SHIPPED_DEGRADED_DISTINCT_PER_WEEK = 21866 / 36      # computed 2026-10-22 (audit §5, F9)
COLORS = {'all': '#2a78d6', 'degraded': '#eb6834', 'gated': '#1baf7a', 'all_prior': '#eda100'}  # validated
MARKERS = {'equal': 'o', 'bbse': 's', 'w16': '^'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def load(points_dir):
    recs = [json.load(open(f)) for f in sorted(glob.glob(str(Path(points_dir) / '*.json')))]
    recs = [r for r in recs if 'config' in r]          # skip timing/summary files
    groups = defaultdict(list)
    for r in recs:
        key = json.dumps(r['config'], sort_keys=True)
        groups[key].append(r)
    return recs, groups


def agg(rs, k):
    v = [r[k] for r in rs if r.get(k) is not None]
    if not v:
        return None, None, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None), len(v)


def fmt(m, s, nd=3):
    if m is None:
        return '–'
    return f'{m:.{nd}f}' + (f' ± {s:.{nd}f}' if s is not None else '')


def arm_name(c):
    if c['scope'] == 'all':
        h = ' (BBSE-prior head)' if c['head'] == 'bbse_prior' else ''
        return f"all-apps / {c['split']}{h}"
    g = 'OLD gated' if c['gates'] == 'shipped' else f"label-free tau={c['tau']}"
    return f"degraded / {c['split']} / {g}"


def row(c, rs):
    fq = agg(rs, 'fq')
    wh = agg(rs, 'whole')
    lw = agg(rs, 'labels_per_week')
    ap = agg(rs, 'apps_recorded_per_week')
    se = agg(rs, 'sessions_per_week')
    sh = agg(rs, 'pct_sessions_short')
    wd = agg(rs, 'pct_sessions_widened')
    gap = (fq[0] - STATIC_FQ) / (RETRAIN_FQ - STATIC_FQ) if fq[0] is not None else None
    return (f"| {arm_name(c)} | {fmt(*fq[:2])} | {fmt(*wh[:2])} | "
            f"{'–' if gap is None else f'{100 * gap:+.0f}%'} | {lw[0]:.0f} | {ap[0]:.0f} | "
            f"{se[0]:.0f} | {sh[0]:.0f}% | {wd[0]:.0f}% | {fq[2]} |")


COLS = ['config', 'arm', 'FQ (41-52)', 'whole (17-52)', 'gap closed', 'distinct labels/wk',
        'apps recorded/wk', 'sessions/wk', 'sessions short', 'sessions widened', 'seeds']
HDR = '| ' + ' | '.join(COLS) + ' |\n' + '|---' * len(COLS) + '|'


def sweeps_of(rs):
    s = set()
    for r in rs:
        s |= set(r.get('sweeps', []))
    return s


def figures(groups, out_dir, tag=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    pts = []
    for k, rs in groups.items():
        c = json.loads(k)
        if not (sweeps_of(rs) & {'K', 'gated_K', 'default', 'diag_K', 'diag_head'}):
            continue
        if c.get('holdout'):
            continue
        if c['S'] != 1 or c['lag'] != 1 or c['limits'] != 'client+asn+day' or c['stress'] != 'none':
            continue
        if c['scope'] == 'degraded' and c['gates'] == 'none' and c['tau'] != 0.0094:
            continue
        fam = ('gated' if c.get('gates') == 'shipped' else
               'all_prior' if c['head'] == 'bbse_prior' else c['scope'])
        pts.append(dict(fam=fam, split=c['split'], K=c['K'],
                        fq=agg(rs, 'fq')[0], lab=agg(rs, 'labels_per_week')[0],
                        ses=agg(rs, 'sessions_per_week')[0]))
    labels = {'all': 'all-apps', 'degraded': 'degraded-apps, label-free tau',
              'gated': 'degraded-apps, OLD gated', 'all_prior': 'all-apps + BBSE-prior head'}
    dy = {'all': -11, 'degraded': 10, 'gated': -3, 'all_prior': 3}   # keep end labels apart
    for xkey, fname, xlabel in [('lab', 'fq_vs_labels.png', 'distinct labeled flows per week (log)'),
                                ('ses', 'fq_vs_sessions.png', 'recording sessions per week (log)')]:
        fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=150)
        ax.set_facecolor('#fcfcfb')
        for y, t in [(STATIC_FQ, 'static 0.625'), (RETRAIN_FQ, 'weekly retrain 0.916 (corrected, eval rows)')]:
            ax.axhline(y, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.text(1.0, y, f' {t}', transform=ax.get_yaxis_transform(), va='center',
                    ha='left', fontsize=8, color=INK2)
        fams = [f for f in ['all', 'degraded', 'gated', 'all_prior'] if any(p['fam'] == f for p in pts)]
        ends = []
        for fam in fams:
            for split in ['equal', 'bbse', 'w16']:
                q = sorted([p for p in pts if p['fam'] == fam and p['split'] == split],
                           key=lambda p: p[xkey])
                if not q:
                    continue
                ax.plot([p[xkey] for p in q], [p['fq'] for p in q], color=COLORS[fam], lw=2,
                        alpha=1.0 if split == 'equal' else 0.45, zorder=3,
                        marker=MARKERS[split], ms=6, mec='#fcfcfb', mew=1.5)
                if split == 'equal':
                    ends.append((q[-1]['fq'], fam))
        # direct labels in the right margin, spread to a minimum gap (no collisions)
        ends.sort()
        ys = [e[0] for e in ends]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + 0.016)
        tr = ax.get_yaxis_transform()
        for (y0, fam), y in zip(ends, ys):
            ax.plot([1.01, 1.035], [y, y], transform=tr, color=COLORS[fam], lw=3, clip_on=False)
            ax.text(1.045, y, labels[fam] + ' (equal)', transform=tr, va='center', ha='left',
                    fontsize=8, color=INK)
        ax.set_xscale('log')
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
        ax.set_ylabel('final-quarter macro-F1 (weeks 41-52)', color=INK2, fontsize=9)
        ax.grid(True, color=GRID, lw=0.6, zorder=0)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
        from matplotlib.lines import Line2D
        h = [Line2D([], [], color=COLORS[f], lw=2, label=labels[f]) for f in fams]
        h += [Line2D([], [], color=INK2, lw=0, marker=MARKERS[s], label=f'split: {s}') for s in MARKERS]
        ax.legend(handles=h, fontsize=7.5, frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.9))
        ax.margins(x=0.05)
        ax.set_title('Repair with lab-style labels: FQ vs ' + ('labels' if xkey == 'lab' else 'sessions')
                     + f' per week ({tag}; K sweep seed 0, K=5 = mean of seeds)',
                     fontsize=9, color=INK, loc='left')
        fig.tight_layout()
        fig.savefig(out_dir / fname, facecolor='#fcfcfb')
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points_dir', default=str(ROOT / 'results/critics_repro/lab_labels/points'))
    ap.add_argument('--out_md', default=str(ROOT / 'docs/results/LAB_LABELS_RESULTS.md'))
    ap.add_argument('--fig_dir', default=str(ROOT / 'figs/lab_labels'))
    a = ap.parse_args()
    recs, groups = load(a.points_dir)
    heads = {r.get('head_impl', 'CPU: sklearn 1.3.2 LogisticRegression lbfgs') for r in recs}
    pools = {r.get('pool', 'standard') for r in recs}
    assert len(heads) == 1 and len(pools) == 1, f'mixed heads/pools in one report: {heads} {pools}'
    head, pool = heads.pop(), pools.pop()
    sw = lambda *names: (lambda c, rs: bool(sweeps_of(rs) & set(names)))
    md = [f"# Lab-labels results (Phase 2) — head: {head}; pool: {pool}\n",
          f"Every number in this file uses ONE repair head ({head}) and ONE recording pool ({pool}: "
          + ('the shipped 1/10 embedding subsample' if pool == 'standard' else
             'all rows of the 10% week sample; eval/source/BBSE-val rows unchanged') + ").\n",
          f"Source: `{os.path.relpath(a.points_dir, ROOT)}` ({len(recs)} runs, {len(groups)} configs). "
          "Protocol: week-16 source, new multimodal backbone, cold balanced LR head refit weekly on "
          "source (150/app) + accumulated recordings; FQ = weeks 41-52, all-180 macro-F1. Labels come only "
          "from recording sessions of known apps (`scripts/analysis/lab_labels.py`). Default: 1 session/app/"
          "week of K=5 flows, cell = client x DST_ASN x day, lag 1, re-recorded weekly; degraded-apps flags "
          "R_rlls > 0.0094 (label-free, new-backbone reference-week null) with no true-label gates. "
          "Sweep points refit only the FQ weeks; whole-year is computed at the default point only.\n",
          f"Anchors: static {STATIC_FQ}, weekly retrain {RETRAIN_FQ}. Gap closed = (FQ − {STATIC_FQ}) / "
          f"({RETRAIN_FQ} − {STATIC_FQ}).\n",
          "Reference rows (not lab-feasible as shipped unless noted):\n",
          "| reference | FQ | labels/wk |\n|---|---|---|"]
    md += [f'| {k} | {v[0]:.3f} | {v[1]} |' for k, v in PAPER.items()]
    md += [f"\nF9: the shipped degraded-apps arm reports 305 labels/wk but its code draws "
           f"{SHIPPED_DEGRADED_DISTINCT_PER_WEEK:.0f} distinct labeled flows/wk; every lab-labels row "
           "below reports distinct labels/wk (one recorded set per (week, app), apps under 15 flows included).\n"]
    sections = [   # (title, sweeps, sort key, factor that must vary for the section to print)
        ('Default point (5 seeds)', sw('default'), None, None),
        ('Decomposition ladder (shipped-like selection -> lag 1 -> session cells)', sw('ladder'),
         lambda c: (c['scope'], c['gates'], c['split'], -c['lag'], c['limits']), None),
        ('Control: lag 1 with week-w recordings held out of week-w eval (same eval set as lag 0)',
         sw('holdout_ctrl'), lambda c: (c['scope'], c['gates'], c['split']), None),
        ('Diagnostic: all-apps with the degraded-apps head (BBSE prior)', sw('diag_head'), None, None),
        ('K sweep (flows per session)', sw('K'), lambda c: (c['scope'], c['split'], c['K']), 'K'),
        ('K sweep, all-apps with the BBSE-prior head (head-for-head with degraded-apps)', sw('diag_K'),
         lambda c: (c['split'], c['K']), 'K'),
        ('OLD gated degraded-apps, same lab protocol (what the leak is worth)', sw('gated_K'),
         lambda c: c['K'], 'K'),
        ('Detector threshold tau (degraded-apps)', sw('tau'), lambda c: (c['split'], c['tau']), 'tau'),
        ('Sessions per app per week', sw('S'), lambda c: (c['scope'], c['split'], c['S']), 'S'),
        ('Lag', sw('lag'), lambda c: (c['scope'], c['split'], c['lag']), 'lag'),
        ('Session limits', sw('limits'), lambda c: (c['scope'], c['split'], c['limits']), 'limits'),
        ('Stress tests', sw('stress'), lambda c: (c['scope'], c['split'], c['stress']), 'stress'),
        ('Re-recording interval (all-apps)', sw('interval'), lambda c: (c['split'], c['interval']), 'interval'),
        ('K x sessions', sw('KxS'), lambda c: (c['scope'], c['split'], c['K'], c['S']), 'S'),
    ]
    md.append("\nMetric note: all-180 macro-F1 scores an app with no eval rows as F1 = 0. At lag 0 the "
              "week's recorded flows are held out of that week's eval, so recording all flows of a rare app "
              "zeroes it; lag >= 1 evaluates on every row. Compare rows only at the same lag/eval set "
              "(the holdout control isolates this).\n")
    for title, pred, key, factor in sections:
        sel = [(json.loads(k), rs) for k, rs in groups.items() if pred(json.loads(k), rs)]
        if not sel:
            continue
        if factor and len({str(c.get(factor)) for c, _ in sel}) <= 1:
            continue                                   # sweep not run yet: only defaults present
        sel.sort(key=lambda t: key(t[0]) if key else arm_name(t[0]))
        md.append(f'\n## {title}\n')
        md.append(HDR)
        for c, rs in sel:
            cfg = (f"K={c['K']} S={c['S']} I={c['interval']} lag={c['lag']} {c['limits']}"
                   + (' holdout' if c.get('holdout') else '')
                   + (f" stress={c['stress']}" if c['stress'] != 'none' else ''))
            md.append(f'| {cfg} ' + row(c, rs))
    Path(a.out_md).write_text('\n'.join(md) + '\n')
    figures(groups, Path(a.fig_dir), f'head: {head.split(":")[0]}, pool: {pool}')
    print(f'wrote {a.out_md} and {a.fig_dir}/ ({len(recs)} runs)')


if __name__ == '__main__':
    main()
