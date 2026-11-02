#!/usr/bin/env python
"""Figure: FQ vs labeled flows per week for the K x sessions grid (all-apps, equal split,
dense pool, GPU head, one prior per figure). Series = recording sessions per app per week.

OUT: figs/lab_labels/kxs_fq_vs_labels_<prior>.png
RUN: python scripts/analysis/lab_labels_kxs_fig.py [--prior bbse]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'results/critics_repro/lab_labels/points_dense_gpu'
COLORS = {1: '#2a78d6', 2: '#eb6834', 4: '#1baf7a', 8: '#eda100'}   # validated (dataviz)
MARK = {1: 'o', 2: 's', 4: '^', 8: 'D'}
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
STATIC, RETRAIN = 0.6246, 0.9161   # eval rows; corrected anchor
PNAME = {'w16_frozen': 'frozen week-16 (headline)', 'bbse': 'BBSE (sensitivity)', 'none': 'none'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prior', default='bbse')
    a = ap.parse_args()
    R = [json.load(open(f)) for f in glob.glob(str(D / '*_mp_s*.json'))]
    R = [r for r in R if r['config'].get('maxit', 200) == 200 and r['config']['split'] == 'equal'
         and r['config']['scope'] == 'all' and r['seed'] < 3]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    ax.set_facecolor(SURF)
    for y, t in [(STATIC, 'static 0.625'), (RETRAIN, 'weekly retrain 0.916 (corrected, eval rows)')]:
        ax.axhline(y, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(1.0, y, f' {t}', transform=ax.get_yaxis_transform(), va='center', ha='left',
                fontsize=8, color=INK2)
    ends = []
    for S in (1, 2, 4, 8):
        pts = []
        for K in sorted({r['config']['K'] for r in R}):
            v = [r for r in R if r['config']['K'] == K and r['config']['S'] == S]
            if len(v) == 3:
                pts.append((np.mean([r['labels_per_week'] for r in v]),
                            np.mean([r['fq_by_prior'][a.prior] for r in v])))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[S], lw=2, marker=MARK[S],
                ms=6, mec=SURF, mew=1.5, zorder=3, label=f'{S} session{"s" if S > 1 else ""}/app/week')
        ends.append((pts[-1][1], S, pts[-1][0]))
    ends.sort()
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + 0.012)
    tr = ax.get_yaxis_transform()
    for (y0, S, _), y in zip(ends, ys):
        ax.plot([1.01, 1.035], [y, y], transform=tr, color=COLORS[S], lw=3, clip_on=False)
        ax.text(1.045, y, f'S={S}', transform=tr, va='center', ha='left', fontsize=8, color=INK)
    ax.set_xscale('log')
    ax.set_xlabel('distinct labeled flows per week (log); points = K flows/session 1..1000', color=INK2,
                  fontsize=9)
    ax.set_ylabel('final-quarter macro-F1 (weeks 41-52)', color=INK2, fontsize=9)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.92))
    ax.set_title(f'All-apps repair with lab-recorded labels — head: GPU last-layer refit, prior: {PNAME.get(a.prior, a.prior)}, '
                 'pool: dense, equal split, 3 seeds', fontsize=9, color=INK, loc='left')
    fig.tight_layout()
    out = ROOT / f'figs/lab_labels/kxs_fq_vs_labels_{a.prior}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURF)
    print('wrote', out)


if __name__ == '__main__':
    main()
