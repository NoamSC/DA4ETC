#!/usr/bin/env python
"""Talk B1: DANN vs the static model on CESNET-TLS-Year22 with the week-1 source (trained before the week-10 exporter
update), weeks 2-20, and the evaluation behind paper footnote 10.

Current backbone (clip+mask, the paper's):
  static         results/inference_repro/week_1_vanilla (exps/cesnet_mm_abl_cmsched WEEK-2022-01; the paper's week-1 model,
                 fig_week10 / p11 'w1')
  DANN           talk_assets/data/b1_dann_w01_lastepoch: archive/exps/repro/dann_fwd_w01 (one model per target week, trained
                 from scratch on week-1 labels + unlabeled target week; config identical to Sec. 6's exps/repro/dann_fwd_w16:
                 50 epochs x 10% rows, lr 3e-3, lambda 1, seed 42), LAST epoch (label-free checkpoint, as Sec. 6), inferred by
                 scripts/inference/run_dann_diagonal_lastepoch.py (job in REPORT.md)
  DANN as run    results/inference_repro/dann_fwd_w01_diagonal (same models, best_model.pth = chosen on the target week's
                 labeled test rows; reference only)
  Rows/metric: the fixed ~10% scoring sample of each week (embedding_indices, = lab_labels_grid.eidx_dense for weeks >= 17),
  macro-F1 over all 180 apps (absent app = 0), as Fig. 8.
Footnote 10 evaluation (archive/scripts/analysis/dann_alignment_confound.py -> archive/results/inference/
  dann_alignment_confound.json): OLD backbone, week-1 source, mean forward ACCURACY over 44 weeks (2-35, 43-52) on the 10%
  sample: vanilla results/inference_auditfix/week_1_vanilla_bs64, DANN archive/results/inference/dann_fwd_w01_diagonal (as run).
  Re-scored here (accuracy and macro-F1) and split into weeks before week 10 (2-9) and from week 10 on.
Output: talk_assets/data/b1_week10_dann.json, talk_assets/media/fig_week10_dann.png
Run (repo root): python talk_assets/scripts/b1_week10_dann.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
from anat_common import counts_from_labels, f1_from_counts, jdump, flatten_png  # noqa: E402

WEEKS = list(range(2, 21))
CUR = {'static': 'results/inference_repro/week_1_vanilla', 'DANN': 'talk_assets/data/b1_dann_w01_lastepoch',
       'DANN as run': 'results/inference_repro/dann_fwd_w01_diagonal'}
OLD = {'static': 'results/inference_auditfix/week_1_vanilla_bs64', 'DANN': 'archive/results/inference/dann_fwd_w01_diagonal'}


def macro(t, p):
    return float(f1_from_counts(counts_from_labels(t.astype(int), p.astype(int)))[0].mean())


def score(dirs, weeks, rows):
    """{name: {week: (macro-F1, accuracy)}} on the eval rows (rows='eval') or all rows of the 10% sample ('all')."""
    out = {n: {} for n in dirs}
    for w in weeks:
        zs = {n: f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz' for n, d in dirs.items()}
        if not all(os.path.exists(f) for f in zs.values()):
            continue
        zs = {n: np.load(f) for n, f in zs.items()}
        t0 = zs['static']['true_labels']
        ev = zs['static']['embedding_indices'] if rows == 'eval' else np.arange(len(t0))
        for n, z in zs.items():
            assert np.array_equal(z['true_labels'], t0), (n, w, 'rows differ')
            t, p = z['true_labels'][ev], z['pred_labels'][ev]
            out[n][w] = (macro(t, p), float((t == p).mean()))
    return out


def split(s, a, b, lo, hi):
    ws = [w for w in s[b] if lo <= w <= hi]
    if not ws:
        return None
    d =[(s[b][w][0] - s[a][w][0], s[b][w][1] - s[a][w][1]) for w in ws]
    return dict(weeks=[min(ws), max(ws)], n=len(ws), d_macro_f1=float(np.mean([x[0] for x in d])),
                d_acc=float(np.mean([x[1] for x in d])), static_macro_f1=float(np.mean([s[a][w][0] for w in ws])),
                dann_macro_f1=float(np.mean([s[b][w][0] for w in ws])))


res = {}
cur = score(CUR, WEEKS, 'eval')
res['current'] = {n: {w: dict(macro_f1=v[0], acc=v[1]) for w, v in d.items()} for n, d in cur.items()}
res['current_split'] = {k: {'before_w10 (2-9)': split(cur, 'static', k, 2, 9), 'from_w10 (10-20)': split(cur, 'static', k, 10, 20)}
                        for k in ('DANN', 'DANN as run') if cur[k]}
old_w = json.load(open(f'{ROOT}/archive/results/inference/dann_alignment_confound.json'))['weeks']
old = score(OLD, old_w, 'all')
res['footnote10'] = dict(source='archive/results/inference/dann_alignment_confound.json (old backbone, forward accuracy)',
                         weeks=old_w,
                         mean_acc=dict(static=float(np.mean([old['static'][w][1] for w in old_w])),
                                       dann=float(np.mean([old['DANN'][w][1] for w in old_w]))),
                         split={'before_w10 (2-9)': split(old, 'static', 'DANN', 2, 9),
                                'from_w10 (10-20)': split(old, 'static', 'DANN', 10, 20),
                                'from_w10 (10-52)': split(old, 'static', 'DANN', 10, 52),
                                'all 44 weeks': split(old, 'static', 'DANN', 2, 52)},
                         per_week={n: {w: dict(macro_f1=v[0], acc=v[1]) for w, v in d.items()} for n, d in old.items()})
jdump(res, f'{ROOT}/talk_assets/data/b1_week10_dann.json')

print('week  static  DANN(last)  DANN(as run)')
for w in WEEKS:
    print(w, *[f"{cur[n][w][0]:.3f}" if w in cur[n] else '  -  ' for n in CUR])
print(json.dumps({'current_split': res['current_split'], 'footnote10': {k: res['footnote10'][k] for k in ('mean_acc', 'split')}}, indent=1))

# ---------------------------------------------------------------- figure (5 x 3 in, >= 11 pt, Fig. 8 colors)
if len(cur['DANN']) == len(WEEKS):
    FS = 11
    plt.rcParams.update({'font.size': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
                         'legend.fontsize': FS, 'font.family': 'DejaVu Sans', 'axes.edgecolor': '#999999'})
    INK, BROWN, GRAY = '#333333', '#a0603a', '#9aa0a6'     # p10 maintenance(): static INK, DANN cols[7] '-.' '*'
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(WEEKS, [cur['static'][w][0] for w in WEEKS], color=INK, lw=2.0, label='static model')
    ax.plot(WEEKS, [cur['DANN'][w][0] for w in WEEKS], color=BROWN, lw=1.6, ls='-.', marker='*', ms=7, mew=0, label='DANN')
    ax.axvline(10, color=GRAY, lw=1.2, ls=':')
    ax.text(10.25, 0.98, 'week 10:\nexporter update', transform=ax.get_xaxis_transform(), va='top', ha='left', color=INK)
    ax.set_xlabel('week (2022), model trained on week 1')
    ax.set_ylabel('macro-F1')
    ax.set_xticks([2, 5, 10, 15, 20])
    ax.set_xlim(1.5, 20.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(axis='y', color='#e5e5e5', lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='lower left', frameon=False)
    fig.tight_layout()
    p = f'{ROOT}/talk_assets/media/fig_week10_dann.png'
    fig.savefig(p, dpi=300)
    flatten_png(p)
    print('wrote', p)
