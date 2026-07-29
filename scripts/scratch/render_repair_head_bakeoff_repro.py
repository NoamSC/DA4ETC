#!/usr/bin/env python
"""Render figs_repro/fig_repair_head_bakeoff.{png,pdf} from the NEW-backbone
results/critics_repro/repair_head_bakeoff.json (task#26 fixed scorer).

The bake-off is scored by the JOINT all-180 macro-F1 (never per-class recall, which is
poaching-blind). Each repair head is plotted twice: whole-horizon (weeks 17-52, light)
and final-quarter FQ (weeks 41-52, dark). The 'do nothing' dashed baseline is
lr_uncorr's frozen-anchor context; here we mark the best non-LR head band so the
reader sees that no prototype/open-set head beats the corrected linear head.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
JSON = ROOT / 'results/critics_repro/repair_head_bakeoff.json'
OUT_PNG = ROOT / 'figs_repro/fig_repair_head_bakeoff.png'
OUT_PDF = ROOT / 'figs_repro/fig_repair_head_bakeoff.pdf'

# pretty labels; order = ranked by FQ at render time
PRETTY = {
    'lr_rlls':         'LR + RLLS\n(ours)',
    'lr_uncorr':       'LR\n(no corr.)',
    'maha':            'Mahalanobis',
    'maha_rlls':       'Mahalanobis\n+ RLLS',
    'ncm':             'Nearest-mean',
    'ncm_rlls':        'Nearest-mean\n+ RLLS',
    'simpleshot':      'SimpleShot',
    'simpleshot_rlls': 'SimpleShot\n+ RLLS',
}

LIGHT = '#9ecae1'
DARK = '#3182bd'
OURS = '#e6550d'


def main():
    d = json.load(open(JSON))
    summary = d['summary']
    ranking = d['ranking_by_fq']
    heads = [h for h in ranking if h in summary]

    fq = np.array([summary[h]['final_quarter'] for h in heads])
    whole = np.array([summary[h]['whole'] for h in heads])
    labels = [PRETTY.get(h, h) for h in heads]

    x = np.arange(len(heads))
    w = 0.38

    fig, ax = plt.subplots(figsize=(11, 4.6))
    b1 = ax.bar(x - w / 2, whole, w, label='Whole horizon (wk 17-52)',
                color=LIGHT, edgecolor='#3a3a3a', linewidth=0.6)
    # highlight the ours bar edge on the FQ series
    fq_colors = [OURS if h == 'lr_rlls' else DARK for h in heads]
    b2 = ax.bar(x + w / 2, fq, w, label='Final quarter (wk 41-52)',
                color=fq_colors, edgecolor='#3a3a3a', linewidth=0.6)

    for xi, v in zip(x - w / 2, whole):
        ax.text(xi, v + 0.006, f'{v:.2f}', ha='center', va='bottom', fontsize=8.5)
    for xi, v, h in zip(x + w / 2, fq, heads):
        ax.text(xi, v + 0.006, f'{v:.2f}', ha='center', va='bottom', fontsize=8.5,
                fontweight='bold' if h == 'lr_rlls' else 'normal')

    # 'do nothing' reference: the LR uncorrected FQ anchor (frozen-model context is
    # below every head here; use lr_uncorr FQ as the honest no-correction floor line)
    do_nothing = summary['lr_uncorr']['final_quarter']
    ax.axhline(do_nothing, ls='--', color='0.45', lw=1.1, zorder=0)
    ax.text(x[-1] + 0.15, do_nothing + 0.004, 'LR, no corr. (FQ)',
            ha='right', va='bottom', color='0.35', fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Joint macro-$F_1$ (all 180 apps)')
    ax.set_ylim(0, max(whole.max(), fq.max()) * 1.12)
    ax.legend(loc='upper right', framealpha=0.95, fontsize=9)
    ax.grid(axis='y', ls=':', alpha=0.4)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=170)
    fig.savefig(OUT_PDF)
    print(f'[fig] -> {OUT_PNG}')
    print(f'[fig] -> {OUT_PDF}')
    print('ranking (FQ):')
    for i, h in enumerate(heads, 1):
        print(f'  {i}. {h:18s} FQ {summary[h]["final_quarter"]:.4f}  '
              f'whole {summary[h]["whole"]:.4f}')


if __name__ == '__main__':
    main()
