#!/usr/bin/env python
"""Regenerate fig4 (fig:decomp) — 'Decomposing the degradation: feature vs.
label shift' for the Week-16 reference regime — with LARGER FONTS. Reproduces
the existing fig_combined_penalties_ref16_feature_v2 (Real degradation /
Feature-only / Label-only, from the ref-16 metrics cache) at bumped title,
axis-label, tick and legend sizes.

REPRO COPY: reads the NEW-backbone repro cache and writes to figs_repro/ only.
Only the INPUT cache path and OUTPUT dir differ from the canonical generator;
all plotting/style/layout code is verbatim.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
REF = 16

dc = np.load(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla/metrics_cache_ref16_grid9.npz')
wn = dc['week_nums']
m = wn > REF
dw = wn[m]
baseline = float(dc['baseline_f1'])
real = dc['macro_f1s'][m]
feat = dc['corrected_f1s'][m]
lab = dc['synthetic_f1s'][m]

# larger fonts across the board
TITLE_FS, LABEL_FS, TICK_FS, LEG_FS = 20, 18, 16, 15

with sns.axes_style('whitegrid'):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axhline(baseline, ls=':', color='0.5', lw=1.6, label='Reference-week F1')
    ax.plot(dw, real, '-o', color='#e74c3c', lw=2.2, ms=5,
            label='Real degradation (both shifts)')
    ax.plot(dw, feat, '--s', color='#2980b9', lw=2.0, ms=5, label='Feature-only')
    ax.plot(dw, lab, '-.^', color='#27ae60', lw=2.0, ms=5, label='Label-only')

    ax.set_title('Decomposing the degradation: feature vs. label shift',
                 fontsize=TITLE_FS, fontweight='bold')
    ax.set_xlabel('Week Number', fontsize=LABEL_FS)
    ax.set_ylabel('Macro F1 Score', fontsize=LABEL_FS)
    ax.set_xticks(range(17, 53, 3))
    ax.tick_params(axis='both', labelsize=TICK_FS)
    ax.set_ylim(0.48, 1.02)
    ax.legend(fontsize=LEG_FS, loc='upper right', framealpha=0.9)
    plt.tight_layout()

    for d in (ROOT / 'figs_repro',):
        for ext in ('png', 'pdf'):
            fig.savefig(d / f'fig_combined_penalties_ref16_feature_v2.{ext}',
                        dpi=200 if ext == 'png' else None, bbox_inches='tight')
print('saved fig_combined_penalties_ref16_feature_v2 (larger fonts); baseline',
      round(baseline, 3), 'weeks', int(dw[0]), '-', int(dw[-1]))
print('real F1 first/last:', round(float(real[0]), 3), round(float(real[-1]), 3))
