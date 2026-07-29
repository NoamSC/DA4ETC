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
from sklearn.metrics import confusion_matrix

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'
REF = 16
NC = 180
AMP = 10000  # synthetic amplification factor for application-distribution shift

dc = np.load(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla/metrics_cache_ref16_grid9.npz')
wn = dc['week_nums']
m = wn > REF
dw = wn[m]
baseline = float(dc['baseline_f1'])
real = dc['macro_f1s'][m]
feat = dc['corrected_f1s'][m]
lab = dc['synthetic_f1s'][m]


def _load(w):
    z = np.load(INF / f'WEEK-2022-{w:02d}.npz')
    return z['true_labels'], z['pred_labels']


def synthetic_macro_f1(C_base_norm, p_t, num_classes):
    cm_syn = C_base_norm * p_t[:, np.newaxis]
    f1s = []
    for c in range(num_classes):
        if p_t[c] == 0:
            continue
        tp = cm_syn[c, c]
        fp = cm_syn[:, c].sum() - tp
        fn = cm_syn[c, :].sum() - tp
        d = 2 * tp + fp + fn
        if d > 0:
            f1s.append(2 * tp / d)
    return float(np.mean(f1s)) if f1s else 0.0


# --- application-distribution-only curve under AMP x synthetic amplification ---
# reference-week confusion matrix P(pred|true) and observed prior p_ref
_rt, _rp = _load(REF)
_cm_ref = confusion_matrix(_rt, _rp, labels=list(range(NC))).astype(float)
_rs = _cm_ref.sum(1, keepdims=True); _rs[_rs == 0] = 1
C_base_norm = _cm_ref / _rs
p_ref = np.bincount(_rt, minlength=NC).astype(float); p_ref /= p_ref.sum()

lab_amp = []
for w in dw:
    _t, _ = _load(int(w))
    p_t = np.bincount(_t, minlength=NC).astype(float); p_t /= p_t.sum()
    p_amp = np.clip(p_ref + AMP * (p_t - p_ref), 0, None)
    s = p_amp.sum()
    p_amp = p_amp / s if s > 0 else p_amp
    lab_amp.append(synthetic_macro_f1(C_base_norm, p_amp, NC))
lab_amp = np.array(lab_amp)

# larger fonts across the board
TITLE_FS, LABEL_FS, TICK_FS, LEG_FS = 20, 18, 16, 15

with sns.axes_style('whitegrid'):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axhline(baseline, ls=':', color='0.5', lw=1.6, label='Reference-week F1')
    ax.plot(dw, real, '-o', color='#e74c3c', lw=2.2, ms=5,
            label='Real degradation (both shifts)')
    ax.plot(dw, feat, '--s', color='#2980b9', lw=2.0, ms=5, label='Feature-only')
    ax.plot(dw, lab, '-.^', color='#27ae60', lw=2.0, ms=5, label='Application-distribution only')
    ax.plot(dw, lab_amp, '--', color='#8e44ad', lw=2.0,
            label=r'Application-distribution only ($10^4\times$ amplified)')

    ax.set_xlabel('Week Number', fontsize=LABEL_FS)
    ax.set_ylabel('Macro F1 Score', fontsize=LABEL_FS)
    ax.set_xticks(range(17, 53, 3))
    ax.tick_params(axis='both', labelsize=TICK_FS)
    ax.set_ylim(0.48, 1.02)
    ax.legend(fontsize=LEG_FS, loc='lower left', framealpha=0.9)
    plt.tight_layout()

    for d in (ROOT / 'figs_repro',):
        for ext in ('png', 'pdf'):
            fig.savefig(d / f'fig_combined_penalties_ref16_feature_v2.{ext}',
                        dpi=200 if ext == 'png' else None, bbox_inches='tight')
print('saved fig_combined_penalties_ref16_feature_v2 (larger fonts); baseline',
      round(baseline, 3), 'weeks', int(dw[0]), '-', int(dw[-1]))
print('real F1 first/last:', round(float(real[0]), 3), round(float(real[-1]), 3))
print(f'lab_amp ({AMP}x) min/median/max:', round(float(lab_amp.min()), 4),
      round(float(np.median(lab_amp)), 4), round(float(lab_amp.max()), 4))
