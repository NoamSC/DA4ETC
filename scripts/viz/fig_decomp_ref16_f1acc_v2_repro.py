#!/usr/bin/env python
"""Two-panel decomposition (Macro-F1 + Accuracy) for the Week-16 reference
regime, WITH a weekly-retrain oracle upper-bound line added to both panels.

Reproduces fig_combined_penalties_ref16_f1acc_v2 (Real degradation /
Feature-only / Application-distribution only / +10^4x amplified) and adds a
gray dashed "Retrain weekly (oracle)" curve.

Top panel Macro-F1 uses the shipped cache values verbatim (macro_f1s,
corrected_f1s=feature-only, synthetic_f1s=label-only, baseline_f1); the
amplified label-only curve is recomputed with AMP=10000 exactly as the
single-panel generator does. The Accuracy panel is built with the SAME
synthetic construction applied to accuracy:
  label-only acc  = sum_c p_t[c]   * C_base_norm[c,c]   (ref confusion, obs prior)
  feature-only acc= sum_c p_ref[c] * C_obs_norm[c,c]    (obs confusion, ref prior)
  amplified acc   = sum_c p_amp[c] * C_base_norm[c,c]
  real acc        = mean(true == pred)
X axis is the week relative to the Week-16 source (absolute week - 16).

Oracle source: results/inference_repro/weekly_retrain_diagonal (NOTE: weeks
44-52 of this run are undertrained, so the final-quarter oracle is deflated;
swap to the corrected oracle if the FQ region must be exact).
"""
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'
ORACLE = ROOT / 'results/inference_repro/weekly_retrain_diagonal'
CACHE = INF / 'metrics_cache_ref16_grid9.npz'
REF = 16
NC = 180
AMP = 10000
OFFSET = REF  # relative week = absolute week - 16


def load(d, w):
    z = np.load(d / f'WEEK-2022-{w:02d}.npz')
    return z['true_labels'], z['pred_labels']


def diag_acc(p_vec, C_diag):
    """sum_c p_vec[c] * C[c,c] -- accuracy of the synthetic confusion."""
    return float(np.sum(p_vec * C_diag))


# --- cache-driven top panel (Macro-F1) ---
dc = np.load(CACHE)
wn = dc['week_nums']
m = wn > REF
dw = wn[m]
rel = dw.astype(float) - OFFSET
baseline_f1 = float(dc['baseline_f1'])
real_f1 = dc['macro_f1s'][m]
feat_f1 = dc['corrected_f1s'][m]
lab_f1 = dc['synthetic_f1s'][m]

# reference confusion + prior
rt, rp = load(INF, REF)
cm_ref = confusion_matrix(rt, rp, labels=list(range(NC))).astype(float)
rs = cm_ref.sum(1, keepdims=True); rs[rs == 0] = 1
C_base_norm = cm_ref / rs
C_base_diag = np.diag(C_base_norm)
p_ref = np.bincount(rt, minlength=NC).astype(float); p_ref /= p_ref.sum()
baseline_acc = float(np.trace(cm_ref) / cm_ref.sum())


def syn_f1(C_norm, p_t):
    cm = C_norm * p_t[:, None]
    f1s = []
    for c in range(NC):
        if p_t[c] == 0:
            continue
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        d = 2 * tp + fp + fn
        if d > 0:
            f1s.append(2 * tp / d)
    return float(np.mean(f1s)) if f1s else 0.0


lab_amp_f1, real_acc, feat_acc, lab_acc, lab_amp_acc = [], [], [], [], []
for w in dw:
    t, p = load(INF, int(w))
    p_t = np.bincount(t, minlength=NC).astype(float); p_t /= p_t.sum()
    p_amp = np.clip(p_ref + AMP * (p_t - p_ref), 0, None)
    s = p_amp.sum(); p_amp = p_amp / s if s > 0 else p_amp
    # top-panel amplified (F1)
    lab_amp_f1.append(syn_f1(C_base_norm, p_amp))
    # accuracy panel
    real_acc.append(float(np.mean(t == p)))
    cm_o = confusion_matrix(t, p, labels=list(range(NC))).astype(float)
    os_ = cm_o.sum(1, keepdims=True); os_[os_ == 0] = 1
    C_obs_diag = np.diag(cm_o / os_)
    feat_acc.append(diag_acc(p_ref, C_obs_diag))
    lab_acc.append(diag_acc(p_t, C_base_diag))
    lab_amp_acc.append(diag_acc(p_amp, C_base_diag))
lab_amp_f1 = np.array(lab_amp_f1)
real_acc = np.array(real_acc); feat_acc = np.array(feat_acc)
lab_acc = np.array(lab_acc); lab_amp_acc = np.array(lab_amp_acc)

# --- oracle (weekly retrain) macro-F1 + accuracy ---
o_rel, o_f1, o_acc = [], [], []
for w in dw:
    p = ORACLE / f'WEEK-2022-{int(w):02d}.npz'
    if not p.exists():
        continue
    z = np.load(p); t, pr = z['true_labels'], z['pred_labels']
    o_rel.append(float(w) - OFFSET)
    o_f1.append(f1_score(t, pr, labels=list(range(NC)), average='macro', zero_division=0))
    o_acc.append(float(np.mean(t == pr)))
o_rel = np.array(o_rel); o_f1 = np.array(o_f1); o_acc = np.array(o_acc)

# --- plot ---
LABEL_FS, TICK_FS, LEG_FS = 16, 13, 11.5
C_REAL, C_FEAT, C_LAB, C_AMP, C_ORA = '#e74c3c', '#2980b9', '#27ae60', '#8e44ad', '0.45'
xticks = range(1, int(rel.max()) + 1, 3)

with sns.axes_style('whitegrid'):
    fig, (axF, axA) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True)

    # top: Macro-F1
    axF.axhline(baseline_f1, ls=':', color='0.5', lw=1.6, label='Reference-week F1')
    axF.plot(rel, real_f1, '-o', color=C_REAL, lw=2.2, ms=4.5, label='Real degradation (both shifts)')
    axF.plot(rel, feat_f1, '--s', color=C_FEAT, lw=2.0, ms=4.5, label='Feature-only')
    axF.plot(rel, lab_f1, '-.^', color=C_LAB, lw=2.0, ms=4.5, label='Application-distribution only')
    axF.plot(rel, lab_amp_f1, '--', color=C_AMP, lw=2.0,
             label=r'Application-distribution only ($10^4\times$ amplified)')
    axF.plot(o_rel, o_f1, '--', color=C_ORA, lw=1.9, label='Retrain weekly (oracle)')
    axF.set_ylabel('Macro F1 Score', fontsize=LABEL_FS)
    axF.set_ylim(0.48, 1.02)
    axF.tick_params(axis='both', labelsize=TICK_FS)
    axF.legend(fontsize=LEG_FS, loc='center left', framealpha=0.9, ncol=1)

    # bottom: Accuracy
    axA.axhline(baseline_acc, ls=':', color='0.5', lw=1.6)
    axA.plot(rel, real_acc, '-o', color=C_REAL, lw=2.2, ms=4.5)
    axA.plot(rel, feat_acc, '--s', color=C_FEAT, lw=2.0, ms=4.5)
    axA.plot(rel, lab_acc, '-.^', color=C_LAB, lw=2.0, ms=4.5)
    axA.plot(rel, lab_amp_acc, '--', color=C_AMP, lw=2.0)
    axA.plot(o_rel, o_acc, '--', color=C_ORA, lw=1.9)
    axA.set_ylabel('Accuracy', fontsize=LABEL_FS)
    axA.set_xlabel('week', fontsize=LABEL_FS)
    axA.set_xticks(xticks)
    axA.set_ylim(0.68, 1.0)
    axA.tick_params(axis='both', labelsize=TICK_FS)

    plt.tight_layout()

stem = 'fig_combined_penalties_ref16_f1acc_v2'
for ext in ('png', 'pdf'):
    fig.savefig(ROOT / f'figs_repro/{stem}.{ext}',
                dpi=200 if ext == 'png' else None, bbox_inches='tight')
shutil.copy(ROOT / f'figs_repro/{stem}.png', ROOT / f'paper/figs/{stem}.png')
shutil.copy(ROOT / f'figs_repro/{stem}.pdf', ROOT / f'paper/figs/{stem}.pdf')

print('saved', stem, '| weeks', int(dw[0]), '-', int(dw[-1]),
      '| oracle weeks', len(o_rel))
print('  F1  real first/last:', round(float(real_f1[0]), 3), round(float(real_f1[-1]), 3),
      '| oracle first/last:', round(float(o_f1[0]), 3), round(float(o_f1[-1]), 3))
print('  ACC real first/last:', round(float(real_acc[0]), 3), round(float(real_acc[-1]), 3),
      '| oracle first/last:', round(float(o_acc[0]), 3), round(float(o_acc[-1]), 3))
print('  baseline F1/ACC:', round(baseline_f1, 3), round(baseline_acc, 3))
