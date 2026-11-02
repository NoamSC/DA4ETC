#!/usr/bin/env python
"""REPRO render of fig:kchoice (combined budget-knob + retrain-cost figure) on
the NEW multimodal backbone (clip+mask norm, week-16 source), tau=0.10.

Now plots EVERY Table III maintenance method on the label-budget plane:
  x = labeled flows per week (LOG scale)   [YPA=1.0; set 52/180 for labels/app/yr]
  y = final-quarter macro-F1 (all-180 apps)

Reads REPRO-namespace jsons only:
  results/critics_repro/medic_k_crossover.json       (MEDIC-narrow / MEDIC-wide budget sweeps)
  results/critics_repro/retrain_budget_curve.json    (retrain-from-scratch weekly sweep + oracle)
  results/critics_repro/budget_matched_retrain_w16_repro.json (FT budget-matched point, FQ~0.698)
  results/critics_repro/table5_error_bars_repro.json          (FQ for label-free methods + DANN/self-train/etc.)
  results/critics_repro/table5_error_bars_extra_repro.json    (AdaBN/TENT/Open-set/Prototype FQ)
Writes:
  figs_repro/fig_kchoice_retrain_combined.{png,pdf}
and copies to paper/figs/fig_kchoice_retrain_combined.{png,pdf}

Series:
  CURVES (budget sweeps): MEDIC-narrow, MEDIC-wide, Retrain-from-scratch (weekly).
  POINTS: Retrain-full-week oracle (star), Full-network fine-tune (budget-matched),
          Open-set-triggered, Prototype.
  LABEL-FREE (0 labels): AdaBN, TENT, CoTTA, DANN, Self-training, DroidEvolver++, UniAlign
          -> drawn in a separated strip at the LEFT (log axis can't host x=0).
  Static = horizontal reference line.

NOTE(FT is a POINT, not a curve): a per-budget full-network fine-tune sweep
(results/critics_repro/ft_budget_curve_repro.json) does NOT exist yet (GPU job
pending). When that json lands (same schema as retrain_budget_curve.json), swap
the single FT marker for a curve -- see FT_CURVE_JSON below.
NOTE(oracle): the full-week-retrain star FQ is the deflated proxy (0.839, = top
budget N=2000 FQ) pending an oracle_corrected repro; leave as-is, update later.
"""
import json, os, argparse
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 9, 'legend.fontsize': 6.6,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
CR = ROOT / 'results/critics_repro'
FT_CURVE_JSON = CR / 'ft_budget_curve_repro.json'   # if present -> FT becomes a curve

# X-axis convention (--mode). Every per-week TOTAL labeled-flow count is scaled
# by YPA. Since it is a single multiplicative factor, all three modes are a rigid
# log-shift of the same plot -- only the tick labels / axis title change. To keep
# the label-free strip and x-limits in the same VISUAL spot, they scale by YPA too.
#   week    : YPA=1        labeled flows per week           (shipped Fig 8)
#   appweek : YPA=1/180    labels per app per week
#   appyear : YPA=52/180   labels per app per year
NAPPS = 180.0
_ap = argparse.ArgumentParser()
_ap.add_argument('--mode', choices=['week', 'appweek', 'appyear'], default='week')
_ap.add_argument('--paper', action='store_true',
                 help='also overwrite paper/figs (only honored for the shipped week mode)')
_args = _ap.parse_args()
_MODES = {
    'week':    (1.0,          'Labeled flows per week (log scale)',  'fig_kchoice_retrain_combined'),
    'appweek': (1.0 / NAPPS,  'Labels per app per week (log scale)', 'fig_kchoice_perappweek'),
    'appyear': (52.0 / NAPPS, 'Labels per app per year (log scale)', 'fig_kchoice_perappyear'),
}
YPA, XLABEL, OUT_STEM = _MODES[_args.mode]
COPY_TO_PAPER = _args.paper and _args.mode == 'week'

# ---- budget knob (K-crossover), MEDIC per-week budget ---------------------- #
kc = json.load(open(CR / 'medic_k_crossover.json'))
# narrow line = shipped BBSE budget curve if available, else legacy RLLS sweep
_bbse_kc = CR / 'medic_k_crossover_bbse_repro.json'
kcn = json.load(open(_bbse_kc)) if _bbse_kc.exists() else kc
narrow_x = [x * YPA for x in kcn['narrow']['labels_wk']]; narrow_y = kcn['narrow']['fq_f1']
narrow_K = kcn['narrow']['K']
_kw = kcn if ('wide' in kcn and kcn is not kc) else kc  # ∝BBSE wide if available
wide_x = [x * YPA for x in _kw['wide']['labels_wk']]; wide_y = _kw['wide']['fq_f1']
UNTOUCHED = 0.625                                # full-FQ untouched anchor (W16 static)

# ---- retrain-from-scratch, weekly cadence (flows/event == flows/week) ------ #
rc = json.load(open(CR / 'retrain_budget_curve.json'))
pb = rc['per_budget']; Ns = sorted(int(k) for k in pb)
rx = [pb[str(k)]['mean_train_rows_per_event'] * YPA for k in Ns]   # yearly labels/app
ry = [pb[str(k)]['fq_macro_f1'] for k in Ns]
ORACLE_X, ORACLE_Y = 5_317_227 * YPA, 0.935  # full week ~5.3M/wk; corrected oracle FQ (oracle_corrected_repro.json)

# ---- full-network fine-tune (budget-matched to MEDIC operating point) ------- #
# MEDIC operating budget = K=2 ~= 122 labels/week (k2_config_decision_repro.json).
FT_BUDGET_WK = 122.0 * YPA
ft = json.load(open(CR / 'budget_matched_retrain_w16_repro.json'))
FT_Y = ft['final_quarter']                       # ~0.698
FT_IS_CURVE = FT_CURVE_JSON.exists()
if FT_IS_CURVE:
    ftc = json.load(open(FT_CURVE_JSON))
    ftpb = ftc['per_budget']; ftNs = sorted(int(k) for k in ftpb)
    ftx = [ftpb[str(k)]['mean_train_rows_per_event'] * YPA for k in ftNs]
    fty = [ftpb[str(k)]['fq_macro_f1'] for k in ftNs]

# ---- single-budget POINT methods (labels/week, FQ) ------------------------- #
t5x = json.load(open(CR / 'table5_error_bars_extra_repro.json'))['eval_bootstrap']
# ~5k labels/yr / 52 ~= 96 labels/week
POINT_METHODS = [
    ('Open-set-triggered', 96.0 * YPA, t5x['Open-set']['fq'], '^', '#d35400'),
    ('Prototype',          96.0 * YPA, t5x['Prototype']['fq'], 'D', '#c39bd3'),
]

# ---- 0-label (label-free) methods: FQ only, no budget ---------------------- #
t5 = json.load(open(CR / 'table5_error_bars_repro.json'))['eval_bootstrap']
LABEL_FREE = [
    ('AdaBN',          t5x['AdaBN']['fq']),
    ('TENT',           t5x['TENT']['fq']),
    ('CoTTA',          t5['CoTTA']['fq']),
    ('DANN',           t5['DANN']['fq']),
    ('Self-training',  t5['Self-training']['fq']),
    ('DroidEvolver++', t5['DroidEvolver++']['fq']),
    ('UniAlign',       t5['UniAlign']['fq']),
]

# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(5.4, 3.7))

# Static reference line
ax.axhline(UNTOUCHED, color='#c0392b', ls=':', lw=1.2, label=f'Static {UNTOUCHED:.3f}')

# MEDIC family (the budget knob), each on its native labels/week axis
ax.plot(narrow_x, narrow_y, '-o', color='#145a32', lw=1.6, ms=4, label='MEDIC - degraded apps (ours)')
ax.plot(wide_x, wide_y, '-s', color='#16a085', lw=1.4, ms=4, label='MEDIC - all apps (ours)')
# K annotations: staggered offsets (dx_pts, dy_pts, ha) so adjacent labels on
# the flattening narrow curve (esp. K=10 at x~171 and K=25 at x~370) never touch.
K_LABEL = {1: 'K=1', 2: 'K=2', 5: 'K=5 (operating)', 10: 'K=10', 25: 'K=25'}
K_OFF = {1: (-3, 9, 'right'), 2: (-7, 13, 'right'), 5: (0, 10, 'center'),
         10: (-5, 11, 'right'), 25: (7, 9, 'left')}
for k, b, yv in zip(narrow_K, narrow_x, narrow_y):
    if k == 5:                                   # operating point
        ax.plot([b], [yv], 'o', color='#145a32', ms=9, mfc='none', mew=1.6, zorder=7)
    if k in K_LABEL:
        dx, dy, ha = K_OFF[k]
        ax.annotate(K_LABEL[k], (b, yv), textcoords='offset points', xytext=(dx, dy),
                    ha=ha, fontsize=6.0 if k == 5 else 5.8, color='#145a32',
                    fontweight='bold' if k == 5 else 'normal')

# retrain from scratch + full-data oracle endpoint
ax.plot(rx, ry, '-o', color='#8e44ad', lw=1.8, ms=5, zorder=5, label='Retrain from scratch (weekly)')
ax.plot([rx[-1], ORACLE_X], [ry[-1], ORACLE_Y], '--', color='#8e44ad', lw=1.2, alpha=0.7)
ax.plot([ORACLE_X], [ORACLE_Y], '*', color='#7f8c8d', ms=12, zorder=6,
        label=f'Retrain, full week (oracle) {ORACLE_Y:.3f}')
for xi, yi, n in zip(rx, ry, Ns):
    if n in (500, 2000):
        ax.annotate(f'{n:,}/app/wk', (xi, yi), textcoords='offset points', xytext=(3, -11),
                    ha='left', fontsize=5.6, color='#5b2c6f')

# full-network fine-tune: curve if the sweep json exists, else the budget-matched point
if FT_IS_CURVE:
    ax.plot(ftx, fty, '-v', color='#e67e22', lw=1.6, ms=4.5, zorder=5,
            label='Full-network fine-tune')
else:
    ax.plot([FT_BUDGET_WK], [FT_Y], 'v', color='#e67e22', ms=9, zorder=6,
            markeredgecolor='k', markeredgewidth=0.4,
            label=f'Full-network fine-tune {FT_Y:.3f}')

# other single-budget point methods
for name, bx, by, mk, col in POINT_METHODS:
    ax.plot([bx], [by], mk, color=col, ms=8, zorder=6,
            markeredgecolor='k', markeredgewidth=0.4, label=f'{name} {by:.3f}')

ax.set_xscale('log')
ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps)')
ax.set_ylim(0.14, 0.97)   # top raised so the retrain-full-week oracle star (y=0.935) is visible
ax.grid(alpha=0.3, which='both')

# --------------------------------------------------------------------------- #
# Label-free (0 labels) methods.  On a log axis 0 labels is -inf, so we draw
# them at x = 1 (10^0) as a dedicated leftmost column, annotated "0 labels".
# --------------------------------------------------------------------------- #
STRIP_X = 1.0 * YPA                      # label-free column, scaled with the axis
ax.set_xlim(0.5 * YPA, ORACLE_X * 3)

ax.text(STRIP_X, 0.855, '0 labels', ha='center', va='top',
        fontsize=6.0, color='0.35', style='italic')

# markers sit at their true FQ on the x=1 column; the text labels are spread out
# so they never stack (the six ~0.55-0.64 methods otherwise pile on top of each
# other). The near-0.6 cluster is spread on a FIXED gap centered on its own mean;
# any far-below outlier (DroidEvolver++, ~0.15) keeps its true height.
lf_sorted = sorted(LABEL_FREE, key=lambda t: t[1])
hi = [(n, fq) for n, fq in lf_sorted if fq >= 0.30]   # the crowded ~0.6 cluster
lo = [(n, fq) for n, fq in lf_sorted if fq < 0.30]    # isolated low outlier(s)
GAP = 0.050                                            # vertical text spacing (data units)
# Park the text block in the EMPTY lower-left quadrant (below the static line and
# the Prototype diamond at y~0.62) with leader lines up to the true-FQ markers,
# so the long method names never run into the diamond, the static line, or the
# MEDIC curves. Markers stay at their real FQ on the x=1 column.
center = 0.43
placed = [((n, fq), center + (i - (len(hi) - 1) / 2.0) * GAP)
          for i, (n, fq) in enumerate(hi)]
placed += [((n, fq), fq) for n, fq in lo]
for (name, fq), ty in placed:
    ax.plot([STRIP_X], [fq], 'o', color='0.45', ms=3.2, zorder=4)
    # labels sit to the RIGHT of the x=1 marker, in the empty gap before the
    # MEDIC curves (~18 labels/yr/app), so they never collide with the y-axis.
    ax.annotate(f'{name} {fq:.3f}', xy=(STRIP_X, fq), xytext=(STRIP_X * 1.7, ty),
                ha='left', va='center', fontsize=5.4, color='0.3',
                arrowprops=dict(arrowstyle='-', color='0.7', lw=0.4,
                                shrinkA=1.5, shrinkB=1.0))
# one legend proxy for the whole column
ax.plot([], [], 'o', color='0.45', ms=3.2, label='label-free (0 labels)')

ax.set_xlabel(XLABEL)

ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.20), ncol=3,
          frameon=False, handlelength=1.6, columnspacing=1.1, fontsize=6.2)
plt.tight_layout()

out_png = ROOT / f'figs_repro/{OUT_STEM}.png'
out_pdf = ROOT / f'figs_repro/{OUT_STEM}.pdf'
for p in (out_png, out_pdf):
    os.makedirs(p.parent, exist_ok=True)
    fig.savefig(p, dpi=200, bbox_inches='tight'); print('->', os.path.relpath(p, ROOT))

# copy to paper/figs only for the shipped week mode (variants stay in figs_repro/)
import shutil, time
if COPY_TO_PAPER:
    for src, dstname in ((out_png, f'{OUT_STEM}.png'), (out_pdf, f'{OUT_STEM}.pdf')):
        dst = ROOT / 'paper/figs' / dstname
        for attempt in range(5):
            try:
                os.makedirs(dst.parent, exist_ok=True)
                shutil.copyfile(src, dst)
                print('copied ->', os.path.relpath(dst, ROOT))
                break
            except Exception as e:
                print(f'copy attempt {attempt} failed: {e}; retrying'); time.sleep(1.0)
        else:
            print('FAILED to copy', dstname)
else:
    print(f'(mode={_args.mode}) figs_repro only; paper/figs untouched')

print('FT_IS_CURVE =', FT_IS_CURVE, '(point until', os.path.relpath(FT_CURVE_JSON, ROOT), 'lands)')
