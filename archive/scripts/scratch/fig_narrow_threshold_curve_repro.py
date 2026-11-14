#!/usr/bin/env python
"""Aggregate the narrow detection-threshold sweep (part files from the SLURM array)
and render the apps-updated figure with MEDIC-narrow as a CURVE:
  x = apps updated per week (driven by the BBSE detection threshold)
  y = final-quarter macro-F1 (all 180 apps)
Higher threshold -> fewer apps corrected/week -> lower-left; the shipped operating
point (mult=1.0, ~61 apps, FQ 0.735) is marked. MEDIC-wide's shipped point
(~142 apps, FQ 0.786) is shown for reference (from kchoice_apps_updated_repro.json).
Writes results/critics_repro/narrow_threshold_sweep_repro.json (aggregated) and
figs_repro/fig_kchoice_apps_updated.{png,pdf}.
"""
import json, os, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
CR = ROOT / 'results/critics_repro'
PARTS = CR / 'narrow_kthr_parts'

# ---- narrow as a FAMILY of K-per-app lines (threshold sweep per K) ---------- #
_np = sorted(glob.glob(str(PARTS / 'mult_*.json')))
if not _np:
    raise SystemExit(f'no part files in {PARTS} yet (array still running?)')
_all = [r for p in _np for r in json.load(open(p))['rows']]
# merge the large-K high-threshold extension (K=20,50,100 at ~5-15% of apps)
_all += [r for p in sorted(glob.glob(str(CR / 'narrow_kthr_bigk_parts' / '*.json')))
         for r in json.load(open(p))['rows']]
narrow_klines = {}   # K -> (apps[], fq[]) sorted by apps, saturated-dedup
for K in sorted({r['K'] for r in _all}):
    rws = sorted((r for r in _all if r['K'] == K), key=lambda r: r['apps_per_week'])
    ded = []
    for r in rws:
        if ded and abs(r['apps_per_week'] - ded[-1]['apps_per_week']) < 1e-6:
            continue
        ded.append(r)
    narrow_klines[K] = ([r['apps_per_week'] for r in ded], [r['fq'] for r in ded])
# shipped degraded-apps operating point = K=5, threshold mult=1.0
op = next((r for r in _all if r['K'] == 5 and abs(r['mult'] - 1.0) < 1e-9), None)

# ---- wide = single OVERALL-BUDGET sweep; per-app split is propto-BBSE -------- #
# (all-apps has no per-app K knob: you pick a total budget, BBSE decides the split)
kw = json.load(open(CR / 'kchoice_apps_updated_repro.json'))
wide_apps = kw['wide']['apps_per_week']; wide_fq = kw['wide']['fq']   # shipped propto-BBSE (B=900)
wb = json.load(open(CR / 'wide_apps_per_budget_repro.json'))
wrows = sorted((r for r in wb['rows'] if r['fq'] is not None), key=lambda r: r['apps_per_week'])
wide_nx = [r['apps_per_week'] for r in wrows]
wide_ny = [r['fq'] for r in wrows]

# ---- "all apps" x for GLOBAL methods (they update the whole model each week) - #
# = mean number of distinct apps present per week (weeks 17-52).
INF = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'
def _apps_present(w):
    d = np.load(INF / f'WEEK-2022-{w:02d}.npz'); return len(np.unique(d['true_labels']))
ALL_APPS = float(np.mean([_apps_present(w) for w in range(17, 53)]))
print(f'all-apps (mean present/wk) = {ALL_APPS:.1f}')

# x-axis is now % of active apps updated each week (all-apps = 100%).
SC = 100.0 / ALL_APPS
wide_apps *= SC
op_x = op['apps_per_week'] * SC if op is not None else None
narrow_klines = {K: ([x * SC for x in ax_], fy) for K, (ax_, fy) in narrow_klines.items()}
wide_nx = [x * SC for x in wide_nx]

# global methods: update ALL apps every week. FQ from the shipped Table III JSONs.
t5 = json.load(open(CR / 'table5_error_bars_repro.json'))['eval_bootstrap']
t5x = json.load(open(CR / 'table5_error_bars_extra_repro.json'))['eval_bootstrap']
def _fq(name):
    return (t5.get(name) or t5x.get(name))['fq']
RETRAIN_FQ = 0.935
FT_FQ = json.load(open(CR / 'budget_matched_retrain_w16_repro.json'))['final_quarter']
LABEL_FREE = [(k, _fq(k)) for k in
              ['DANN', 'AdaBN', 'Self-training', 'UniAlign', 'TENT', 'CoTTA', 'DroidEvolver++']]

# --------------------------------------------------------------------------- #
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 10, 'legend.fontsize': 7.6,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5})
from matplotlib.lines import Line2D
NARROW = '#145a32'; GREY = '#7f8c8d'; TEAL = '#16a085'
fig, ax = plt.subplots(figsize=(8.0, 4.4))
ax.axhline(0.625, color='#c0392b', ls=':', lw=1.2, zorder=1)

# narrow: family of K-per-app lines (detection-threshold sweep per K) -------- #
# Each K gets a DISTINCT hue + marker + linestyle so the lines never blur into
# one another. K=5 (shipped) stays bold + dark green as the reference member.
_nk = sorted(narrow_klines)
# sequential-green palette so the K family reads as one MEDIC group (the paper's
# green "ours" identity); the shipped K=5 stays the bold dark-green reference,
# the other K's fan out light->dark green. Distinct markers/linestyles keep the
# lines separable without leaving the green family.
_MARK = {1: 'v', 2: '^', 5: 'o', 10: 's', 20: 'D', 50: 'P', 100: 'X'}
_LSTY = {1: ':', 2: '-.', 5: '-', 10: '--', 20: '-', 50: '--', 100: '-.'}
_greens = plt.cm.Greens
_non5 = [k for k in _nk if k != 5]
_KSTYLE = {5: (NARROW, _MARK[5], _LSTY[5])}
for _i, _k in enumerate(_non5):
    _c = _greens(0.32 + 0.5 * (_i / max(len(_non5) - 1, 1)))
    _KSTYLE[_k] = (_c, _MARK.get(_k, 'o'), _LSTY.get(_k, '-'))
narrow_handles = []
for K in _nk:
    axs, fys = narrow_klines[K]
    col, mk, ls = _KSTYLE.get(K, ('#7f7f7f', 'o', '-'))
    if K == 5:
        h, = ax.plot(axs, fys, marker=mk, ls=ls, color=col, lw=2.6, ms=5.5, zorder=6,
                     label='MEDIC (degraded apps), K=5 (shipped)')
    else:
        h, = ax.plot(axs, fys, marker=mk, ls=ls, color=col, lw=1.5, ms=4.0,
                     alpha=0.95, zorder=4, label=f'MEDIC (degraded apps), K={K}')
    narrow_handles.append(h)
if op is not None:                        # shipped degraded-apps operating point (K=5, mult=1.0)
    ax.plot([op_x], [op['fq']], 'o', color=NARROW, ms=14, mfc='none', mew=2.2, zorder=7)
    ax.annotate('K=5 operating point', (op_x, op['fq']), textcoords='offset points',
                xytext=(0, 26), ha='center', fontsize=7.5, color=NARROW, fontweight='bold')

# wide: single propto-BBSE budget sweep (points = increasing overall budget) -- #
wide_h, = ax.plot(wide_nx, wide_ny, '-s', color=TEAL, lw=2.0, ms=6.0, zorder=5,
                  label='MEDIC (all apps, $\\propto$BBSE budget sweep)')
# snap the highlight to the sweep's shipped marker so the ring sits on an actual point
_wi = min(range(len(wide_nx)), key=lambda i: abs(wide_nx[i] - wide_apps))
wsq_x, wsq_y = wide_nx[_wi], wide_ny[_wi]
ax.plot([wsq_x], [wsq_y], 's', color=TEAL, ms=14, mfc='none', mew=2.2, zorder=7)
ax.annotate('all-apps operating point', (wsq_x, wsq_y), textcoords='offset points',
            xytext=(20, -20), ha='left', va='top', fontsize=7.5, color=TEAL, fontweight='bold')

# GLOBAL, label-USING method at x = 100% (updates every active app) ---------- #
retrain_h, = ax.plot([100.0], [RETRAIN_FQ], '*', color=GREY, ms=18, zorder=6,
                     markeredgecolor='k', markeredgewidth=0.5,
                     label=f'Complete weekly retrain {RETRAIN_FQ:.3f}')

# LABEL-FREE / UDA methods update ZERO apps (no labels) -> x = 0 -------------- #
# Subordinate to MEDIC: muted-but-distinct colors, direct labels, no legend clutter.
lf = sorted(LABEL_FREE, key=lambda t: t[1])
LF_COL = '0.35'
ax.plot([0] * len(lf), [fq for _, fq in lf], 'o', color=LF_COL, ms=5, zorder=5)
lf_h = Line2D([], [], marker='o', color=LF_COL, ls='none', ms=5,
              label='Label-free / UDA (0 apps updated)')
GAP = 0.032; center = 0.610
placed = [((n, fq), center + (i - (len(lf) - 1) / 2.0) * GAP)
          for i, (n, fq) in enumerate(lf)]
for (name, fq), ty in placed:
    ax.annotate(f'{name} {fq:.3f}', xy=(0, fq), xytext=(-2.0, ty),
                ha='right', va='center', fontsize=6.8, color='0.25',
                arrowprops=dict(arrowstyle='-', color='0.72', lw=0.4, shrinkA=1.5, shrinkB=1.0))

ax.set_xlabel('Apps updated per week (% of active apps)')
ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps)')
ax.set_xlim(-26, 118)
ax.set_ylim(0.5, 1.0)
ax.grid(alpha=0.3, zorder=0)

# ---- legend: MEDIC variants first, then retrain reference, then label-free -- #
static_h = Line2D([], [], color='#c0392b', ls=':', lw=1.2, label='Static 0.625')
# order narrow K-lines with the shipped K=5 first, rest ascending
_order = [5] + [k for k in _nk if k != 5]
narrow_by_K = dict(zip(_nk, narrow_handles))
ordered = ([narrow_by_K[k] for k in _order] + [wide_h] +
           [retrain_h] + [lf_h, static_h])
ax.legend(handles=ordered, loc='upper center', bbox_to_anchor=(0.5, -0.20), ncol=3,
          frameon=False, handlelength=1.6, columnspacing=1.1, fontsize=6.2)
plt.tight_layout()

import shutil
p = ROOT / 'figs_repro/fig_kchoice_apps_updated.png'
fig.savefig(p, dpi=200, bbox_inches='tight'); print('->', os.path.relpath(p, ROOT))
dst = ROOT / 'paper/figs/fig_kchoice_apps_updated.png'
os.makedirs(dst.parent, exist_ok=True); shutil.copyfile(p, dst)
print('copied ->', os.path.relpath(dst, ROOT))
for K in sorted(narrow_klines):
    axs, fys = narrow_klines[K]
    print(f'narrow K={K}: ' + ' '.join(f'{a:.0f}%/{f:.3f}' for a, f in zip(axs, fys)))
print(f'wide shipped {wide_apps:.1f}%@{wide_fq} | all-apps {ALL_APPS:.0f}: retrain {RETRAIN_FQ}')
