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
# shipped narrow operating point = K=2, threshold mult=1.0
op = next((r for r in _all if r['K'] == 2 and abs(r['mult'] - 1.0) < 1e-9), None)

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
NARROW = '#145a32'; WIDE = '#16a085'; GREY = '#7f8c8d'; ORANGE = '#e67e22'
fig, ax = plt.subplots(figsize=(8.0, 4.4))
ax.axhline(0.625, color='#c0392b', ls=':', lw=1.2, zorder=1, label='Static 0.625')

# narrow: family of K-per-app lines (detection-threshold sweep per K) -------- #
_nk = sorted(narrow_klines)
_ngreens = plt.get_cmap('Greens')(np.linspace(0.35, 0.95, len(_nk)))
for _j, K in enumerate(_nk):
    axs, fys = narrow_klines[K]
    ax.plot(axs, fys, '-o', color=_ngreens[_j], lw=1.6, ms=4.5, zorder=4,
            label=f'MEDIC - degraded apps, K={K}')
if op is not None:                        # shipped narrow operating point (K=2, mult=1.0)
    ax.plot([op_x], [op['fq']], 'o', color=NARROW, ms=13, mfc='none', mew=2.0, zorder=6)

# wide: single propto-BBSE budget sweep (points = increasing overall budget) -- #
ax.plot(wide_nx, wide_ny, '-s', color='#2b6cb0', lw=1.8, ms=5.0, zorder=4,
        label='MEDIC - all apps ($\\propto$BBSE budget sweep)')
ax.plot([wide_apps], [wide_fq], 's', color='#2b6cb0', ms=13, mfc='none', mew=2.0, zorder=6)

# GLOBAL, label-USING method at x = 100% (updates every active app) ---------- #
ax.plot([100.0], [RETRAIN_FQ], '*', color=GREY, ms=17, zorder=6,
        label=f'Complete weekly retrain {RETRAIN_FQ:.3f}')

# LABEL-FREE methods update ZERO apps (no labels) -> x = 0 -------------------- #
lf = sorted(LABEL_FREE, key=lambda t: t[1])
ax.plot([0] * len(lf), [fq for _, fq in lf], 'o', color='0.45', ms=5, zorder=5,
        label='label-free (0 apps updated)')
# leader-line labels; on-scale methods spread around the cluster, off-scale noted
onscale = [(n, fq) for n, fq in lf if fq >= 0.52]
offscale = [(n, fq) for n, fq in lf if fq < 0.52]
GAP = 0.032; center = 0.610
placed = [((n, fq), center + (i - (len(onscale) - 1) / 2.0) * GAP)
          for i, (n, fq) in enumerate(onscale)]
for (name, fq), ty in placed:
    ax.annotate(f'{name} {fq:.3f}', xy=(0, fq), xytext=(-2.0, ty),
                ha='right', va='center', fontsize=6.8, color='0.3',
                arrowprops=dict(arrowstyle='-', color='0.72', lw=0.4, shrinkA=1.5, shrinkB=1.0))

ax.set_xlabel('Apps updated per week (% of active apps)')
ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps)')
ax.set_xlim(-26, 118)
ax.set_ylim(0.5, 1.0)
ax.grid(alpha=0.3, zorder=0)
from matplotlib.lines import Line2D
handles, labels = ax.get_legend_handles_labels()
handles += [Line2D([], [], marker='o', color=NARROW, mfc='none', mew=2.0, ms=11,
                   ls='none', label='degraded apps (shipped)'),
            Line2D([], [], marker='s', color='#2b6cb0', mfc='none', mew=2.0, ms=11,
                   ls='none', label='all apps (shipped)')]
ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.0),
          frameon=False, fontsize=7.2, ncol=1)
plt.tight_layout()

for ext in ('png', 'pdf'):
    p = ROOT / f'figs_repro/fig_kchoice_apps_updated.{ext}'
    fig.savefig(p, dpi=200, bbox_inches='tight'); print('->', os.path.relpath(p, ROOT))
for K in sorted(narrow_klines):
    axs, fys = narrow_klines[K]
    print(f'narrow K={K}: ' + ' '.join(f'{a:.0f}%/{f:.3f}' for a, f in zip(axs, fys)))
print(f'wide shipped {wide_apps:.1f}%@{wide_fq} | all-apps {ALL_APPS:.0f}: retrain {RETRAIN_FQ}')
