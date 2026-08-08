#!/usr/bin/env python
"""kchoice variant: x-axis = HOW MANY APPS WERE UPDATED THIS WEEK (mean over
weeks 17-52), y = final-quarter macro-F1. Shows MEDIC-narrow's localization:
narrow buys labels only for currently-FLAGGED apps (a near-constant ~detector
set, independent of K), so it sits at a LOW apps-updated x; MEDIC-wide spreads
its budget proportional to the BBSE distribution, so the number of distinct apps
it touches GROWS with budget -> narrow is to the LEFT of wide at matched FQ.

Reuses the shipped repair machinery for both counts (NO LR refit -- just replays
the per-week buy/flag step and counts distinct apps):
  narrow apps/wk = mean_w |{c currently flagged and >=15 present}|   (repair_core)
  wide   apps/wk = mean_w |unique(true labels of the current-week ∝BBSE buy)|
FQ values come from the shipped curves in medic_k_crossover_bbse_repro.json.
Writes figs_repro/fig_kchoice_apps_updated.{png,pdf} + a small numbers JSON.
"""
import os, sys, json, time
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))
os.environ.setdefault('REPAIR_INF_DIR', str(ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'))
os.environ.setdefault('JR_REF_WEEK', '16')
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import flat_bbse_repair as FB
import flat_perapp_repair as FP
import repair_core as rc

CR = ROOT / 'results/critics_repro'
REF = rc.REF_WEEK; FQ = rc.FQ_START
WEEKS = list(range(17, 53))
WIDE_BUDGET = 900          # shipped MEDIC-wide operating budget (Table III, FQ 0.786)
WIDE_FQ = 0.786            # shipped wide final-quarter macro-F1
NARROW_FQ = 0.735          # shipped narrow (K=2) final-quarter macro-F1

# ---- shared cache (embeddings+labels per week) + BBSE buy fn ---------------- #
print('[cache] loading weeks ...', flush=True); t0 = time.time()
allw = sorted(set([REF] + list(range(REF, 53))))
cache = FP.build_cache(allw)
pred_by_week = {w: FB.frozen_preds(w) for w in allw}
pi_bbse = {w: FB.bbse_prior(cache[REF][1], pred_by_week[REF], pred_by_week[w]) for w in allw}
buy_fn = FB.make_bbse_buy(pi_bbse, True, pred_by_week)
print(f'[cache] {len(cache)} weeks in {time.time()-t0:.0f}s', flush=True)

def apps_per_week_wide(B):
    """Mean over weeks 17-52 of distinct true apps touched by the ∝BBSE buy at
    budget B (no LR fit -- just replay the buy step)."""
    return float(np.mean([len(np.unique(cache[w][1][buy_fn(cache, w, B, rc.SEL_SEED)]))
                          for w in WEEKS]))

# ---- WIDE (shipped, B=900): distinct apps touched by the ∝BBSE buy ---------- #
wide_apps = apps_per_week_wide(WIDE_BUDGET)
print(f'  wide (B={WIDE_BUDGET}) apps/wk={wide_apps:.1f}', flush=True)

# ---- NARROW (shipped, K=2): currently-flagged, >=15-present apps per week ---- #
panel = rc.load_panel()
narrow_napps_wk = [len([c for c in range(rc.N_CLASSES)
                        if rc.is_flagged(panel, w, c) and (cache[w][1] == c).sum() >= 15])
                   for w in WEEKS]
narrow_apps = float(np.mean(narrow_napps_wk))
print(f'  narrow apps/wk={narrow_apps:.1f} (flagged & >=15 present)', flush=True)

out = {'weeks': [WEEKS[0], WEEKS[-1]],
       'narrow': {'config': 'K=2', 'apps_per_week': narrow_apps, 'fq': NARROW_FQ},
       'wide':   {'config': f'B={WIDE_BUDGET}', 'apps_per_week': wide_apps, 'fq': WIDE_FQ},
       'narrow_apps_per_week_byweek': narrow_napps_wk}
json.dump(out, open(CR / 'kchoice_apps_updated_repro.json', 'w'), indent=2)

# --------------------------------------------------------------------------- #
# Two shipped operating points: narrow updates far fewer apps than wide.
# --------------------------------------------------------------------------- #
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 10, 'legend.fontsize': 8.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5})
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.axhline(0.625, color='#c0392b', ls=':', lw=1.2, label='Static 0.625')

ax.plot([narrow_apps], [NARROW_FQ], 'o', color='#145a32', ms=12, zorder=5,
        label='MEDIC-narrow (K=2)')
ax.plot([wide_apps], [WIDE_FQ], 's', color='#16a085', ms=12, zorder=5,
        label='MEDIC-wide (shipped)')

# connector + delta annotation making the "fewer apps" gap explicit
ax.annotate('', xy=(wide_apps, WIDE_FQ), xytext=(narrow_apps, NARROW_FQ),
            arrowprops=dict(arrowstyle='->', color='0.55', lw=1.2, ls='--',
                            shrinkA=9, shrinkB=9))
ax.annotate(f'{narrow_apps:.0f} apps/wk', (narrow_apps, NARROW_FQ),
            textcoords='offset points', xytext=(0, -16), ha='center',
            fontsize=8.5, color='#145a32', fontweight='bold')
ax.annotate(f'{wide_apps:.0f} apps/wk', (wide_apps, WIDE_FQ),
            textcoords='offset points', xytext=(0, 12), ha='center',
            fontsize=8.5, color='#16a085', fontweight='bold')
ax.annotate(f'{wide_apps/narrow_apps:.1f}$\\times$ more apps\nfor +{WIDE_FQ-NARROW_FQ:.3f} $F_1$',
            ((narrow_apps + wide_apps) / 2, (NARROW_FQ + WIDE_FQ) / 2),
            textcoords='offset points', xytext=(6, -20), ha='left',
            fontsize=8, color='0.35')

ax.set_xlabel('Apps updated per week')
ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps)')
ax.set_xlim(0, wide_apps * 1.25)
ax.set_ylim(0.60, 0.82)
ax.grid(alpha=0.3)
ax.legend(loc='lower right', frameon=False)
plt.tight_layout()

for ext in ('png', 'pdf'):
    p = ROOT / f'figs_repro/fig_kchoice_apps_updated.{ext}'
    fig.savefig(p, dpi=200, bbox_inches='tight'); print('->', os.path.relpath(p, ROOT))
print(f'narrow {narrow_apps:.1f} apps @ {NARROW_FQ} | wide {wide_apps:.1f} apps @ {WIDE_FQ}'
      f'  ({wide_apps/narrow_apps:.1f}x)')
