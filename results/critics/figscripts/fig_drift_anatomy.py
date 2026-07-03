#!/usr/bin/env python
"""F1 'Anatomy of drift' -- per-class decomposition of the year-long decay.

Addresses Critic A Finding 1 (and Finding 7's asynchrony point): the paper's
"decay = accumulation of abrupt per-class jumps" claim is a ~77% dominant-mode
claim, not a universal one.  This figure turns that into a measured, defensible
decomposition: a heatmap of all 133 degraded-class trajectories grouped into
abrupt / gradual / transient, plus the step-week histogram (asynchrony + the
week-50 holiday cluster) and the CDF of fitted transition widths.

Data sources (no invented numbers):
  - figs/isolation_w16/isolation_scores_cache.npz   (F1_true[53wk,180cls], Ntrue, f1_ref)
    Week-16 source model, forward weeks 17-52, class-weeks with N>=30.
  - results/critics/step_vs_ramp_fits.json          (critic A's per-class step/ramp/sigmoid
    fits: step_week, BIC step-vs-ramp, sigmoid 10-90% transition width)
    Fit script: jobs/5b35bc0b/tmp/step_vs_ramp.py.  NOTE: the changepoint search
    starts at the 3rd valid forward week, so classes that cliff immediately
    (wk 17-18) have step_week clamped to >=19.

Output: figs/critics/fig_drift_anatomy.png
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

ROOT = '/home/anatbr/students/noamshakedc/da4etc'

# ---------------------------------------------------------------- data
cache = np.load(f'{ROOT}/figs/isolation_w16/isolation_scores_cache.npz', allow_pickle=True)
wk = cache['week_nums']; F1 = cache['F1_true']; N = cache['Ntrue']; ref = cache['f1_ref']
fwd = wk >= 17
weeks = wk[fwd]; F1 = F1[fwd]; N = N[fwd]
drop = ref[None, :] - F1                      # per class-week F1 drop vs reference
present = (N >= 30) & np.isfinite(F1)

fits = json.load(open(f'{ROOT}/results/critics/step_vs_ramp_fits.json'))

# --- disjoint categories (rule stated in caption):
#   transient : after first breach (drop>0.15) the class is back within 0.15 of
#               ref in >60% of its remaining present weeks  -> dip, not teleport
#   gradual   : sigmoid 10-90% transition width >= 8 weeks (A's cut)
#   abrupt    : the rest (BIC prefers a single step for 102/133 overall)
def transient(c):
    v = present[:, c]; dr = drop[:, c]
    b = np.where(v & (dr > 0.15))[0]
    if len(b) == 0:
        return False
    after = v.copy(); after[:b[0] + 1] = False
    return after.sum() > 0 and ((dr <= 0.15) & after).sum() / after.sum() > 0.6

groups = {'abrupt': [], 'gradual': [], 'transient': []}
for r in fits:
    c = r['cls']
    if transient(c):
        groups['transient'].append(r)
    elif np.isfinite(r['trans_weeks_10_90']) and r['trans_weeks_10_90'] >= 8:
        groups['gradual'].append(r)
    else:
        groups['abrupt'].append(r)
for g in groups.values():
    g.sort(key=lambda r: (r['step_week'], -r['drop']))

n_step_bic = sum(r['step_wins'] for r in fits)
mass = np.array([r['drop'] for r in fits])
mass_step = mass[[r['step_wins'] for r in fits]].sum() / mass.sum()
tw = np.array([r['trans_weeks_10_90'] for r in fits if np.isfinite(r['trans_weeks_10_90'])])
sw_abrupt = np.array([r['step_week'] for r in groups['abrupt']])
sw_all = np.array([r['step_week'] for r in fits])

# ---------------------------------------------------------------- figure
plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8})
fig = plt.figure(figsize=(7.1, 4.3), dpi=150)
gs = GridSpec(2, 2, width_ratios=[1.65, 1.0], height_ratios=[1.0, 1.0],
              wspace=0.26, hspace=0.42, left=0.055, right=0.985, top=0.93, bottom=0.11)

# ---- (a) heatmap of all degraded-class trajectories, grouped -----------
axh = fig.add_subplot(gs[:, 0])
order = groups['abrupt'] + groups['gradual'] + groups['transient']
M = np.full((len(order), len(weeks)), np.nan)
for i, r in enumerate(order):
    c = r['cls']
    m = present[:, c]
    M[i, m] = np.clip(drop[m, c], 0, 1)
cmap = plt.get_cmap('inferno_r').copy()
cmap.set_bad('#d9d9d9')
im = axh.imshow(M, aspect='auto', cmap=cmap, norm=Normalize(0, 1),
                extent=[weeks[0] - .5, weeks[-1] + .5, len(order) - .5, -.5],
                interpolation='nearest')
# group separators + labels
n1, n2, n3 = len(groups['abrupt']), len(groups['gradual']), len(groups['transient'])
for y in (n1 - .5, n1 + n2 - .5):
    axh.axhline(y, color='w', lw=1.6)
    axh.axhline(y, color='k', lw=0.6)
lab = [('abrupt step (n=%d)' % n1, n1 / 2),
       ('gradual (n=%d)' % n2, n1 + n2 / 2),
       ('transient dip (n=%d)' % n3, n1 + n2 + n3 / 2)]
for txt, y in lab:
    axh.text(17.2, y, txt, ha='left', va='center', fontsize=6.8,
             bbox=dict(fc='white', ec='0.4', lw=0.5, alpha=0.9, pad=1.5))
# week-50 holiday cluster marker
axh.axvline(50, color='#4dd0e1', lw=0.9, ls=(0, (3, 2)))
axh.text(49.4, 1.0, 'wk 50', ha='right', va='top', fontsize=6.3, color='#00838f',
         bbox=dict(fc='white', ec='none', alpha=0.75, pad=1))
axh.set_xlabel('evaluation week (source = week 16)')
axh.set_ylabel('degraded classes (drop > 0.15), sorted by fitted step week')
axh.set_yticks([])
axh.set_title('(a) All %d degraded classes: %d/%d step-like by BIC (%.0f%% of lost-F1 mass)'
              % (len(order), n_step_bic, len(fits), 100 * mass_step), loc='left')
cb = fig.colorbar(im, ax=axh, fraction=0.035, pad=0.015)
cb.set_label(r'F1 drop vs reference week', fontsize=7)
cb.ax.tick_params(labelsize=6.5)

# ---- (b) step-week histogram: asynchrony + wk-50 cluster --------------
axb = fig.add_subplot(gs[0, 1])
bins = np.arange(18.5, 53.5, 1)
axb.hist(sw_all, bins=bins, color='#b0bec5', label='all degraded (n=%d)' % len(fits))
axb.hist(sw_abrupt, bins=bins, color='#37474f', label='abrupt-step group')
axb.axvspan(49.5, 52.5, color='#4dd0e1', alpha=0.25, lw=0)
axb.text(49.0, axb.get_ylim()[1] * .80, '13 cls step at wk 50\n(holiday lull;\npaper rules benign)',
         fontsize=6.0, ha='right', va='top', color='#00838f')
axb.set_xlabel('fitted step week')
axb.set_ylabel('classes')
axb.set_title('(b) Step weeks are asynchronous', loc='left')
axb.legend(frameon=False, loc='upper left')
axb.text(0.02, 0.60, 'earliest fittable\nstep week = 19', transform=axb.transAxes,
         fontsize=6.0, color='0.4')

# ---- (c) CDF of transition width ---------------------------------------
axc = fig.add_subplot(gs[1, 1])
s = np.sort(tw)
axc.step(s, np.arange(1, len(s) + 1) / len(s), where='post', color='#37474f', lw=1.4)
axc.set_xscale('log')
axc.set_xlim(max(s.min() * 0.8, 0.02), 42)
axc.set_ylim(0, 1)
for x, txt, xy in [(2, '%.0f%% complete\nwithin 2 wk' % (100 * (tw <= 2).mean()), (0.42, 0.80)),
                   (8, '%.0f%% take\n>= 8 wk' % (100 * (tw >= 8).mean()), (0.80, 0.36))]:
    axc.axvline(x, color='#c62828', lw=0.8, ls=':')
    axc.text(*xy, txt, fontsize=6.5, color='#c62828', transform=axc.transAxes)
axc.axvline(np.median(tw), color='0.5', lw=0.8)
axc.text(np.median(tw) * 0.86, 0.04, 'median %.1f wk' % np.median(tw),
         fontsize=6.5, rotation=90, ha='right', va='bottom', color='0.35')
axc.set_xlabel('sigmoid 10-90% transition width (weeks)')
axc.set_ylabel('CDF over degraded classes')
axc.set_title('(c) Transition widths', loc='left')

out = f'{ROOT}/figs/critics/fig_drift_anatomy.png'
fig.savefig(out)
print('wrote', out)
print('groups: abrupt %d, gradual %d, transient %d; BIC-step %d/%d (%.0f%% mass); '
      'width median %.2f, <=2wk %.2f, >=8wk %.2f; wk50 steps %d'
      % (n1, n2, n3, n_step_bic, len(fits), 100 * mass_step,
         np.median(tw), (tw <= 2).mean(), (tw >= 8).mean(), (sw_all == 50).sum()))
