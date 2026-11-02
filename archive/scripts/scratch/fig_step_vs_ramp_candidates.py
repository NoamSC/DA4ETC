#!/usr/bin/env python
"""Expanded candidate grid for fig_step_vs_ramp: rank apps by DECISION CLARITY
(BIC gap between step and linear fits, plus transition width and drop size) and
render many clear-step and clear-ramp candidates to choose 4 step + 2 ramp from.
New-backbone data only; writes to figs_repro/ (never paper/)."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc/data_utils')
from cesnet_labels import load_label_mapping

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
DATASET_ROOT = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')

def fit_lin(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    return slope, intercept

# label map: load_label_mapping returns (name2idx, num_classes)
name2idx, _ = load_label_mapping(DATASET_ROOT)
idx2name = {v: k for k, v in name2idx.items()}

cache = np.load(ROOT / 'figs_repro/isolation_scores_cache.npz', allow_pickle=True)
wk = cache['week_nums']; F1 = cache['F1_true']; N = cache['Ntrue']; ref = cache['f1_ref']
fwd = wk >= 17
weeks = wk[fwd].astype(float); F1f = F1[fwd]; Nf = N[fwd]
present = (Nf >= 30) & np.isfinite(F1f)

fits = json.load(open(ROOT / 'figs_repro/step_vs_ramp_fits.json'))

# score decision clarity
for r in fits:
    r['bic_gap'] = r['bic_lin'] - r['bic_step']   # >0 step better, <0 linear/ramp better
    r['name'] = idx2name.get(r['cls'], str(r['cls']))

# clear STEP: step_wins, big positive gap, narrow transition, real drop, high ref
step_cand = [r for r in fits if r['step_wins'] and r['drop'] >= 0.25 and r['ref'] >= 0.7
             and r['trans_weeks_10_90'] <= 3 and np.sum(present[:, r['cls']]) >= 20]
step_cand.sort(key=lambda r: r['bic_gap'], reverse=True)

# clear RAMP: linear wins, big negative gap (linear much better), WIDE transition, real drop
ramp_cand = [r for r in fits if (not r['step_wins']) and r['drop'] >= 0.20 and r['ref'] >= 0.6
             and r['trans_weeks_10_90'] >= 6 and np.sum(present[:, r['cls']]) >= 20]
ramp_cand.sort(key=lambda r: r['bic_gap'])   # most negative first = clearest ramp

print("=== CLEAR STEP candidates (ranked by BIC gap lin-step, higher=clearer) ===")
for r in step_cand[:12]:
    print(f"  {r['name']:28s} gap={r['bic_gap']:7.1f} drop={r['drop']:.2f} "
          f"jump=wk{r['step_week']} trans={r['trans_weeks_10_90']:.1f}wk ref={r['ref']:.2f}")
print("=== CLEAR RAMP candidates (ranked by BIC gap, more negative=clearer ramp) ===")
for r in ramp_cand[:12]:
    slope, _ = fit_lin(weeks[present[:, r['cls']]], F1f[present[:, r['cls']], r['cls']])
    print(f"  {r['name']:28s} gap={r['bic_gap']:7.1f} drop={r['drop']:.2f} "
          f"slope={slope:+.3f}/wk trans={r['trans_weeks_10_90']:.1f}wk ref={r['ref']:.2f}")

# ---- render expanded grid: top 8 step + top 6 ramp ----
def panel(ax, r, kind):
    cls = r['cls']; mm = present[:, cls]
    x = weeks[mm]; y = F1f[mm, cls]
    ax.plot(np.r_[16, x], np.r_[ref[cls], y], '-', color='#333', lw=0.8, alpha=0.5)
    ax.plot(np.r_[16, x], np.r_[ref[cls], y], 'o', color='#333', ms=2.0)
    sw, pre, post = r['step_week'], r['step_pre'], r['step_post']
    ax.plot([x.min(), sw, sw, x.max()], [pre, pre, post, post], '-',
            color='#d1495b', lw=1.8 if kind == 'step' else 1.0,
            alpha=1.0 if kind == 'step' else 0.6)
    slope, intercept = fit_lin(x, y)
    ax.plot([x.min(), x.max()], [slope*x.min()+intercept, slope*x.max()+intercept],
            '--', color='#2e6f95', lw=1.8 if kind == 'ramp' else 1.0,
            alpha=1.0 if kind == 'ramp' else 0.6)
    tag = f"STEP wk{sw}" if kind == 'step' else f"RAMP {slope:+.3f}/wk"
    ax.set_title(f"{r['name'][:22]}\n{tag} | gap {r['bic_gap']:+.0f} drop {r['drop']:.2f}",
                 fontsize=6.3)
    ax.set_ylim(-0.05, 1.05); ax.set_xlim(15, 53); ax.grid(True, alpha=0.25, lw=0.4)
    ax.tick_params(labelsize=6)

n_step, n_ramp = 8, 6
plt.rcParams.update({'font.size': 7})
fig, axes = plt.subplots(4, 4, figsize=(12, 10))
axes = axes.ravel()
for ax in axes:
    ax.axis('off')
i = 0
for r in step_cand[:n_step]:
    axes[i].axis('on'); panel(axes[i], r, 'step'); i += 1
for r in ramp_cand[:n_ramp]:
    axes[i].axis('on'); panel(axes[i], r, 'ramp'); i += 1
fig.suptitle('fig_step_vs_ramp CANDIDATES - new backbone | top-left 8 = clear STEP, next 6 = clear RAMP | '
             'red=step fit, blue dashed=ramp fit', fontsize=9)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = ROOT / 'figs_repro/fig_step_vs_ramp_CANDIDATES.png'
fig.savefig(out, dpi=170, bbox_inches='tight')
print('wrote', out)

# recommended clear 4 step + 2 ramp -- clarity-first but with an onset spread
byname = {r['name']: r for r in fits}
PROP_STEP = ['docker-registry', 'sukl-erecept', 'airbank-ib', 'mozilla-token']  # jumps wk27/29/34/47
PROP_RAMP = ['avast', 'apple-weather']
prop = [(byname[n], 'step') for n in PROP_STEP] + [(byname[n], 'ramp') for n in PROP_RAMP]
plt.rcParams.update({'font.size': 8})
fig2, ax2 = plt.subplots(2, 3, figsize=(7.1, 3.8), sharey=True)
for ax, (r, kind) in zip(ax2.ravel(), prop):
    panel(ax, r, kind)
for ax in ax2[-1, :]:
    ax.set_xlabel('time [weeks]')
for ax in ax2[:, 0]:
    ax.set_ylabel('per-application $F_1$')
fig2.suptitle('fig_step_vs_ramp PROPOSED (new backbone): 4 clear step + 2 clear ramp', fontsize=9)
fig2.tight_layout(rect=[0, 0, 1, 0.96])
out2 = ROOT / 'figs_repro/fig_step_vs_ramp_PROPOSED.png'
fig2.savefig(out2, dpi=200, bbox_inches='tight')
print('wrote', out2)
print("\n=== RECOMMENDED (clearest): 4 step + 2 ramp ===")
print(" step:", PROP_STEP)
print(" ramp:", PROP_RAMP)
