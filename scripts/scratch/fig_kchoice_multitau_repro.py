#!/usr/bin/env python
"""fig8 (kchoice) variant: MEDIC-narrow FQ-vs-budget curves at SEVERAL detection
thresholds tau. Higher tau -> fewer flagged app-weeks -> fewer labels AND less repair,
so each tau gives its own narrow K-sweep curve. Re-thresholds the RLLS panel by shifting
the stored (shifted) residual by (thr0 - tau); flag <=> raw residual > tau. New backbone
(clip+mask, W16), FQ weeks 41-52, all-180 macro-F1. Writes figs_repro/ + results/critics_repro/.
"""
import os, sys, json
from pathlib import Path
import numpy as np
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts'/'analysis')); sys.path.insert(0, str(ROOT/'scripts'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import repair_core as rc
import medic_fullrlls_maintenance as MM
import medic_k_crossover as KC
from joblib import Parallel, delayed

N = rc.N_CLASSES; REF = rc.REF_WEEK; FQ = rc.FQ_START
FQ_WEEKS = list(range(FQ, 53))          # 41..52  (scoring)
FWD_WEEKS = list(range(REF + 1, 53))    # 17..52  (label accounting)
TAUS = [0.10, 0.15, 0.22, 0.30]         # 0.10 = current operating point; higher = stricter
KS = [1, 2, 5, 10, 25]

ctx = rc.build_context(quick=False)
bbse = ctx['panel']
nbbse = sum(len(bbse['flagged_weeks'][c]) for c in range(N))
base_panel, nfl0, thr0 = MM.build_rlls_panel(bbse, nbbse)
print(f'[base] thr0={thr0:.4f} nfl0={nfl0}', flush=True)

src, slab = ctx['src_emb'], ctx['src_lab']
rng = np.random.default_rng(7); vm = np.zeros(len(slab), bool)
for cc in np.unique(slab):
    ii = np.where(slab == cc)[0]
    vm[ii[rng.choice(len(ii), min(80, len(ii)), replace=False)]] = True
Xval, yval = src[vm].astype(np.float32), slab[vm].astype(np.int64)

def panel_at_tau(tau):
    p = dict(base_panel)
    p['R'] = base_panel['R'] + (thr0 - tau)     # flag <=> raw residual > tau
    p['flagged_weeks'] = {cc: [w for w in base_panel['fwd_all'] if rc.is_flagged(p, w, cc)]
                          for cc in range(N)}
    return p

out = {}
for tau in TAUS:
    p = panel_at_tau(tau)
    tot_fwd = sum(sum(1 for w in p['flagged_weeks'][cc] if w in FWD_WEEKS) for cc in range(N))
    curve = []
    for K in KS:
        cap_log = {'held': [], 'bank': []}
        mpacks = [MM.pack_of(KC.prep_targeted_K(p, w, ctx, K, cap_log)) for w in FQ_WEEKS]
        mres = Parallel(n_jobs=14, backend='loky')(
            delayed(KC.medic_worker)(pk, Xval, yval, 200) for pk in mpacks)
        mfq = float(np.mean([v for _, v in mres]))
        lwk = K * tot_fwd / 36.0
        curve.append({'K': K, 'fq': mfq, 'labels_wk': lwk})
        print(f'[tau={tau:.2f} K={K:3d}] fq={mfq:.4f} labels_wk={lwk:.0f} flagged_fwd={tot_fwd}', flush=True)
    out[f'{tau:.2f}'] = {'total_flagged_fwd': tot_fwd, 'thr0': thr0, 'curve': curve}

json.dump(out, open(ROOT / 'results/critics_repro/kchoice_multitau_repro.json', 'w'), indent=1)
print('-> results/critics_repro/kchoice_multitau_repro.json', flush=True)

# ---- plot: narrow curves per tau + retrain-from-scratch ----
fig, ax = plt.subplots(figsize=(7.0, 4.6))
cmap = plt.get_cmap('viridis')
for i, tau in enumerate(TAUS):
    c = out[f'{tau:.2f}']['curve']
    xs = [p['labels_wk'] for p in c]; ys = [p['fq'] for p in c]
    col = cmap(0.12 + 0.72 * i / max(1, len(TAUS) - 1))
    ax.plot(xs, ys, '-o', color=col, lw=1.6, ms=4,
            label=fr'MEDIC-narrow $\tau$={tau:.2f} ({out[f"{tau:.2f}"]["total_flagged_fwd"]} flags)')
    for p in c:
        if p['K'] in (1, 10, 25):
            ax.annotate(f"K={p['K']}", (p['labels_wk'], p['fq']), fontsize=6,
                        color=col, xytext=(2, 3), textcoords='offset points')
# operating point tau=0.10 K=10
op = [p for p in out['0.10']['curve'] if p['K'] == 10][0]
ax.scatter([op['labels_wk']], [op['fq']], marker='*', s=180, color='#145a32', zorder=6,
           label=f"operating point ($\\tau$=0.10, K=10): {op['fq']:.3f}")
# retrain-from-scratch
try:
    rcj = json.load(open(ROOT / 'results/critics_repro/retrain_budget_curve.json'))
    pb = rcj['per_budget']; Ns = sorted(int(k) for k in pb)
    rx = [pb[str(n)]['labels_wk'] for n in Ns]; ry = [pb[str(n)]['fq'] for n in Ns]
    ax.plot(rx, ry, '--D', color='#7f8c8d', lw=1.4, ms=4, label='retrain from scratch (weekly)')
except Exception as e:
    print('retrain curve skipped:', e)

ax.axhline(0.840, ls=':', color='#95a5a6', lw=1.0)
ax.text(ax.get_xlim()[1], 0.840, ' weekly-retrain oracle 0.840', fontsize=6, va='bottom', ha='right', color='#7f8c8d')
ax.axhline(0.625, ls=':', color='#c0392b', lw=1.0)
ax.text(ax.get_xlim()[1], 0.625, ' static 0.625', fontsize=6, va='bottom', ha='right', color='#c0392b')
ax.set_xscale('log'); ax.set_xlabel('labeled flows per week'); ax.set_ylabel('Final-quarter macro-$F_1$ (180 apps)')
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _p: f'{v:g}'))
ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=6.5, loc='lower right', framealpha=0.9)
ax.set_title('fig8 variant: MEDIC-narrow at higher detection thresholds (new backbone)', fontsize=8, color='#555')
plt.tight_layout()
p_out = ROOT / 'figs_repro/fig_kchoice_multitau_repro.png'
fig.savefig(p_out, dpi=200); fig.savefig(str(p_out).replace('.png', '.pdf'))
print('-> saved', p_out, flush=True)
