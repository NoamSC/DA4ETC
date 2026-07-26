"""MEDIC + real (oracle) prior vs MEDIC + BBSE-approximated prior — comparison.
Reads results/critics/labelprior_repair.json (per-week arms) and overlays the
uncorrected / BBSE-prior / real-prior MEDIC curves + flat reference, with the
final-quarter band highlighted. Same targeted MEDIC bank; only the label-prior
correction differs."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
d = json.load(open(ROOT / 'results/critics/labelprior_repair.json'))
pw = d['per_week']

def curve(arm):
    wk = sorted(int(w) for w in pw[arm])
    return wk, [pw[arm][str(w)] for w in wk]

# none-head triplet = clean same-head comparison (source prior = bank empirical)
arms = [
    ('targeted_none',        '#888888', '-o', 'MEDIC (no prior correction)'),
    ('targeted_none_bbse',   '#c0392b', '-s', 'MEDIC + BBSE (approx) prior'),
    ('targeted_none_oracle', '#27ae60', '-^', 'MEDIC + real (oracle) prior'),
    ('flat_balanced',        '#2b6ca3', '--', 'flat (reference)'),
]

fig, (ax, axb) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={'width_ratios': [2.1, 1]})
for arm, col, ls, lab in arms:
    wk, y = curve(arm)
    ax.plot(wk, y, ls, color=col, lw=2, markersize=5, label=lab)
ax.axvspan(41, 52, color='gold', alpha=0.12)
ax.text(46.5, ax.get_ylim()[0], 'final quarter', color='#a67c00', fontsize=9, ha='center', va='bottom')
ax.set_xlabel('week', fontsize=11); ax.set_ylabel('all-180 macro-F1', fontsize=11)
ax.set_title('MEDIC: real prior vs BBSE-approximated prior (per week)', fontsize=12)
ax.legend(fontsize=9.5, loc='upper right'); ax.grid(alpha=0.25)

# FQ bar
fq = {a: d['summary'][a]['final_quarter'] for a,_,_,_ in arms}
names = ['targeted_none', 'targeted_none_bbse', 'targeted_none_oracle', 'flat_balanced']
labs  = ['MEDIC\n(uncorr)', 'MEDIC\n+BBSE', 'MEDIC\n+real', 'flat']
cols  = ['#888888', '#c0392b', '#27ae60', '#2b6ca3']
vals  = [fq[n] for n in names]
b = axb.bar(range(len(vals)), vals, color=cols, edgecolor='black')
for i, v in enumerate(vals): axb.text(i, v+0.002, f'{v:.3f}', ha='center', fontsize=9.5)
axb.set_xticks(range(len(labs))); axb.set_xticklabels(labs, fontsize=9)
axb.set_ylim(0.63, 0.75); axb.set_ylabel('final-quarter macro-F1', fontsize=10)
base, bb, real = fq['targeted_none'], fq['targeted_none_bbse'], fq['targeted_none_oracle']
rec = (bb-base)/(real-base)*100
axb.set_title(f'Final quarter\nBBSE recovers {rec:.0f}% of the real-prior gain', fontsize=10.5)
axb.grid(axis='y', alpha=0.25)

fig.suptitle('MEDIC label-prior correction: real (oracle) prior vs BBSE (deployable) prior — '
             'same targeted bank, only the prior differs', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = ROOT / 'figs/critics/fig_medic_prior_compare.png'
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140)
print('wrote', out)
print(f'FQ: uncorr={base:.4f} bbse={bb:.4f} real={real:.4f} | BBSE recovers {rec:.0f}%')
