"""Maintenance figure: MEDIC with the improved prior-corrected repair, using the
TOP-3 label-shift estimators (RLLS, argmax-hist, naive q-hat) vs the OLD uncorrected
MEDIC repair, with the oracle-prior ceiling and flat as references.
Per-week all-180 macro-F1 over the forward trajectory (weeks 17-52), FQ band shaded.
Reads results/critics/medic_prior_estimators_full.json (full weeks) + flat from
results/critics/labelprior_repair.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
E = json.load(open(ROOT / 'results/critics/medic_prior_estimators_full.json'))
LP = json.load(open(ROOT / 'results/critics/labelprior_repair.json'))
pw = E['per_week']; wk = sorted(int(w) for w in pw)
def c(arm): return [pw[str(w)][arm] for w in wk]
flat_pw = LP['per_week']['flat_balanced']; flat = [flat_pw.get(str(w), np.nan) for w in wk]

fig, ax = plt.subplots(figsize=(12, 6.2))
ax.axvspan(41, 52, color='gold', alpha=0.10)
# references
ax.plot(wk, c('uncorrected'), '-', color='#999999', lw=1.8, label='MEDIC repair (old, no prior correction)')
ax.plot(wk, flat, ':', color='#2b6ca3', lw=1.8, label='flat (reference)')
ax.plot(wk, c('oracle'), '-', color='#0b6b3a', lw=1.4, alpha=0.7, label='MEDIC + oracle prior correction (ceiling)')
ax.plot(wk, c('bbse_hard'), '--D', color='#5d6d7e', lw=1.8, ms=3.5, label='MEDIC + BBSE prior correction (originally used)')
# top-3 improved repair
ax.plot(wk, c('rlls'),        '-o', color='#c0392b', lw=2.2, ms=4, label='MEDIC + RLLS prior (best)')
ax.plot(wk, c('argmax_hist'), '-s', color='#d68910', lw=1.8, ms=3.5, label='MEDIC + argmax-hist prior')
ax.plot(wk, c('naive_qhat'),  '-^', color='#8e44ad', lw=1.8, ms=3.5, label='MEDIC + naive q-hat prior')

fqw = E.get('fq_weeks', [w for w in wk if w >= 41])
def fq(arm): return float(np.mean([pw[str(w)][arm] for w in fqw]))
fqflat = float(np.nanmean([flat_pw.get(str(w), np.nan) for w in fqw]))
txt = (f"final-quarter macro-F1\n"
       f"old MEDIC (uncorr): {fq('uncorrected'):.3f}\n"
       f"MEDIC+BBSE:        {fq('bbse_hard'):.3f}\n"
       f"MEDIC+RLLS:        {fq('rlls'):.3f}\n"
       f"MEDIC+argmax-hist: {fq('argmax_hist'):.3f}\n"
       f"MEDIC+naive q̂:     {fq('naive_qhat'):.3f}\n"
       f"MEDIC+oracle:      {fq('oracle'):.3f}\n"
       f"flat:              {fqflat:.3f}")
ax.text(0.012, 0.03, txt, transform=ax.transAxes, fontsize=8.5, family='monospace',
        va='bottom', ha='left', bbox=dict(boxstyle='round', fc='#f5f5f5', ec='#ccc'))

ax.set_xlabel('week (forward from source)', fontsize=11)
ax.set_ylabel('all-180 macro-F1', fontsize=11)
ax.set_title('MEDIC maintenance with the improved prior-corrected repair\n'
             'top-3 label-shift estimators (RLLS / argmax-hist / naive q̂) vs old uncorrected MEDIC',
             fontsize=12)
ax.legend(fontsize=9, loc='upper right', ncol=1, framealpha=0.95)
ax.grid(alpha=0.25)
fig.tight_layout()
out = ROOT / 'figs/critics/fig_medic_prior_maintenance.png'
fig.savefig(out, dpi=150)
print('wrote', out)
print('FQ:', {m: round(fq(m), 4) for m in ['uncorrected','naive_qhat','argmax_hist','rlls','oracle']}, 'flat', round(fqflat,4))
