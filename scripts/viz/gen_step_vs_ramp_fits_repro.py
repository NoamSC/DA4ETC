#!/usr/bin/env python
"""REPRO: regenerate step_vs_ramp_fits.json on the NEW week-16 backbone.

Reuses the EXACT fitting procedure from
scripts/analysis/e4_step_vs_ramp_sweep.py (fit_step / fit_lin / fit_sigmoid /
bic / all_fits construction, drop>0.15 degraded selection), but reads the
new-backbone isolation cache (figs_repro/isolation_scores_cache.npz) and
writes figs_repro/step_vs_ramp_fits.json. The hard validation gate in the
canonical script is calibrated to the OLD backbone's exact counts
(n_degraded==133, n_step_wins==102) so it is intentionally NOT applied here.
No fitting math is changed.
"""
import json
import os
import sys

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, ROOT)
sys.path.insert(0, f'{ROOT}/scripts/analysis')

# reuse the verbatim fitting functions from the canonical sweep script
from e4_step_vs_ramp_sweep import fit_step, fit_lin, fit_sigmoid, bic, MIN_WEEKS

CACHE = f'{ROOT}/figs_repro/isolation_scores_cache.npz'
OUT = f'{ROOT}/figs_repro/step_vs_ramp_fits.json'


def main():
    cache = np.load(CACHE, allow_pickle=True)
    wk = cache['week_nums']
    F1 = cache['F1_true']
    N = cache['Ntrue']
    ref = cache['f1_ref']
    tp = cache['train_pct']
    fwd = wk >= 17
    weeks = wk[fwd]
    F1f = F1[fwd]
    Nf = N[fwd]
    present = (Nf >= 30) & np.isfinite(F1f)

    all_fits = {}
    eligible = []
    for c in range(F1.shape[1]):
        m = present[:, c]
        n = int(m.sum())
        if n < MIN_WEEKS or not np.isfinite(ref[c]):
            continue
        eligible.append(c)
        x = weeks[m].astype(float)
        y = F1f[m, c]
        drop = float(ref[c] - y.min())
        sse_step, step_week, pre, post = fit_step(x, y)
        sse_lin = fit_lin(x, y)
        sse_sig, w_sig, trans = fit_sigmoid(x, y, step_week, pre, post)
        b_step = bic(sse_step, n, 3)
        b_lin = bic(sse_lin, n, 2)
        all_fits[c] = dict(
            cls=c, ref=float(ref[c]), drop=drop, train_pct=float(tp[c]),
            n_weeks=n, step_week=int(step_week), step_pre=float(pre),
            step_post=float(post), sse_step=float(sse_step),
            sse_lin=float(sse_lin), sse_sig=sse_sig,
            bic_step=float(b_step), bic_lin=float(b_lin),
            sig_width_wd=w_sig, trans_weeks_10_90=trans,
            step_wins=bool(b_step < b_lin))

    deg15 = [all_fits[c] for c in eligible if all_fits[c]['drop'] > 0.15]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(deg15, f, indent=1,
                  default=lambda o: bool(o) if isinstance(o, np.bool_) else o)
    n_step = sum(r['step_wins'] for r in deg15)
    print(f'wrote {OUT}')
    print(f'  n_eligible={len(eligible)}  n_degraded(drop>0.15)={len(deg15)}'
          f'  n_step_wins={n_step}')


if __name__ == '__main__':
    main()
