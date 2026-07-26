#!/usr/bin/env python
"""E4: step-vs-ramp threshold sensitivity sweep.

Reconstructs the lost step-vs-ramp fitting procedure (original:
jobs/5b35bc0b/tmp/step_vs_ramp.py, critic A) and validates it per-class
against results/critics/step_vs_ramp_fits.json before sweeping the
degradation threshold.

Panel: figs/isolation_w16/isolation_scores_cache.npz
  (Week-16 source model, forward weeks 17-52, class-weeks with N>=30).

Model-selection rule (validated to reproduce the stored fits exactly):
  - trajectory: per-class F1 over present forward weeks
    (present = Ntrue>=30 & finite F1), x = calendar week numbers.
  - drop = f1_ref - min(F1 over present weeks); degraded iff drop > THR.
  - step model (k=3 params: changepoint, pre-level, post-level):
    piecewise-constant mean, changepoint searched over valid-week indices
    i in [2, n-3] (pre segment >= 2 points, post segment >= 3 points;
    classes that cliff immediately get step_week clamped to the 3rd valid
    forward week).
  - ramp model (k=2 params: slope, intercept): OLS on (week, F1).
  - BIC = n*ln(SSE/n) + k*ln(n); step_wins iff BIC_step < BIC_ramp.
  - sigmoid (4 params: lo, hi, t0, w): f(t) = lo + (hi-lo)*expit((t-t0)/w),
    least-squares fit; 10-90% transition width = ln(81)*|w|.

Outputs: results/critics/e4_threshold_sweep.json / .md
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import expit

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
THRESHOLDS = [0.10, 0.15, 0.20, 0.25]
MIN_WEEKS = 15          # min present forward weeks to be fittable/eligible
LN81 = np.log(81.0)     # 10-90% width of a logistic = ln(81) * w


def fit_step(x, y):
    """Piecewise-constant fit; changepoint index i in [2, n-3]."""
    n = len(y)
    best = None
    for i in range(2, n - 2):
        pre = y[:i].mean()
        post = y[i:].mean()
        sse = ((y[:i] - pre) ** 2).sum() + ((y[i:] - post) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, x[i], pre, post)
    return best  # sse, step_week, pre, post


def fit_lin(x, y):
    n = len(y)
    A = np.vstack([x, np.ones(n)]).T
    coef, res, _, _ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    return float((resid ** 2).sum())


def fit_sigmoid(x, y, step_week, pre, post):
    def f(t, lo, hi, t0, w):
        return lo + (hi - lo) * expit((t - t0) / w)
    try:
        p0 = [post, pre, float(step_week), 1.0]
        popt, _ = curve_fit(f, x, y, p0=p0, maxfev=20000)
        sse = float(((y - f(x, *popt)) ** 2).sum())
        w = float(popt[3])
        return sse, abs(w), LN81 * abs(w)
    except Exception:
        return float('nan'), float('nan'), float('nan')


def bic(sse, n, k):
    if sse <= 0:
        sse = 1e-12
    return n * np.log(sse / n) + k * np.log(n)


def main():
    cache = np.load(f'{ROOT}/figs/isolation_w16/isolation_scores_cache.npz',
                    allow_pickle=True)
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

    # ---- fit every fittable class once --------------------------------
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

    # ---- validation gate vs stored fits at THR=0.15 -------------------
    stored = json.load(open(f'{ROOT}/results/critics/step_vs_ramp_fits.json'))
    stored_by = {r['cls']: r for r in stored}
    deg15 = [all_fits[c] for c in eligible if all_fits[c]['drop'] > 0.15]
    val = dict(n_degraded=len(deg15),
               n_stored=len(stored),
               class_set_match=set(r['cls'] for r in deg15)
                               == set(stored_by),
               n_step_wins=sum(r['step_wins'] for r in deg15),
               n_step_wins_stored=sum(r['step_wins'] for r in stored))
    mism = dict(step_week=0, step_wins=0, sse_step=0.0, sse_lin=0.0,
                bic_step=0.0, bic_lin=0.0, drop=0.0, trans=0.0)
    for r in deg15:
        s = stored_by.get(r['cls'])
        if s is None:
            continue
        mism['step_week'] += int(r['step_week'] != s['step_week'])
        mism['step_wins'] += int(r['step_wins'] != s['step_wins'])
        for k in ('sse_step', 'sse_lin', 'bic_step', 'bic_lin', 'drop'):
            mism[k] = max(mism[k], abs(r[k] - s[k]))
        if np.isfinite(r['trans_weeks_10_90']) and np.isfinite(
                s['trans_weeks_10_90']):
            mism['trans'] = max(mism['trans'],
                                abs(r['trans_weeks_10_90']
                                    - s['trans_weeks_10_90']))
    # mass share at 0.15, both reconstructed and stored
    def mass_share(rows):
        m = np.array([r['drop'] for r in rows])
        sel = np.array([r['step_wins'] for r in rows])
        return float(m[sel].sum() / m.sum())
    val['mass_share_recon'] = mass_share(deg15)
    val['mass_share_stored'] = mass_share(stored)
    val['mismatches'] = mism

    print('=== validation gate (THR=0.15) ===')
    for k, v in val.items():
        print(' ', k, '=', v)

    gate_ok = (val['class_set_match'] and val['n_degraded'] == 133
               and val['n_step_wins'] == 102 and mism['step_week'] == 0
               and mism['step_wins'] == 0 and mism['bic_step'] < 1e-6
               and mism['bic_lin'] < 1e-6 and mism['drop'] < 1e-9)
    print('GATE:', 'PASS' if gate_ok else 'FAIL')
    if not gate_ok:
        sys.exit('validation gate failed -- not shipping sweep')

    # ---- threshold sweep ---------------------------------------------
    sweep = []
    for thr in THRESHOLDS:
        deg = [all_fits[c] for c in eligible if all_fits[c]['drop'] > thr]
        n_deg = len(deg)
        n_step = sum(r['step_wins'] for r in deg)
        tw = np.array([r['trans_weeks_10_90'] for r in deg
                       if np.isfinite(r['trans_weeks_10_90'])])
        sweep.append(dict(
            threshold=thr,
            n_eligible=len(eligible),
            n_degraded=n_deg,
            n_step_wins=n_step,
            step_fraction=round(n_step / n_deg, 4) if n_deg else None,
            lost_f1_mass_share_step=round(mass_share(deg), 4)
                                    if n_deg else None,
            median_trans_weeks_10_90=round(float(np.median(tw)), 3)
                                     if len(tw) else None,
            n_trans_finite=int(len(tw))))

    out = dict(
        experiment='E4 step-vs-ramp threshold sensitivity',
        panel='figs/isolation_w16/isolation_scores_cache.npz '
              '(Week-16 source, forward weeks 17-52, N>=30 class-weeks)',
        eligibility=f'f1_ref finite and >= {MIN_WEEKS} present forward '
                    f'weeks (present = Ntrue>=30 & finite F1); '
                    f'n_eligible={len(eligible)}',
        drop_definition='drop = f1_ref - min(F1 over present forward weeks)',
        model_selection='BIC = n*ln(SSE/n) + k*ln(n); step k=3 '
                        '(changepoint idx in [2, n-3], piecewise-constant '
                        'means), ramp k=2 (OLS line); step_wins iff '
                        'BIC_step < BIC_ramp',
        sigmoid='4-param logistic lo+(hi-lo)*expit((t-t0)/w); '
                '10-90% width = ln(81)*|w|',
        validation=val,
        sweep=sweep)
    os.makedirs(f'{ROOT}/results/critics', exist_ok=True)
    with open(f'{ROOT}/results/critics/e4_threshold_sweep.json', 'w') as f:
        json.dump(out, f, indent=1, default=lambda o: bool(o)
                  if isinstance(o, np.bool_) else o)
    print('wrote results/critics/e4_threshold_sweep.json')
    for row in sweep:
        print(row)
    return out


if __name__ == '__main__':
    main()
