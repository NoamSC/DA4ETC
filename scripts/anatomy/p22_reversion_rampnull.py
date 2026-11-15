#!/usr/bin/env python
"""Night N23 (N10 items a4(i), a7): do steps revert, and does the step rule survive a ramp null and noise weights?

Same panels, fits and step rule as p1_side_by_side (anat_common.fit_all + gate_steps; THR 0.15; present = Ntrue >= 30):
  TLS  = CESNET-TLS-Year22, week-16 source, weeks 17-52 (figs_repro/isolation_scores_cache.npz); 'TLS_wo' drops the step apps of
         the 22 June 2022 artifact (exposed apps with a step in weeks 25-26; A9), as p1 does;
         with anat_common.EXCL_W50 (default) also the week-50 collection-change steps (A9c).
  QUIC = CESNET-QUICEXT-25, source_final (quic_data.SRC_RUN), source 2024-W41, 30 forward weeks; 'QUIC_wo' drops the 2025-W08 steppers.

(1) Reversion (step apps under the paper rule). Pre-step level = fitted pre-step mean (step_pre). An app reverts at tolerance d if,
    after the changepoint, (a) any single present week has F1 >= pre - d; (b) a 3-week rolling mean (present weeks) is >= pre - d
    (sustained); (c) the mean of its last 4 present weeks is >= pre - d (end of the series). Also: weeks from the step to the first
    sustained reversion, the share of post-step weeks at >= pre - d, and the recovered fraction (last-4 mean - post) / (pre - post).
(2) Ramp null. Per degraded app: OLS ramp fit + residuals; synthetic series = fitted ramp + (i) residuals permuted in blocks of L
    weeks (L = 1, 4) or (ii) AR(1) noise with phi and variance from the residuals; '*_bestres' variants take the residuals of
    whichever model (step or ramp) fits better, so a real step's sawtooth residual is not fed back into the null. The paper rule (and BIC only) is applied to each
    synthetic series (drop recomputed against the real source F1). Reported: false-step rate among synthetic series that are still
    degraded, and the null distribution of the step fraction (one draw per app per replicate). Two populations: all degraded apps
    (conservative: step apps leave step-shaped residuals that blocks and AR(1) partly keep) and ramp-classified degraded apps only.
(3) Heteroscedastic refit. Weighted step (weighted means) and weighted ramp (WLS) with weights 1/v_t, v_t = p_t (1 - p_t) / Ntrue_t
    (binomial variance of a proportion), p_t = 3-week rolling median of F1 clipped to [0.05, 0.95] (same weights for both models);
    BIC = n ln(WSSE / n) + k ln n; gate on the weighted pre - post. Also weights = Ntrue only. Degraded set unchanged.

Output: results/anatomy/paper/p22_reversion_rampnull.json
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, N_PRESENT, GATE, EXCL_W50, exposed_apps, w50_steps, fit_all, gate_steps, jdump, fit_step, fit_lin, bic  # noqa: E402
from a3_anatomy_robustness import from_cache  # noqa: E402
import b1_anatomy as B  # noqa: E402

THR = 0.15
NSIM = int(os.environ.get('NSIM', 500))
OUT = f'{ROOT}/results/anatomy/paper/p22_reversion_rampnull.json'
TOLS = (0.05, 0.10)


# ---------------------------------------------------------------- panels (as p1_side_by_side)
def panels():
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    lm = __import__('json').load(open('/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json'))
    tls_names = {v: k for k, v in lm.items()}
    fits = gate_steps(fit_all(W, F1, N, ref))
    ex = exposed_apps()
    cl = {c for c, r in fits.items() if r['drop'] > THR and r['step_wins'] and r['step_week'] in (25, 26) and c in ex}
    if EXCL_W50:  # NUMBERS A9c: also drop the week-50 collection-change steps (as p10 stepmap / p25 A9_w50mech)
        cl |= w50_steps(fits)
    tls = dict(W=W, F1=F1, N=N, ref=ref, fits=fits, names=tls_names, cluster=cl, label=lambda w: f'2022-W{int(w):02d}')
    weeks, C, classes = B.panel(B.Q.SRC_RUN)
    idx = {w: i for i, w in enumerate(weeks)}
    src = '2024-W41'
    refq = np.where(C[idx[src]][3] > 0, B.f1(C[idx[src]]), np.nan)
    fwd = [w for w in weeks if w > src and w not in B.EXCL]
    Wq = np.array([idx[w] for w in fwd], float)
    F1q = np.stack([B.f1(C[idx[w]]) for w in fwd])
    Nq = np.stack([C[idx[w]][3] for w in fwd])
    fq = gate_steps(fit_all(Wq, F1q, Nq, refq))
    clq = {c for c, r in fq.items() if r['drop'] > THR and r['step_wins'] and weeks[int(r['step_week'])] == '2025-W08'}
    quic = dict(W=Wq, F1=F1q, N=Nq, ref=refq, fits=fq, names=dict(enumerate(classes)), cluster=clq,
                label=lambda w: weeks[int(w)], run=B.Q.SRC_RUN)
    return dict(TLS=tls, QUIC=quic)


def series(P, c):
    m = (P['N'][:, c] >= N_PRESENT) & np.isfinite(P['F1'][:, c])
    return P['W'][m].astype(float), P['F1'][m, c], P['N'][m, c].astype(float)


def is_step(x, y, gate=True):
    n = len(y)
    sse, _, pre, post = fit_step(x, y)
    win = bic(sse, n, 3) < bic(fit_lin(x, y), n, 2)
    return win and (not gate or pre - post >= GATE)


# ---------------------------------------------------------------- (1) reversion
def reversion(P, apps):
    recs = []
    for c in apps:
        r = P['fits'][c]
        x, y, _ = series(P, c)
        post_m = x >= r['step_week']
        yp, xp = y[post_m], x[post_m]
        pre, post = r['step_pre'], r['step_post']
        roll = np.array([yp[max(0, i - 1):i + 2].mean() for i in range(len(yp))])  # centered 3-week mean
        last4 = float(yp[-4:].mean())
        rec = dict(app=P['names'][c], step_week=P['label'](r['step_week']), pre=round(pre, 3), post=round(post, 3),
                   last4=round(last4, 3), n_post_weeks=int(len(yp)),
                   recovered_fraction=round((last4 - post) / (pre - post), 3) if pre > post else None)
        for d in TOLS:
            hit = yp >= pre - d
            sus = roll >= pre - d
            first = int(np.argmax(sus)) if sus.any() else None
            rec[f'd{d:.2f}'] = dict(any_week=bool(hit.any()), sustained=bool(sus.any()), end=bool(last4 >= pre - d),
                                    weeks_to_sustained=float(xp[first] - r['step_week']) if first is not None else None,
                                    share_post_weeks_at_pre=round(float(hit.mean()), 3),
                                    sustained_run_weeks=int(longest_run(sus)))
        recs.append(rec)
    out = dict(n_step_apps=len(recs), apps=recs)
    rf = np.array([r['recovered_fraction'] for r in recs if r['recovered_fraction'] is not None])
    out['recovered_fraction_median'] = float(np.median(rf))
    out['recovered_fraction_q'] = [float(np.percentile(rf, q)) for q in (25, 75, 90)]
    out['n_post_weeks_median'] = float(np.median([r['n_post_weeks'] for r in recs]))
    for f in (0.5, 0.75):   # relative criterion: the last 4 weeks win back >= f of the step (tolerance-free)
        out[f'recovered_ge_{f}'] = sorted(r['app'] for r in recs if (r['recovered_fraction'] or 0) >= f)
    for d in TOLS:
        k = f'd{d:.2f}'
        out[k] = {m: int(sum(r[k][m] for r in recs)) for m in ('any_week', 'sustained', 'end')}
        out[k]['share'] = {m: out[k][m] / len(recs) for m in ('any_week', 'sustained', 'end')}
        out[k]['apps_end'] = sorted(r['app'] for r in recs if r[k]['end'])
        out[k]['apps_sustained'] = sorted(r['app'] for r in recs if r[k]['sustained'])
        w = [r[k]['weeks_to_sustained'] for r in recs if r[k]['sustained']]
        out[k]['weeks_to_sustained_median'] = float(np.median(w)) if w else None
        out[k]['sustained_run_weeks_median'] = float(np.median([r[k]['sustained_run_weeks'] for r in recs if r[k]['sustained']])) if w else None
    return out


def longest_run(b):
    best = cur = 0
    for v in b:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


# ---------------------------------------------------------------- (2) ramp null
def ramp_parts(x, y):
    A = np.vstack([x, np.ones(len(x))]).T
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    fit = A @ coef
    res = y - fit
    phi = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if res.std() > 0 else 0.0
    return fit, res, float(np.clip(phi, -0.95, 0.95))


def block_perm(res, L, rng):
    blocks = [res[i:i + L] for i in range(0, len(res), L)]
    return np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])


def ar1(res, phi, rng):
    n, s = len(res), res.std()
    e = np.empty(n)
    e[0] = rng.normal(0, s)
    sd = s * np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        e[t] = phi * e[t - 1] + rng.normal(0, sd)
    return e


def ramp_null(P, deg, rng):
    """Per app x replicate: [degraded, step(gated), step(BIC)] for each null model."""
    out = {}
    for model in ('block1', 'block4', 'ar1', 'block4_bestres', 'ar1_bestres'):
        D = np.zeros((len(deg), NSIM), bool)
        G = np.zeros_like(D)
        Bc = np.zeros_like(D)
        for i, c in enumerate(deg):
            x, y, _ = series(P, c)
            fit, res, phi = ramp_parts(x, y)
            if model.endswith('bestres'):   # noise = residuals of the better-fitting model (step-shaped residuals removed)
                sse, wk, pre, post = fit_step(x, y)
                if sse < (res ** 2).sum():
                    res = y - np.where(x >= wk, post, pre)
                    phi = float(np.clip(np.corrcoef(res[:-1], res[1:])[0, 1], -0.95, 0.95)) if res.std() > 0 else 0.0
            ref = P['ref'][c]
            for s in range(NSIM):
                e = ar1(res, phi, rng) if model.startswith('ar1') else block_perm(res, 1 if model == 'block1' else 4, rng)
                ys = fit + e
                n = len(ys)
                sse, _, pre, post = fit_step(x, ys)
                win = bic(sse, n, 3) < bic(fit_lin(x, ys), n, 2)
                D[i, s] = ref - ys.min() > THR
                Bc[i, s] = win
                G[i, s] = win and pre - post >= GATE
        out[model] = (D, G, Bc)
    return out


def summarize_null(null, deg, sub, obs):
    """sub: app ids in the population; obs: dict rule -> observed step fraction in this population."""
    ix = [i for i, c in enumerate(deg) if c in sub]
    res = {}
    for model, (D, G, Bc) in null.items():
        D, G, Bc = D[ix], G[ix], Bc[ix]
        rec = dict(n_apps=len(ix), share_still_degraded=float(D.mean()))
        for rule, S in (('gated', G), ('bic', Bc)):
            fr = (S & D).sum(0) / np.maximum(D.sum(0), 1)          # null step fraction per replicate
            rec[rule] = dict(false_step_rate=float((S & D).sum() / max(D.sum(), 1)), null_mean=float(fr.mean()),
                             null_p95=float(np.percentile(fr, 95)),
                             observed=obs.get(rule), p_ge_observed=float((1 + (fr >= obs[rule]).sum()) / (1 + NSIM)) if rule in obs else None)
        res[model] = rec
    return res


# ---------------------------------------------------------------- (3) heteroscedastic refit
def wfit_step(x, y, w):
    n = len(y)
    best = None
    for i in range(2, n - 2):
        pre = np.average(y[:i], weights=w[:i])
        post = np.average(y[i:], weights=w[i:])
        sse = (w[:i] * (y[:i] - pre) ** 2).sum() + (w[i:] * (y[i:] - post) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, x[i], pre, post)
    return best


def wfit_lin(x, y, w):
    sw = np.sqrt(w)
    A = np.vstack([x, np.ones(len(x))]).T
    coef = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
    return float((w * (y - A @ coef) ** 2).sum())


def weights(y, Nn, kind):
    if kind == 'ntrue':
        w = Nn
    else:
        p = np.array([np.median(y[max(0, i - 1):i + 2]) for i in range(len(y))])
        p = np.clip(p, 0.05, 0.95)
        w = Nn / (p * (1 - p))
    return w / w.mean()


def hetero(P, deg, kind):
    res = {}
    for c in deg:
        x, y, Nn = series(P, c)
        w = weights(y, Nn, kind)
        n = len(y)
        sse, wk, pre, post = wfit_step(x, y, w)
        win = bic(sse, n, 3) < bic(wfit_lin(x, y, w), n, 2)
        res[c] = dict(bic=bool(win), gated=bool(win and pre - post >= GATE), step_week=float(wk))
    return res


def share(fits, sub, flag):
    deg = [c for c in sub]
    d = np.array([fits[c]['drop'] for c in deg])
    s = np.array([flag[c] for c in deg], bool)
    return dict(n_degraded=len(deg), n_step=int(s.sum()), step_fraction=float(s.mean()),
                lost_f1_share=float(d[s].sum() / d.sum()))


# ---------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(0)
    P = panels()
    out = dict(threshold=THR, gate=GATE, nsim=NSIM, quic_run=P['QUIC']['run'], tolerances=list(TOLS))
    for ds, P_ in P.items():
        fits = P_['fits']
        deg = sorted(c for c, r in fits.items() if r['drop'] > THR)
        pops = {ds: set(deg), f'{ds}_wo': set(deg) - P_['cluster']}
        rec = dict(n_degraded=len(deg), n_cluster_steps=len(P_['cluster']))
        # (1) reversion
        rec['reversion'] = {k: reversion(P_, sorted(c for c in sub if fits[c]['step_wins'])) for k, sub in pops.items()}
        # (2) ramp null
        null = ramp_null(P_, deg, rng)
        rec['ramp_null'] = {}
        raw = fit_all(P_['W'], P_['F1'], P_['N'], P_['ref'])   # BIC-only rule
        for k, sub in pops.items():
            obs = dict(gated=np.mean([fits[c]['step_wins'] for c in sub]), bic=np.mean([raw[c]['step_wins'] for c in sub]))
            ramps = {c for c in sub if not raw[c]['step_wins']}
            obs_r = {}
            rec['ramp_null'][k] = dict(all_degraded=summarize_null(null, deg, sub, obs),
                                       ramp_classified_only=summarize_null(null, deg, ramps, obs_r),
                                       n_ramp_classified=len(ramps))
        # (3) heteroscedastic refit
        rec['hetero'] = {}
        for kind in ('binomial', 'ntrue'):
            h = hetero(P_, deg, kind)
            rec['hetero'][kind] = {}
            for k, sub in pops.items():
                base = share(fits, sub, {c: fits[c]['step_wins'] for c in sub})
                rec['hetero'][kind][k] = dict(
                    unweighted_gated=base, weighted_gated=share(fits, sub, {c: h[c]['gated'] for c in sub}),
                    weighted_bic=share(fits, sub, {c: h[c]['bic'] for c in sub}),
                    agree_gated=int(sum(h[c]['gated'] == fits[c]['step_wins'] for c in sub)),
                    lost_steps=sorted(P_['names'][c] for c in sub if fits[c]['step_wins'] and not h[c]['gated']),
                    new_steps=sorted(P_['names'][c] for c in sub if h[c]['gated'] and not fits[c]['step_wins']),
                    same_week_of_both=int(sum(h[c]['gated'] and fits[c]['step_wins'] and h[c]['step_week'] == fits[c]['step_week']
                                              for c in sub)))
        out[ds] = rec
        print(ds, 'done', flush=True)
    jdump(out, OUT)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
