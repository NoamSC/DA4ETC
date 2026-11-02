#!/usr/bin/env python
"""Check 3b: is collateral damage confusion change or volume (label) shift?

For each collateral app X (A2 main classification, step and ramp sets):
  precision P_X(n, r) = n_X r_XX / (n_X r_XX + sum_{y != X} n_y r_yX)
  n_y   = true-class volume (pooled over the window; P is scale-free)
  r_yX  = P(pred = X | true = y) of the frozen week-16 model
Two-player Shapley split of dP = P(state1) - P(state0):
  volume    : n changes, confusion rates held
  confusion : r changes, volumes held
  phi_vol  = 1/2 [P(n1,r0) - P(n0,r0) + P(n1,r1) - P(n0,r1)]
  phi_conf = 1/2 [P(n0,r1) - P(n0,r0) + P(n1,r1) - P(n1,r0)]
state0 = source week 16 (main); also the pre-changepoint window (supplementary).
state1 = the app's post window from A2 (t*..t*+2).
Classes with < 10 rows in state0 have no usable r0: they are set r0 = r1 (their
whole term counts as volume) and, as the other bound, r0 = 0 (counts as confusion);
both are reported.
Pure label shift (p(x|y) fixed, frozen model) leaves every r_yX unchanged, so the
volume share is the label-shift share of the precision drop.
Supplementary (post hoc): oracle prior correction p(y|x) * pi1(y)/pi0(y), pi0 =
week-16 training prior, pi1 = true post-week class proportions; precision of X
before vs after, as an upper bound on what a prior correction can recover.
Outputs: results/anatomy/a5_collateral_decomp.{json,md}
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, NCLS, jdump  # noqa: E402

STATIC = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
CONF_CACHE = f'{ROOT}/results/anatomy/cache/a5_confusion_w16.npz'
OUT = f'{ROOT}/results/anatomy/a5_collateral_decomp'
MINN = 10


def confusions():
    if os.path.exists(CONF_CACHE):
        z = np.load(CONF_CACHE)
        return {int(w): z[f'w{w}'] for w in z['weeks']}
    out = {}
    for w in range(16, 53):
        z = np.load(f'{STATIC}/WEEK-2022-{w:02d}.npz')
        t, p = z['true_labels'], z['pred_labels']
        out[w] = np.bincount(t * NCLS + p, minlength=NCLS * NCLS).reshape(NCLS, NCLS)
    np.savez(CONF_CACHE, weeks=np.array(sorted(out)), **{f'w{w}': v for w, v in out.items()})
    return out


def state(C, weeks, X):
    M = sum(C[w] for w in weeks)
    n = M.sum(1).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.where(n > 0, M[:, X] / np.maximum(n, 1), np.nan)
    return n, r


def prec(n, r, X):
    tp = n[X] * r[X]
    fp = np.nansum(np.delete(n * r, X))
    return tp / (tp + fp) if tp + fp > 0 else 0.0


def shapley(n0, r0, n1, r1, X):
    P = lambda n, r: prec(n, r, X)  # noqa: E731
    p00, p11 = P(n0, r0), P(n1, r1)
    p10, p01 = P(n1, r0), P(n0, r1)
    return dict(P0=p00, P1=p11, dP=p11 - p00,
                phi_vol=0.5 * ((p10 - p00) + (p11 - p01)),
                phi_conf=0.5 * ((p01 - p00) + (p11 - p10)))


def decompose(C, X, w0, w1):
    n0, r0 = state(C, w0, X)
    n1, r1 = state(C, w1, X)
    lo = n0 < MINN
    fp1 = n1 * np.nan_to_num(r1)
    fp1[X] = 0
    res = dict(fp_mass_share_from_unusable_r0=float(fp1[lo].sum() / max(fp1.sum(), 1e-12)))
    for tag, fill in (('r0eq_r1', np.nan_to_num(r1)), ('r0eq_0', np.zeros(NCLS))):
        rr0 = np.where(lo, fill, np.nan_to_num(r0))
        s = shapley(n0, rr0, n1, np.nan_to_num(r1), X)
        s['vol_share'] = s['phi_vol'] / s['dP'] if abs(s['dP']) > 1e-9 else None
        # main donors of each component (first-order terms)
        res[tag] = s
    # donors: volume-driven vs rate-driven FP growth (first order, by class)
    rr0 = np.where(lo, np.nan_to_num(r1), np.nan_to_num(r0))
    dfp_vol = (n1 / n1.sum() - n0 / n0.sum()) * rr0
    dfp_rate = (n0 / n0.sum()) * (np.nan_to_num(r1) - rr0)
    dfp_vol[X] = dfp_rate[X] = 0
    res['top_volume_donor'] = int(np.argmax(dfp_vol))
    res['top_confusion_donor'] = int(np.argmax(dfp_rate))
    return res


_ORACLE = {}


def oracle_week(w, pi0):
    if w not in _ORACLE:
        z = np.load(f'{STATIC}/WEEK-2022-{w:02d}.npz')
        t, p, s = z['true_labels'], z['pred_labels'], z['softmax']
        pi1 = np.bincount(t, minlength=NCLS)[:NCLS] / len(t)
        wts = pi1 / np.maximum(pi0, 1e-12)
        _ORACLE[w] = (t, p, np.argmax(s * wts[None, :], axis=1))
    return _ORACLE[w]


def oracle_prior(X, weeks, pi0):
    tp0 = fp0 = tp1 = fp1 = 0
    for w in weeks:
        t, p, q = oracle_week(w, pi0)
        tp0 += ((p == X) & (t == X)).sum()
        fp0 += ((p == X) & (t != X)).sum()
        tp1 += ((q == X) & (t == X)).sum()
        fp1 += ((q == X) & (t != X)).sum()
    f = lambda tp, fp: tp / (tp + fp) if tp + fp else 0.0  # noqa: E731
    return dict(prec_static=f(tp0, fp0), prec_oracle_prior=f(tp1, fp1))


def main():
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))
    names = {v: k for k, v in n2i.items()}
    C = confusions()
    tax = json.load(open(f'{ROOT}/results/anatomy/a2_taxonomy.json'))['main']
    tp = np.load(f'{ROOT}/figs_repro/isolation_scores_cache.npz', allow_pickle=True)['train_pct']
    pi0 = np.asarray(tp, float) / np.nansum(tp)
    rows = {}
    for s in ('step', 'ramp'):
        for c, m in tax[s]['apps'].items():
            if m['class'] != 'collateral':
                continue
            X = int(c)
            r = dict(set=s, t=m['t'], drop=m['drop'], post_weeks=m['post_weeks'],
                     src=decompose(C, X, [16], m['post_weeks']),
                     pre=decompose(C, X, m['pre_weeks'], m['post_weeks']),
                     oracle=oracle_prior(X, m['post_weeks'], pi0))
            for k in ('src', 'pre'):
                r[k]['top_volume_donor'] = names[r[k]['top_volume_donor']]
                r[k]['top_confusion_donor'] = names[r[k]['top_confusion_donor']]
            rows[names[X]] = r
            print(names[X], s, round(r['src']['r0eq_r1']['dP'], 3),
                  r['src']['r0eq_r1']['vol_share'], flush=True)
    summ = {}
    for s in ('step', 'ramp'):
        R = [r for r in rows.values() if r['set'] == s]
        for base in ('src', 'pre'):
            for tag in ('r0eq_r1', 'r0eq_0'):
                v = np.array([r[base][tag]['phi_vol'] for r in R])
                q = np.array([r[base][tag]['phi_conf'] for r in R])
                d = np.array([r[base][tag]['dP'] for r in R])
                vs = np.array([r[base][tag]['vol_share'] if r[base][tag]['vol_share'] is not None else np.nan for r in R])
                summ[f'{s}|{base}|{tag}'] = dict(
                    n_apps=len(R), n_prec_drop=int((d < 0).sum()),
                    n_volume_dominant=int(np.sum((d < 0) & (np.abs(v) > np.abs(q)) & (v < 0))),
                    pooled_vol_share=float(v[d < 0].sum() / d[d < 0].sum()) if (d < 0).any() else None,
                    median_vol_share=float(np.nanmedian(vs[d < 0])) if (d < 0).any() else None)
        o = np.array([[r['oracle']['prec_static'], r['oracle']['prec_oracle_prior']] for r in R])
        summ[f'{s}|oracle_prior'] = dict(mean_prec_static=float(o[:, 0].mean()),
                                         mean_prec_oracle=float(o[:, 1].mean()),
                                         n_improved=int((o[:, 1] > o[:, 0] + 0.02).sum()), n=len(R))
    res = dict(summary=summ, apps=rows)
    jdump(res, OUT + '.json')
    write_md(res)
    print('wrote', OUT + '.json')


def write_md(res):
    def f(x, p=2):
        return '–' if x is None else f'{x:.{p}f}'
    L = ['# Check 3b: collateral precision drop = confusion change vs volume (label) shift (auto-generated)', '',
         '| set | baseline | unusable-r0 rule | apps | precision fell | volume-dominant | pooled volume share | median volume share |',
         '|---|---|---|---|---|---|---|---|']
    for k, v in res['summary'].items():
        if 'oracle' in k:
            continue
        s, b, t = k.split('|')
        L.append(f"| {s} | {b} | {t} | {v['n_apps']} | {v['n_prec_drop']} | {v['n_volume_dominant']} | "
                 f"{f(v['pooled_vol_share'])} | {f(v['median_vol_share'])} |")
    L += ['', 'Oracle prior correction (post hoc upper bound):', '']
    for k, v in res['summary'].items():
        if 'oracle' in k:
            L.append(f"- {k}: mean precision {f(v['mean_prec_static'])} -> {f(v['mean_prec_oracle'])}; "
                     f"improved > 0.02 in {v['n_improved']}/{v['n']}")
    L += ['', '| app | set | t* | P src -> post | dP | volume share (src, r0=r1 / r0=0) | volume share (pre window) | top volume donor | top confusion donor | FP mass w/o usable r0 | prec static -> oracle prior |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for a, r in sorted(res['apps'].items(), key=lambda kv: -kv[1]['drop']):
        s1, s0, pr = r['src']['r0eq_r1'], r['src']['r0eq_0'], r['pre']['r0eq_r1']
        L.append(f"| {a} | {r['set']} | {r['t']} | {f(s1['P0'])} -> {f(s1['P1'])} | {f(s1['dP'])} | "
                 f"{f(s1['vol_share'])} / {f(s0['vol_share'])} | {f(pr['vol_share'])} | {r['src']['top_volume_donor']} | "
                 f"{r['src']['top_confusion_donor']} | {f(r['src']['fp_mass_share_from_unusable_r0'])} | "
                 f"{f(r['oracle']['prec_static'])} -> {f(r['oracle']['prec_oracle_prior'])} |")
    with open(OUT + '.md', 'w') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
