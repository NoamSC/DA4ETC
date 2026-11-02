#!/usr/bin/env python
"""Lab-labels refit tables with the frozen week-16 prior as the HEADLINE prior (user amendment 8, 2026-10-30: one prior for
every head, chosen on weeks 17-40 only; frozen week-16 won, see LAB_LABELS_PRIOR_SELECT.md). BBSE is the sensitivity column.

Rebuilds, from the existing multiprior points (results/critics_repro/lab_labels/points_dense_gpu/*_mp*.json; every prior is
scored on the same fitted heads and eval rows, so no refits are needed):
  G  all-apps vs label-free degraded-apps        I  K x sessions             I-b  diversity at equal labels/week
  K  recipe ablations                            L  re-recording interval    J    oracle-label inflation (refit rows)
--check reproduces published BBSE cells first (guards the reimplementation).
OUT: docs/results/LAB_LABELS_W16.md
RUN: python scripts/analysis/lab_labels_w16_tables.py [--check]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'results/critics_repro/lab_labels/points_dense_gpu'
S0, R0 = 0.6246, 0.9161
HEAD, SENS = 'w16_frozen', 'bbse'


def gap(f):
    return 100 * (f - S0) / (R0 - S0)


def load(base, seeds=(0, 1, 2)):
    out = []
    for s in seeds:
        f = D / f'{base}_s{s}.json'
        if f.exists():
            out.append(json.load(open(f)))
    return out


def ae(K, S=1, I=1, suf='', split='equal', scope='all', tau=''):
    return f'{scope}_{split}_K{K}_S{S}_I{I}_L1_client-asn-day_none_shipped_gnone{tau}_mp{suf}'


def m(R, prior):
    return float(np.mean([r['fq_by_prior'][prior] for r in R]))


def sd(R, prior):
    return float(np.std([r['fq_by_prior'][prior] for r in R], ddof=1)) if len(R) > 1 else 0.0


def lw(R):
    return float(np.mean([r['labels_per_week'] for r in R]))


def check():
    """Published BBSE cells (LAB_LABELS_COMPARISONS.md / LAB_LABELS_RECIPE.md) must come back exactly."""
    want = [((5, 1), 0.769), ((1, 1), 0.744), ((100, 8), 0.827), ((1000, 4), 0.814)]
    for (K, S), v in want:
        got = round(m(load(ae(K, S)), 'bbse'), 3)
        assert got == v, (K, S, got, v)
    assert round(m(load(ae(5, suf='_win1')), 'bbse'), 3) == 0.704
    assert round(m(load(ae(100, I=4)), 'bbse'), 3) == 0.768
    assert round(m(load(ae(25, tau='_t0.0094', scope='degraded')), 'bbse'), 3) == 0.751
    print('check: published BBSE cells reproduced')


def interp_curve(S, prior, seed, Ks):
    pts = []
    for K in Ks:
        R = load(ae(K, S), seeds=(seed,))
        if R:
            pts.append((R[0]['labels_per_week'], R[0]['fq_by_prior'][prior]))
    pts.sort()
    x, y = np.log([p[0] for p in pts]), [p[1] for p in pts]
    return lambda L: float(np.interp(np.log(L), x, y)) if x[0] <= np.log(L) <= x[-1] else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    check()
    if a.check:
        return
    T = ['# Lab-labels refit tables, frozen week-16 prior as headline (BBSE = sensitivity)', '',
         'Prior chosen on weeks 17-40 only (user amendment 8): frozen week-16 beat BBSE by +0.0062 mean weekly macro-F1 over all '
         'heads x five budgets (21/25 cells; LAB_LABELS_PRIOR_SELECT.md). Every number below: GPU last-layer refit, dense pool, lag 1, '
         'FQ weeks 41-52, all-180 macro-F1, 3 seeds, same fitted heads and eval rows under both priors. Gap closed vs static 0.6246 / '
         'corrected weekly retrain 0.9161 (eval rows). Source: points_dense_gpu/*_mp*.json.', '']
    # ---------------- I: K x sessions
    Ks = [1, 2, 3, 5, 10, 25, 50, 100, 250, 1000]
    for prior, tag in [(HEAD, 'frozen week-16 prior (headline)'), (SENS, 'BBSE prior (sensitivity)')]:
        T += [f'## I. K x sessions, all-apps, equal split: FQ ({tag}) @ labels/wk', '',
              '| K \\ sessions | S=1 | S=2 | S=4 | S=8 |', '|---|---|---|---|---|']
        for K in Ks:
            row = []
            for S in (1, 2, 4, 8):
                R = load(ae(K, S))
                row.append(f'{m(R, prior):.3f} @ {lw(R):,.0f}' if len(R) == 3 else f'n={len(R)}')
            T.append(f'| {K} | ' + ' | '.join(row) + ' |')
        T.append('')
    # ---------------- I-b: diversity at equal labels/week
    grid = [1500, 3000, 4500, 7000, 13500, 30000, 55000, 85000]
    for prior, tag in [(HEAD, 'frozen week-16 (headline)'), (SENS, 'BBSE (sensitivity)')]:
        T += [f'## I-b. Diversity at equal labels/week, prior = {tag}: FQ interpolated on log labels/wk', '',
              '| labels/wk | S=1 | S=2 | S=4 | S=8 | S=8 - S=1 (per-seed range) |', '|---|---|---|---|---|---|']
        C = {(S, s): interp_curve(S, prior, s, Ks) for S in (1, 2, 4, 8) for s in range(3)}
        for L in grid:
            v = {S: np.mean([C[(S, s)](L) for s in range(3)]) for S in (1, 2, 4, 8)}
            d = [C[(8, s)](L) - C[(1, s)](L) for s in range(3)]
            T.append(f'| {L:,} | ' + ' | '.join(f'{v[S]:.3f}' for S in (1, 2, 4, 8)) +
                     f' | {np.mean(d):+.3f} ({min(d):+.3f}..{max(d):+.3f}) |')
        T.append('')
    # ---------------- G: all-apps vs label-free degraded-apps
    T += ['## G. All-apps vs label-free degraded-apps (tau 0.0094), S=1, equal split', '',
          '| K | all-apps w16: FQ @ labels/wk | degraded w16: FQ @ labels/wk | Δ w16 (seeds) | all-apps BBSE | degraded BBSE | Δ BBSE |',
          '|---|---|---|---|---|---|---|']
    for K in (5, 25, 100, 250, 1000):
        A, Dg = load(ae(K)), load(ae(K, scope='degraded', tau='_t0.0094'))
        if len(A) < 3 or len(Dg) < 3:
            T.append(f'| {K} | n={len(A)} | n={len(Dg)} | | | | |'); continue
        ds = [d['fq_by_prior'][HEAD] - x['fq_by_prior'][HEAD] for x, d in zip(sorted(A, key=lambda r: r['seed']),
                                                                              sorted(Dg, key=lambda r: r['seed']))]
        T.append(f'| {K} | {m(A, HEAD):.3f} @ {lw(A):,.0f} | {m(Dg, HEAD):.3f} @ {lw(Dg):,.0f} | {np.mean(ds):+.3f} '
                 f'({", ".join(f"{x:+.3f}" for x in ds)}) | {m(A, SENS):.3f} | {m(Dg, SENS):.3f} | {m(Dg, SENS) - m(A, SENS):+.3f} |')
    T.append('')
    # ---------------- K: recipe ablations
    V = [('', 'default: accumulate all weeks, cold refit, source cap 150/app'), ('_win1', 'labels windowed to last 1 week'),
         ('_win5', 'labels windowed to last 5 weeks'), ('_win13', 'labels windowed to last 13 weeks'),
         ('_warm', 'warm-started refit (previous week init)'), ('_cap0', 'source cap 0 (no source rows)'),
         ('_cap50', 'source cap 50/app'), ('_capall', 'source: all week-16 rows')]
    T += ['## K. Recipe ablations (all-apps, equal split, S=1): FQ mean ± std (gap closed); Δ vs default', '',
          '| variant | K=5 w16 | Δ w16 | Δ BBSE | K=100 w16 | Δ w16 | Δ BBSE |', '|---|---|---|---|---|---|---|']
    base = {K: load(ae(K)) for K in (5, 100)}
    for suf, name in V:
        row = []
        for K in (5, 100):
            R = load(ae(K, suf=suf))
            if len(R) < 3:
                row += [f'n={len(R)}', '', '']; continue
            dw = m(R, HEAD) - m(base[K], HEAD); db = m(R, SENS) - m(base[K], SENS)
            row += [f'{m(R, HEAD):.3f} ± {sd(R, HEAD):.3f} ({gap(m(R, HEAD)):.0f}%)',
                    '—' if not suf else f'{dw:+.3f}', '—' if not suf else f'{db:+.3f}']
        T.append(f'| {name} | ' + ' | '.join(row) + ' |')
    T.append('')
    # ---------------- L: interval
    T += ['## L. Re-recording interval (all-apps, equal split, S=1; recordings accumulate)', '',
          '| K | every | labels/wk (amortized) | FQ w16 (gap closed) | Δ w16 vs weekly | FQ BBSE | Δ BBSE |', '|---|---|---|---|---|---|---|']
    for K in (5, 100):
        b = load(ae(K))
        for I in (1, 2, 4, 8):
            R = load(ae(K, I=I))
            T.append(f'| {K} | {I} wk | {lw(R):,.0f} | {m(R, HEAD):.3f} ± {sd(R, HEAD):.3f} ({gap(m(R, HEAD)):.0f}%) | '
                     f'{"—" if I == 1 else f"{m(R, HEAD) - m(b, HEAD):+.3f}"} | {m(R, SENS):.3f} | '
                     f'{"—" if I == 1 else f"{m(R, SENS) - m(b, SENS):+.3f}"} |')
    T.append('')
    # ---------------- J: inflation, refit rows
    J = [('MEDIC all-apps, predicted-class ∝BBSE (published selection)', ae(5, suf='_selpred_class_B900')),
         ('uniform-random 900 live flows/wk', ae(5, suf='_selrandom_week_B900')),
         ('lab sessions ∝BBSE (same allocation as the published row)', ae(5, split='bbse')),
         ('lab sessions, equal split (recommended recipe)', ae(5))]
    T += ['## J. Oracle-label inflation, refit rows at ~900 labels/wk (eval rows; 3 seeds)', '',
          '| arm | none | frozen week-16 | BBSE |', '|---|---|---|---|']
    for name, b in J:
        R = load(b)
        T.append(f'| {name} | {m(R, "none"):.3f} | {m(R, HEAD):.3f} | {m(R, SENS):.3f} |' if len(R) == 3 else f'| {name} | n={len(R)} | | |')
    T.append('')
    txt = '\n'.join(T)
    (ROOT / 'docs/results/LAB_LABELS_W16.md').write_text(txt + '\n')
    print(txt)


if __name__ == '__main__':
    main()
