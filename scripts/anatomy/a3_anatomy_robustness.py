#!/usr/bin/env python
"""A3: robustness of the step-vs-ramp anatomy across source week and backbone.

Same canonical e4 procedure (scripts/analysis/e4_step_vs_ramp_sweep.py,
imported read-only via anat_common.fit_all) on:
  MM-w16-old  old multimodal backbone, week-16 source (figs/isolation_w16 cache)
              -> reproduces the 77% / 80% / 1.9 wk headline
  MM-w16      new multimodal backbone, week-16 source (figs_repro cache; paper text)
  MM-w1       new backbone, WEEK-2022-01 source (figs_repro/isolation_w1 cache,
              built from results/inference_repro/week_1_vanilla), variants:
                a) all forward weeks 2-52 (week 10 sensor break included)
                b) a) minus apps whose changepoint is at the week-10 break (10/11)
                c) post-break regime: weeks 11-52 only, reference = median F1 of the
                   first 3 present weeks >= 11 (drop measured from the post-break level)
                d) week-16 window: weeks 17-52 only, reference = week-1 F1
  FS-w16      FS-Net backbone, week-16 source (results/inference/fsnet_source16;
              ~36k rows/week, so fewer class-weeks reach Ntrue >= 30)
Stats per threshold (0.10-0.25): n degraded, step fraction, lost-F1 mass share in
steps, median 10-90% transition width (all degraded; step-winners only); app
bootstrap 95% CI (THR 0.15); permutation null (week order shuffled per app,
20 perms) for the step fraction.
Outputs: results/anatomy/a3_anatomy_robustness.json, .md
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import (ROOT, N_PRESENT, fit_all, anatomy_stats,  # noqa: E402
                         load_counts, f1_from_counts, jdump, fit_step, fit_lin, bic)

OUT = f'{ROOT}/results/anatomy/a3_anatomy_robustness'
THRS = [0.10, 0.15, 0.20, 0.25]
NBOOT = 1000
NPERM = 20


def from_cache(path, fwd_min, wk_lo=None, wk_hi=52, exclude=()):
    c = np.load(f'{ROOT}/{path}', allow_pickle=True)
    wk = c['week_nums']
    m = (wk >= (wk_lo or fwd_min)) & (wk <= wk_hi) & ~np.isin(wk, list(exclude))
    return wk[m], c['F1_true'][m], c['Ntrue'][m], c['f1_ref']


def from_dir(d, src, fwd):
    cnt = load_counts(d, [src] + list(fwd))
    f1_ref, _, _ = f1_from_counts(cnt[src])
    f1_ref = np.where(cnt[src][3] > 0, f1_ref, np.nan)
    W = [w for w in fwd if w in cnt]
    return (np.array(W), np.stack([f1_from_counts(cnt[w])[0] for w in W]),
            np.stack([cnt[w][3] for w in W]), f1_ref)


def boot_ci(fits, thr, rng):
    deg = [r for r in fits.values() if r['drop'] > thr]
    d = np.array([r['drop'] for r in deg])
    s = np.array([r['step_wins'] for r in deg], float)
    idx = rng.integers(0, len(deg), size=(NBOOT, len(deg)))
    frac = s[idx].mean(1)
    mass = (d[idx] * s[idx]).sum(1) / d[idx].sum(1)
    return dict(step_fraction_ci95=[float(np.percentile(frac, 2.5)), float(np.percentile(frac, 97.5))],
                mass_share_ci95=[float(np.percentile(mass, 2.5)), float(np.percentile(mass, 97.5))])


def perm_null(W, F1, N, fits, thr, rng):
    """Step fraction when each degraded app's week order is shuffled."""
    present = (N >= N_PRESENT) & np.isfinite(F1)
    deg = [c for c, r in fits.items() if r['drop'] > thr]
    wins = []
    for _ in range(NPERM):
        k = 0
        for c in deg:
            m = present[:, c]
            x = W[m].astype(float)
            y = rng.permutation(F1[m, c])
            n = len(y)
            k += bic(fit_step(x, y)[0], n, 3) < bic(fit_lin(x, y), n, 2)
        wins.append(k / len(deg))
    return dict(null_step_fraction_mean=float(np.mean(wins)),
                null_step_fraction_p95=float(np.percentile(wins, 95)), n_perm=NPERM)


def step_week_hist(fits, thr):
    deg = [r for r in fits.values() if r['drop'] > thr and r['step_wins']]
    h = {}
    for r in deg:
        h[r['step_week']] = h.get(r['step_week'], 0) + 1
    return dict(sorted(h.items()))


def edge_classes(W, F1, N, fits):
    """Step apps whose changepoint sits at the first (i=2) or last (i=n-3)
    allowed index of fit_step: boundary-clamped changepoints."""
    present = (N >= N_PRESENT) & np.isfinite(F1)
    first, last = set(), set()
    for c, r in fits.items():
        x = W[present[:, c]]
        if r['step_week'] == x[2]:
            first.add(c)
        if r['step_week'] == x[len(x) - 3]:
            last.add(c)
    return first, last


def summarize(name, W, F1, N, ref, rng, note, exclude_cls=None, extra=None):
    fits = fit_all(W, F1, N, ref)
    if exclude_cls is not None:
        fits = {c: r for c, r in fits.items() if c not in exclude_cls}
    rows = [anatomy_stats(fits, t) for t in THRS]
    first, last = edge_classes(W, F1, N, fits)
    deg = {c for c, r in fits.items() if r['drop'] > 0.15 and r['step_wins']}
    noedge = {c: r for c, r in fits.items() if c not in (first | last) or not r['step_wins']}
    edge = dict(n_step_at_first_allowed=len(deg & first), n_step_at_last_allowed=len(deg & last),
                thr015_without_edge_steps=anatomy_stats(
                    {c: r for c, r in fits.items() if c not in ((first | last) & deg)}, 0.15),
                note_noedge='edge-clamped step apps removed (counts as if never degraded)')
    del noedge
    rec = dict(name=name, note=note, weeks=[int(W.min()), int(W.max())],
               n_weeks=int(len(W)), sweep=rows,
               ci_thr015=boot_ci(fits, 0.15, rng),
               null_thr015=perm_null(W, F1, N, fits, 0.15, rng),
               step_week_hist_thr015=step_week_hist(fits, 0.15), edge=edge)
    if extra:
        rec.update(extra)
    print(name, {k: rows[1].get(k) for k in ('n_degraded', 'step_fraction',
                                             'lost_mass_share_step', 'median_width_all',
                                             'median_width_step')}, flush=True)
    return rec, fits


def main():
    rng = np.random.default_rng(0)
    res = {}
    # old backbone headline
    W, F1, N, ref = from_cache('figs/isolation_w16/isolation_scores_cache.npz', 17)
    res['MM-w16-old'], _ = summarize('MM-w16-old', W, F1, N, ref, rng,
                                     'old backbone; source of the 77/80/1.9 headline')
    # new backbone (paper text)
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    res['MM-w16'], _ = summarize('MM-w16', W, F1, N, ref, rng, 'new backbone (paper)')
    # week-1 source, new backbone
    p1 = 'figs_repro/isolation_w1/isolation_scores_cache.npz'
    W, F1, N, ref = from_cache(p1, 2)
    res['MM-w1-a_all'], fits_a = summarize('MM-w1-a_all', W, F1, N, ref, rng,
                                           'weeks 2-52 incl. week-10 break')
    brk = {c for c, r in fits_a.items() if r['drop'] > 0.15 and r['step_wins']
           and r['step_week'] in (10, 11)}
    res['MM-w1-b_nobreak'], _ = summarize(
        'MM-w1-b_nobreak', W, F1, N, ref, rng,
        'a) minus apps with changepoint at week 10/11 (classes removed at every THR)',
        exclude_cls=brk, extra=dict(n_removed_break_apps=len(brk)))
    W, F1, N, _ = from_cache(p1, 11)
    present = (N >= N_PRESENT) & np.isfinite(F1)
    ref_c = np.full(F1.shape[1], np.nan)
    for c in range(F1.shape[1]):
        v = F1[present[:, c], c][:3]
        if len(v) == 3:
            ref_c[c] = np.median(v)
    res['MM-w1-c_postbreak'], _ = summarize(
        'MM-w1-c_postbreak', W, F1, N, ref_c, rng,
        'weeks 11-52; reference = median F1 of first 3 present weeks >= 11')
    W, F1, N, ref = from_cache(p1, 17)
    res['MM-w1-d_w17_52'], _ = summarize('MM-w1-d_w17_52', W, F1, N, ref, rng,
                                         'weeks 17-52; reference = week-1 F1')
    # FS-Net backbone
    W, F1, N, ref = from_dir('results/inference/fsnet_source16', 16, range(17, 53))
    res['FS-w16'], _ = summarize('FS-w16', W, F1, N, ref, rng,
                                 'FS-Net backbone, ~36k rows/week')
    jdump(res, OUT + '.json')
    write_md(res)
    print('wrote', OUT + '.json')


def f(x, p=3):
    return '–' if x is None else f'{x:.{p}f}'


def write_md(res):
    L = ['# A3 anatomy robustness (auto-generated)', '',
         '| panel | weeks | THR | eligible | degraded | step | step frac [CI] | null frac | mass in steps [CI] | med width all | med width steps |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for k, r in res.items():
        for s in r['sweep']:
            ci = r['ci_thr015'] if s['threshold'] == 0.15 else None
            sf = f(s.get('step_fraction'))
            ms = f(s.get('lost_mass_share_step'))
            nul = f(r['null_thr015']['null_step_fraction_mean']) if ci else ''
            if ci:
                sf += f" [{f(ci['step_fraction_ci95'][0], 2)},{f(ci['step_fraction_ci95'][1], 2)}]"
                ms += f" [{f(ci['mass_share_ci95'][0], 2)},{f(ci['mass_share_ci95'][1], 2)}]"
            L.append(f"| {k} | {r['weeks'][0]}-{r['weeks'][1]} | {s['threshold']} | {s['n_eligible']} | "
                     f"{s['n_degraded']} | {s.get('n_step', '–')} | {sf} | {nul} | {ms} | "
                     f"{f(s.get('median_width_all'), 2)} | {f(s.get('median_width_step'), 2)} |")
    L += ['', '| panel | step apps at first allowed cp | at last allowed cp | THR .15 without edge: degraded / step frac / mass / width all / width steps |',
          '|---|---|---|---|']
    for k, r in res.items():
        e = r['edge']
        s = e['thr015_without_edge_steps']
        L.append(f"| {k} | {e['n_step_at_first_allowed']} | {e['n_step_at_last_allowed']} | {s['n_degraded']} / "
                 f"{f(s.get('step_fraction'))} / {f(s.get('lost_mass_share_step'))} / {f(s.get('median_width_all'), 2)} / {f(s.get('median_width_step'), 2)} |")
    L.append('')
    for k, r in res.items():
        L.append(f"- {k}: {r['note']}; step-week histogram (THR 0.15): {r['step_week_hist_thr015']}"
                 + (f"; removed break apps: {r['n_removed_break_apps']}" if 'n_removed_break_apps' in r else ''))
    with open(OUT + '.md', 'w') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
