#!/usr/bin/env python
"""IMC27 appendix: the side-by-side anatomy numbers on the robustness panels, under the paper step rule (gated) and the
BIC-only rule, with the same machinery as p1_side_by_side.variant (changepoint-week cluster bootstrap, shuffled-week null
with the same rule, NPERM permutations, THR 0.15).

Panels (as a3_anatomy_robustness.py, which reports the BIC-only rule with 20 permutations):
  MM-w1 no break : new MM backbone, WEEK-2022-01 source, weeks 2-52, minus the apps whose step changepoint is at the week-10
                   sensor break (weeks 10/11; ipfixprobe exporter change, not app drift), removed under each rule
  MM-w1 w17-52   : same source, weeks 17-52 only (after the break), reference = week-1 F1
  FS-w16         : FS-Net backbone, week-16 source, weeks 17-52 (results/inference/fsnet_source16)
  QUIC-W33       : QUICEXT-25 model trained on 2024-W33 (eight weeks before the main 2024-W41 source), all later weeks to
                   2025-W22 minus the excluded weeks (b1_train_source.py + b1_infer.py; panel via b1_anatomy.panel)
  QUIC-W41-ft    : the 2024-W41 source fine-tuned 10 more epochs on its own rows (lr 1e-4): the main QUIC model is
                   under-trained (W41 test macro-F1 0.632 -> 0.745); does the anatomy hold for the better model?
Output: results/anatomy/paper/p9_robustness.json, figs/anatomy/paper/tab_robustness.md
Run (CPU): python scripts/anatomy/p9_robustness.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, GATE, fit_all, gate_steps, jdump, md_to_tex  # noqa: E402
from a3_anatomy_robustness import from_cache, from_dir  # noqa: E402
import p1_side_by_side as P1  # noqa: E402
import b1_anatomy as B  # noqa: E402

OUTJ = f'{ROOT}/results/anatomy/paper/p9_robustness.json'
OUTT = f'{ROOT}/figs/anatomy/paper/tab_robustness.md'
W1 = 'figs_repro/isolation_w1/isolation_scores_cache.npz'


def main():
    rng = np.random.default_rng(0)
    lab = lambda w: f'2022-W{int(w):02d}'  # noqa: E731
    res = dict(threshold=P1.THR, gate=GATE, n_perm=P1.NPERM)
    W, F1, N, ref = from_cache(W1, 2)
    fits = fit_all(W, F1, N, ref)
    brk = {c for c, r in fits.items() if r['drop'] > P1.THR and r['step_wins'] and r['step_week'] in (10, 11)}
    ex = dict(bic=brk, gated={c for c in brk if fits[c]['step_pre'] - fits[c]['step_post'] >= GATE})
    res['MM-w1 no break'] = P1.variant('MM-w1 no break', W, F1, N, fits, ex, lab, rng,
                                       'week-1 source, weeks 2-52, minus week-10/11 break apps')
    W, F1, N, ref = from_cache(W1, 17)
    fits = fit_all(W, F1, N, ref)
    res['MM-w1 w17-52'] = P1.variant('MM-w1 w17-52', W, F1, N, fits, dict(bic=set(), gated=set()), lab, rng,
                                     'week-1 source, weeks 17-52, reference = week-1 F1')
    W, F1, N, ref = from_dir('results/inference/fsnet_source16', 16, range(17, 53))
    fits = fit_all(W, F1, N, ref)
    res['FS-w16'] = P1.variant('FS-w16', W, F1, N, fits, dict(bic=set(), gated=set()), lab, rng,
                               'FS-Net backbone, week-16 source, weeks 17-52')
    # do FS-Net's steps fall on the same apps and weeks as the main model's? (gated rule, all TLS apps)
    mm = gate_steps(fit_all(*from_cache('figs_repro/isolation_scores_cache.npz', 17)))
    fs = gate_steps(fits)
    sm = {c for c, r in mm.items() if r['drop'] > P1.THR and r['step_wins']}
    sf = {c for c, r in fs.items() if r['drop'] > P1.THR and r['step_wins']}
    d = [abs(mm[c]['step_week'] - fs[c]['step_week']) for c in sm & sf]
    res['FS-w16']['overlap_with_MM'] = dict(mm_steps=len(sm), fs_steps=len(sf), both=len(sm & sf),
                                            same_week_pm1=int(sum(x <= 1 for x in d)), same_week=int(sum(x == 0 for x in d)))
    for name, run, src, note in (('QUIC-W33', 'source_2024-W33', '2024-W33', 'QUIC, source 2024-W33, later weeks to 2025-W22'),
                                 ('QUIC-W41-first', 'source_2024-W41', '2024-W41',
                                  'QUIC, the first 2024-W41 run (under-trained; the main QUIC model is it + 10 epochs on its own rows)')):
        d = f'{ROOT}/results/anatomy/quic/infer_{run}'
        if not (os.path.isdir(d) and len([f for f in os.listdir(d) if f.endswith('.npz')]) >= 53):
            continue
        weeks, C, _ = B.panel(run)
        idx = {w: i for i, w in enumerate(weeks)}
        ref = np.where(C[idx[src]][3] > 0, B.f1(C[idx[src]]), np.nan)
        fwd = [w for w in weeks if w > src and w not in B.EXCL]
        Wq = np.array([idx[w] for w in fwd], float)
        F1q, Nq = np.stack([B.f1(C[idx[w]]) for w in fwd]), np.stack([C[idx[w]][3] for w in fwd])
        fq = fit_all(Wq, F1q, Nq, ref)
        res[name] = P1.variant(name, Wq, F1q, Nq, fq, dict(bic=set(), gated=set()), lambda w, wk=weeks: wk[int(w)], rng, note)
    jdump(res, OUTJ)
    pct = lambda x: f'{100 * x:.0f}%'  # noqa: E731
    ci = lambda a: f'[{100 * a[0]:.0f}, {100 * a[1]:.0f}]'  # noqa: E731
    L = ['# Anatomy robustness panels (auto-generated by scripts/anatomy/p9_robustness.py)', '',
         f"THR {P1.THR}; step = BIC step with fitted loss >= {GATE:.2f} (paper rule) or BIC only; {P1.NPERM} permutations; "
         'cluster bootstrap over changepoint weeks.', '',
         '| panel | rule | eligible / degraded | step apps | step fraction [cluster CI] | share of lost F1 [cluster CI] | shuffled control (p) | median width (wk) |',
         '|---|---|---|---|---|---|---|---|']
    for name in [n for n in ('MM-w1 no break', 'MM-w1 w17-52', 'FS-w16', 'QUIC-W33', 'QUIC-W41-ft') if n in res]:
        for rule in ('gated', 'bic'):
            r = res[name][rule]
            st = r['stats']
            w = st['median_width_step']
            L.append(f"| {name} | {'step >= 0.10' if rule == 'gated' else 'BIC only'} | {st['n_eligible']} / {st['n_degraded']} | {st['n_step']} | "
                     f"{pct(st['step_fraction'])} {ci(r['ci_cluster']['step_fraction_ci95'])} | {pct(st['lost_mass_share_step'])} "
                     f"{ci(r['ci_cluster']['mass_share_ci95'])} | {pct(r['null']['null_mean'])} (p {r['null']['p_ge_observed']:.3f}) | "
                     f"{'–' if w is None else f'{w:.1f}'} |")
    os.makedirs(os.path.dirname(OUTT), exist_ok=True)
    open(OUTT, 'w').write('\n'.join(L) + '\n')
    open(OUTT.replace('.md', '.tex'), 'w').write(md_to_tex(L, 'scripts/anatomy/p9_robustness.py'))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
