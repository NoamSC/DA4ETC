#!/usr/bin/env python
"""TLS-Year22 (week-16 source, new MM backbone): do step apps that share a serving network
(dominant DST_ASN) jump together more often than chance?

Step apps: canonical e4 fits, drop > 0.15, step wins (100 apps). Changepoint = step_week.
Dominant DST_ASN per app: most frequent DST_ASN among the app's flows in weeks 16-20 (10%
sample, metadata join), kept if it holds >= 50% of the app's flows; else 'mixed' (excluded).
Co-jump: two apps' changepoints within +-1 week (also exact week). Same-ASN pairs vs pairs on
different ASNs; null: changepoints permuted across the step apps (10,000 permutations, ASN
labels fixed); p = share of permutations with a same-ASN co-jump rate >= observed. Repeated
without the apps whose changepoint is in the 22 June window (weeks 25-26).
Output: results/anatomy/a10_tls_asn_cojump.{json,md} (ASN numbers and app names only).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, fit_all, jdump  # noqa: E402
from a3_anatomy_robustness import from_cache  # noqa: E402

META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
NPERM = 10000


def _pairs(groups):
    iu = np.triu_indices(len(groups), 1)
    same = groups[iu[0]] == groups[iu[1]]
    return iu, same


def test(weeks, groups, rng):
    iu, same = _pairs(groups)
    out = {}
    perms = np.stack([rng.permutation(weeks) for _ in range(NPERM)])          # (P, n)
    dperm = np.abs(perms[:, iu[0]] - perms[:, iu[1]])                         # (P, pairs)
    d = np.abs(weeks[iu[0]] - weeks[iu[1]])
    for tol in (0, 1):
        obs_same = float((d[same] <= tol).mean())
        obs_diff = float((d[~same] <= tol).mean())
        null = (dperm[:, same] <= tol).mean(1)
        out[f'tol{tol}'] = dict(same_asn_pairs=int(same.sum()), diff_asn_pairs=int((~same).sum()),
                                same_asn_rate=obs_same, diff_asn_rate=obs_diff, null_mean=float(null.mean()),
                                null_p95=float(np.percentile(null, 95)), p_value=float((null >= obs_same).mean()),
                                ratio_to_null=float(obs_same / null.mean()) if null.mean() > 0 else None)
    return out


def main():
    from pathlib import Path
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2'))
    names = {v: k for k, v in n2i.items()}
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    fits = fit_all(W, F1, N, ref)
    step = {c: r['step_week'] for c, r in fits.items() if r['drop'] > 0.15 and r['step_wins']}
    lab, asn = [], []
    for w in range(16, 21):
        m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
        lab.append(m['label'])
        asn.append(m['dst_asn'])
    df = pd.DataFrame({'c': np.concatenate(lab), 'asn': np.concatenate(asn)})
    df = df[df['c'].isin(list(step))]
    dom = df.groupby('c')['asn'].agg(lambda s: s.value_counts(normalize=True).index[0])
    shr = df.groupby('c')['asn'].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    apps = [c for c in step if c in dom.index and shr[c] >= 0.5]
    rng = np.random.default_rng(0)
    res = dict(n_step_apps=len(step), n_with_dominant_asn=len(apps))
    weeks = np.array([step[c] for c in apps])
    groups = np.array([dom[c] for c in apps])
    res['all'] = test(weeks, groups, rng)
    keep = ~np.isin(weeks, [25, 26])
    res['without_wk25_26'] = test(weeks[keep], groups[keep], rng)
    res['n_without_wk25_26'] = int(keep.sum())
    by = {}
    for a, c in zip(groups, apps):
        by.setdefault(int(a), []).append((names[c], int(step[c])))
    res['asn_groups'] = {str(a): sorted(v, key=lambda x: x[1]) for a, v in sorted(by.items(), key=lambda kv: -len(kv[1])) if len(v) >= 2}
    jdump(res, f'{ROOT}/results/anatomy/a10_tls_asn_cojump.json')
    L = ['# TLS-Year22: do step apps sharing a dominant DST_ASN jump together? (auto-generated)', '',
         f"Step apps {len(step)}; with a dominant ASN (>= 50% of flows, weeks 16-20) {len(apps)}.", '',
         '| set | window | same-ASN pairs | co-jump rate, same ASN | co-jump rate, different ASN | permutation null (mean / p95) | ratio to null | p |',
         '|---|---|---|---|---|---|---|---|']
    for k, lab_ in (('all', 'all step apps'), ('without_wk25_26', 'without wk 25-26')):
        for tol in ('tol0', 'tol1'):
            x = res[k][tol]
            L.append(f"| {lab_} | {'same week' if tol == 'tol0' else '+-1 week'} | {x['same_asn_pairs']} | {x['same_asn_rate']:.3f} | "
                     f"{x['diff_asn_rate']:.3f} | {x['null_mean']:.3f} / {x['null_p95']:.3f} | {x['ratio_to_null']:.2f} | {x['p_value']:.4f} |")
    L += ['', 'ASN groups with >= 2 step apps (app, changepoint week):', '']
    for a, v in res['asn_groups'].items():
        L.append(f"- AS{a}: " + ', '.join(f'{n} ({w})' for n, w in v))
    open(f'{ROOT}/results/anatomy/a10_tls_asn_cojump.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
