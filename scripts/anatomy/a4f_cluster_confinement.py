#!/usr/bin/env python
"""Is each weeks-25/26 step explained by the 22-June flow-size change?

For each step app (week-16 fits, drop > 0.15) with changepoint t*, using the A2 row
cache (frozen-model predictions + raw features), pre = t*-3..t*-1, post = t*..t*+2:
  'old-size' post flows: log total bytes AND total packets within the app's pre-window
  [p1, p99] range; 'new-size' = the rest.
  recall drop of old-size flows = R_pre - R_post(old-size)
  share of the recall loss carried by new-size flows = s_new (R_pre - R_new) / (R_pre - R_post)
Verdict: event-explained if new-size flows carry >= 60% of the loss AND old-size flows
lose < 0.10 recall; app-change if old-size flows lose >= 0.10; else mixed/none.
Run for the cluster (cp 25/26) and, as a control, all other step apps.
Output: results/anatomy/a4f_cluster_confinement.{json,md}"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402
import a2_jump_taxonomy as A  # noqa: E402

OUT = f'{ROOT}/results/anatomy/a4f_cluster_confinement'
# A2 cache feature layout: 30 signed sizes, 30 log IPT, then DURATION, log1p BYTES,
# log1p BYTES_REV, PACKETS, PACKETS_REV, PPI_LEN, PPI_ROUNDTRIPS
IB, IBR, IP, IPR = 61, 62, 63, 64


def size_feats(X):
    by = np.log1p(np.expm1(X[:, IB]) + np.expm1(X[:, IBR]))
    pk = X[:, IP] + X[:, IPR]
    return by, pk


def main():
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path(A.DATASET))
    names = {v: k for k, v in n2i.items()}
    _, fits = A.static_fits()
    cache = A.load_cache()
    rows = {}
    for c, r in fits.items():
        if not (r['drop'] > 0.15 and r['step_wins']):
            continue
        t = r['step_week']
        P = A.pooled_window(cache, c, [w for w in (t - 3, t - 2, t - 1) if w >= 16])
        Q = A.pooled_window(cache, c, [w for w in (t, t + 1, t + 2) if w <= 52])
        if P is None or Q is None or len(P['label']) < 100 or len(Q['label']) < 100:
            continue
        bp, pp = size_feats(P['feat'])
        bq, pq_ = size_feats(Q['feat'])
        lo_b, hi_b = np.percentile(bp, [1, 99])
        lo_p, hi_p = np.percentile(pp, [1, 99])
        old = (bq >= lo_b) & (bq <= hi_b) & (pq_ >= lo_p) & (pq_ <= hi_p)
        okP, okQ = P['pred'] == c, Q['pred'] == c
        Rpre, Rpost = okP.mean(), okQ.mean()
        L = Rpre - Rpost
        s_new = 1 - old.mean()
        R_old = okQ[old].mean() if old.any() else np.nan
        R_new = okQ[~old].mean() if (~old).any() else np.nan
        share_new = (s_new * (Rpre - R_new) / L) if (L > 0.02 and (~old).any()) else None
        drop_old = Rpre - R_old
        if L < 0.05:
            v = 'no own-recall loss (precision-driven)'
        elif drop_old >= 0.10:
            v = 'app change (old-size flows also fail)'
        elif share_new is not None and share_new >= 0.6:
            v = 'event-explained (loss on new-size flows)'
        else:
            v = 'mixed / small'
        rows[names[c]] = dict(t=t, cluster=t in (25, 26), drop=r['drop'], R_pre=Rpre, R_post=Rpost,
                              share_new_size_flows=s_new, recall_drop_old_size=drop_old,
                              loss_share_new_size=share_new, verdict=v)
    summ = {}
    for k, sel in (('cluster', True), ('other_step', False)):
        vs = [x['verdict'] for x in rows.values() if x['cluster'] == sel]
        summ[k] = {v: vs.count(v) for v in sorted(set(vs))}
        summ[k]['n'] = len(vs)
        summ[k]['median_share_new_size_flows'] = float(np.median([x['share_new_size_flows'] for x in rows.values() if x['cluster'] == sel]))
    jdump(dict(summary=summ, apps=rows), OUT + '.json')
    L = ['# Weeks 25-26 cluster: is each step explained by the 22-June flow-size change? (auto-generated)', '',
         f'summary: {summ}', '', '| app | t* | cluster | share of post flows outside pre size range | recall drop, old-size flows | share of loss on new-size flows | verdict |',
         '|---|---|---|---|---|---|---|']
    for a, x in sorted(rows.items(), key=lambda kv: (not kv[1]['cluster'], kv[1]['t'])):
        if not x['cluster']:
            continue
        f = lambda v: '–' if v is None else f'{v:.2f}'  # noqa: E731
        L.append(f"| {a} | {x['t']} | yes | {f(x['share_new_size_flows'])} | {f(x['recall_drop_old_size'])} | "
                 f"{f(x['loss_share_new_size'])} | {x['verdict']} |")
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')
    print(summ)


if __name__ == '__main__':
    main()
