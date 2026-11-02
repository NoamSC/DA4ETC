#!/usr/bin/env python
"""Validation checks for claims in the reply to J. Luxemburk (22 June 2022), aggregates only.
 1. Paired clients (same SRC_IP, same never-drop app, >= 3 flows in both weeks): DURATION
    median / p90 / p99 / max of their flows, week 24 vs 26 (and controls 21 vs 23, 28 vs 30).
 2. Per-app mean bytes/flow growth, event (week 24 vs weeks 27-28) against controls with
    the same spacing and no event (week 20 vs 23-24; week 29 vs 32-33): share of apps with
    ratio > 1.5, > 5, < 2/3 (apps with >= 200 flows in both).
 3. New (emergent) JA3 / DST_ASN shares of post-changepoint flows for named apps (A2 cache).
Output: results/anatomy/a9_email_checks.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402
import a2_jump_taxonomy as A  # noqa: E402

DATASET = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'


def paired_durations(stable):
    import pyarrow.parquet as pq
    out = {}
    fr = {}
    for w in (21, 23, 24, 26, 28, 30):
        m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
        sel = np.isin(m['label'], stable)
        t = pq.read_table(DATASET / f'WEEK-2022-{w:02d}' / 'test.parquet', columns=['ID', 'DURATION']).to_pandas().set_index('ID')
        fr[w] = pd.DataFrame({'cls': m['label'][sel], 'client': m['src_ip'][sel],
                              'dur': t.loc[m['id'][sel], 'DURATION'].to_numpy()})
    for a, b in ((24, 26), (21, 23), (28, 30)):
        ca = fr[a].groupby(['cls', 'client']).size()
        cb = fr[b].groupby(['cls', 'client']).size()
        keep = set(ca[ca >= 3].index) & set(cb[cb >= 3].index)
        res = {}
        for w in (a, b):
            k = pd.Series(list(zip(fr[w]['cls'], fr[w]['client']))).isin(keep).to_numpy()
            d = fr[w]['dur'].to_numpy()[k]
            res[str(w)] = dict(n=int(k.sum()), median=float(np.median(d)), p90=float(np.percentile(d, 90)),
                               p99=float(np.percentile(d, 99)), max=float(d.max()))
        out[f'{a}vs{b}'] = res
    return out


def bytes_growth():
    import pyarrow.parquet as pq

    def wk(ws):
        parts = []
        for w in ws:
            df = pq.read_table(DATASET / f'WEEK-2022-{w:02d}' / 'test.parquet',
                               columns=['APP', 'BYTES', 'BYTES_REV']).to_pandas()
            parts.append(pd.DataFrame({'app': df['APP'], 'by': df['BYTES'] + df['BYTES_REV']}))
        d = pd.concat(parts)
        g = d.groupby('app')['by']
        return pd.DataFrame({'n': g.size() / len(ws), 'by': g.mean()})
    out = {}
    for name, a, b in (('event 24 vs 27-28', [24], [27, 28]), ('control 20 vs 23-24', [20], [23, 24]),
                       ('control 29 vs 32-33', [29], [32, 33])):
        A_, B_ = wk(a), wk(b)
        j = A_.join(B_, lsuffix='_a', rsuffix='_b', how='inner')
        j = j[(j['n_a'] >= 200) & (j['n_b'] >= 200)]
        r = j['by_b'] / j['by_a']
        out[name] = dict(n_apps=int(len(j)), share_gt_1p5=float((r > 1.5).mean()), share_gt_5=float((r > 5).mean()),
                         share_lt_2_3=float((r < 2 / 3).mean()), share_lt_1=float((r < 1).mean()))
        print(name, out[name], flush=True)
    return out


def emergent(names):
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(DATASET)
    _, fits = A.static_fits()
    cache = A.load_cache()
    out = {}
    for a in names:
        c = n2i[a]
        t = fits[c]['step_week']
        P = A.pooled_window(cache, c, [t - 3, t - 2, t - 1])
        Q = A.pooled_window(cache, c, [t, t + 1, t + 2])
        eJ = A.emergent(P['ja3'], Q['ja3'], 3.0, 0.002)
        eA = A.emergent(P['asn'], Q['asn'], 3.0, 0.002)
        uJ = set(np.unique(Q['ja3'])) - set(np.unique(P['ja3']))
        uA = set(np.unique(Q['asn'])) - set(np.unique(P['asn']))
        out[a] = dict(changepoint_week=int(t),
                      share_post_flows_emergent_ja3=float(np.isin(Q['ja3'], list(eJ)).mean()),
                      share_post_flows_unseen_ja3=float(np.isin(Q['ja3'], list(uJ)).mean()),
                      share_post_flows_emergent_asn=float(np.isin(Q['asn'], list(eA)).mean()),
                      share_post_flows_unseen_asn=float(np.isin(Q['asn'], list(uA)).mean()))
        print(a, out[a], flush=True)
    return out


def main():
    _, fits = A.static_fits()
    stable = sorted(c for c, r in fits.items() if r['drop'] <= 0.15)
    res = dict(paired_durations=paired_durations(stable))
    print(json.dumps(res['paired_durations'], indent=1), flush=True)
    res['bytes_growth'] = bytes_growth()
    res['emergent'] = emergent(['xiaomi-tracking', 'teams', 'vsb-sso', 'signageos', 'amazon-prime'])
    jdump(res, f'{ROOT}/results/anatomy/a9_email_checks.json')


if __name__ == '__main__':
    main()
