#!/usr/bin/env python
"""Which apps carry the 22-June-2022 flow-size increase? Per app (aggregate only):
mean bytes per flow and p90 packets, week 24 (before) vs weeks 27-28 (after), for every
app with >= 200 flows in both. Marks step group (week-16 fits): cluster (cp 25/26),
other step, no step. Output: results/anatomy/a4e_which_apps.{json,md}"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402
import a2_jump_taxonomy as A  # noqa: E402

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
OUT = f'{ROOT}/results/anatomy/a4e_which_apps'


def week(w, n2i):
    import pyarrow.parquet as pq
    df = pq.read_table(f'{DATASET}/WEEK-2022-{w:02d}/test.parquet',
                       columns=['APP', 'PACKETS', 'PACKETS_REV', 'BYTES', 'BYTES_REV']).to_pandas()
    df = df[df['APP'].isin(n2i)]
    df['by'] = df['BYTES'] + df['BYTES_REV']
    df['pk'] = df['PACKETS'] + df['PACKETS_REV']
    g = df.groupby('APP')
    return pd.DataFrame({'n': g.size(), 'by': g['by'].mean(), 'pk90': g['pk'].quantile(.9)})


def main():
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path(DATASET))
    _, fits = A.static_fits()
    grp = {}
    for c, r in fits.items():
        if r['drop'] > 0.15 and r['step_wins']:
            grp[c] = 'cluster' if r['step_week'] in (25, 26) else 'other_step'
        else:
            grp[c] = 'no_step'
    b = week(24, n2i)
    a = pd.concat([week(27, n2i), week(28, n2i)]).groupby(level=0).mean()
    j = b.join(a, lsuffix='_b', rsuffix='_a', how='inner')
    j = j[(j['n_b'] >= 200) & (j['n_a'] >= 200)]
    j['bytes_ratio'] = j['by_a'] / j['by_b']
    j['pk90_ratio'] = j['pk90_a'] / j['pk90_b']
    j['group'] = [grp.get(n2i[x], 'not_eligible') for x in j.index]
    j = j.sort_values('bytes_ratio', ascending=False)
    summ = {g: dict(n=int((j['group'] == g).sum()),
                    share_bytes_up_50pct=float((j.loc[j['group'] == g, 'bytes_ratio'] > 1.5).mean()),
                    median_bytes_ratio=float(j.loc[j['group'] == g, 'bytes_ratio'].median()))
            for g in ('cluster', 'other_step', 'no_step', 'not_eligible')}
    jdump(dict(summary=summ, apps=j[['bytes_ratio', 'pk90_ratio', 'group']].reset_index().to_dict('records')), OUT + '.json')
    L = ['# Which apps carry the 22-June flow-size increase (week 24 vs weeks 27-28; auto-generated)', '',
         f'summary: {summ}', '', '| app | group | mean bytes/flow ratio | p90 packets ratio |', '|---|---|---|---|']
    for app, r in j.head(40).iterrows():
        L.append(f"| {app} | {r['group']} | {r['bytes_ratio']:.2f} | {r['pk90_ratio']:.2f} |")
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')
    print(summ)


if __name__ == '__main__':
    main()
