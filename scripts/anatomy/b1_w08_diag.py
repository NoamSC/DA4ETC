#!/usr/bin/env python
"""Diagnose the 2025-W08 cluster in QUICEXT-25 (15 of 21 step drops in one week; 12 are
Google services). Day level, 3 Feb - 2 Mar 2025, test split, aggregates only.
For the 15 W08 step apps (group 'W08') and for the 27 apps that never degrade ('stable'):
  - frozen-model recall per day (source 2024-W41)
  - share of flows whose FP_EXT (sorted TLS extension types) was unseen in 2025-W05 (new
    client fingerprints), top QUIC_VERSION share, top DST_ASN share
  - mean QUIC_TLS_EXT_LEN sum (ClientHello extension bytes), mean size of the first 3
    packets (signed by direction), mean PPI_LEN, mean packets per flow
Output: results/anatomy/b1_w08_diag.{json,md}
"""
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
WD = f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks'
LAB = f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1'
INF = f'{ROOT}/results/anatomy/quic/infer_source_2024-W41'
WEEKS = ['2025-W05', '2025-W06', '2025-W07', '2025-W08', '2025-W09']


def ppi_first3(col):
    arr = col.combine_chunks()
    outer = arr.offsets.to_numpy()
    inner = arr.values
    ioff = inner.offsets.to_numpy()
    vals = inner.values.to_numpy()
    out = np.zeros((len(outer) - 1, 3))
    for k, ch in ((0, 1), (1, 2)):           # DIR, SIZE
        pass
    st_d, st_s = ioff[outer[:-1] + 1], ioff[outer[:-1] + 2]
    ln = np.minimum(ioff[outer[:-1] + 3] - st_s, 3)
    for j in range(3):
        m = ln > j
        out[m, j] = vals[st_s[m] + j] * vals[st_d[m] + j]
    return out


def main():
    r = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))
    F = r['fits']
    g8 = [a for a, f in F.items() if f['drop'] > 0.15 and f['step_wins'] and f['step_week_label'] == '2025-W08']
    stable = [a for a, f in F.items() if f['drop'] <= 0.15]
    classes = r['classes']
    frames = []
    for w in WEEKS:
        t = pq.read_table(f'{WD}/{w}/test.parquet', columns=['ROWKEY', 'TIME_FIRST', 'FP_EXT', 'QUIC_VERSION', 'DST_ASN',
                                                             'QUIC_TLS_EXT_LEN', 'PPI', 'PPI_LEN', 'PACKETS', 'PACKETS_REV'])
        f3 = ppi_first3(t['PPI'])
        el = t['QUIC_TLS_EXT_LEN'].combine_chunks()
        off = el.offsets.to_numpy()
        ext_sum = np.add.reduceat(np.r_[el.values.to_numpy(), 0], off[:-1]) * (np.diff(off) > 0)
        df = t.drop(['PPI', 'QUIC_TLS_EXT_LEN']).to_pandas()
        df['ext_bytes'] = ext_sum
        for j in range(3):
            df[f'p{j + 1}'] = f3[:, j]
        df['pk'] = df['PACKETS'] + df['PACKETS_REV']
        lab = pd.read_parquet(f'{LAB}/{w}.parquet')
        lab = lab[lab['SPLIT'] == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
        df['APP'] = df['ROWKEY'].map(lab)
        z = np.load(f'{INF}/{w}.npz')
        pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
        pr = pr[~pr.index.duplicated()]
        df['pred'] = df['ROWKEY'].map(pr).map(lambda i: classes[int(i)] if pd.notna(i) else None)
        df['day'] = df['TIME_FIRST'].dt.strftime('%Y-%m-%d')
        df['week'] = w
        frames.append(df[df['APP'].isin(g8 + stable)])
        print(w, len(frames[-1]), flush=True)
    df = pd.concat(frames)
    df['grp'] = np.where(df['APP'].isin(g8), 'W08', 'stable')
    base_fp = set(df.loc[df['week'] == '2025-W05', 'FP_EXT'])
    df['new_fp'] = ~df['FP_EXT'].isin(base_fp)
    df['ok'] = df['APP'] == df['pred']
    rows = []
    for (grp, day), g in df.groupby(['grp', 'day']):
        if len(g) < 500:
            continue
        rows.append(dict(grp=grp, day=day, n=len(g), recall=float(g['ok'].mean()), new_fp=float(g['new_fp'].mean()),
                         top_qv=float(g['QUIC_VERSION'].value_counts(normalize=True).iloc[0]),
                         top_asn=float(g['DST_ASN'].value_counts(normalize=True).iloc[0]),
                         ext_bytes=float(g['ext_bytes'].mean()), p1=float(g['p1'].mean()), p2=float(g['p2'].mean()),
                         p3=float(g['p3'].mean()), ppi_len=float(g['PPI_LEN'].mean()), pk=float(g['pk'].mean())))
    per_app = {}
    for a in g8:
        g = df[df['APP'] == a]
        pre, post = g[g['week'].isin(['2025-W05', '2025-W06'])], g[g['week'].isin(['2025-W08', '2025-W09'])]
        if len(pre) and len(post):
            per_app[a] = dict(recall=[float(pre['ok'].mean()), float(post['ok'].mean())],
                              new_fp_post=float(post['new_fp'].mean()),
                              p1=[float(pre['p1'].mean()), float(post['p1'].mean())],
                              p2=[float(pre['p2'].mean()), float(post['p2'].mean())],
                              ext_bytes=[float(pre['ext_bytes'].mean()), float(post['ext_bytes'].mean())],
                              top_asn_share=[float(pre['DST_ASN'].value_counts(normalize=True).iloc[0]),
                                             float(post['DST_ASN'].value_counts(normalize=True).iloc[0])])
    json.dump(dict(apps_w08=g8, n_stable=len(stable), daily=rows, per_app=per_app),
              open(f'{ROOT}/results/anatomy/b1_w08_diag.json', 'w'), indent=1)
    L = ['# QUICEXT-25 2025-W08 cluster: day-level diagnosis (auto-generated)', '', f'W08 apps: {g8}', '',
         '| group | day | flows | recall | new FP share | top QUIC version share | top ASN share | ClientHello ext bytes | pkt1 / pkt2 / pkt3 size (signed) | PPI_LEN | packets |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for x in rows:
        L.append(f"| {x['grp']} | {x['day']} | {x['n']} | {x['recall']:.3f} | {x['new_fp']:.3f} | {x['top_qv']:.3f} | {x['top_asn']:.3f} | "
                 f"{x['ext_bytes']:.0f} | {x['p1']:.0f} / {x['p2']:.0f} / {x['p3']:.0f} | {x['ppi_len']:.1f} | {x['pk']:.1f} |")
    L += ['', '| W08 app | recall W05-06 -> W08-09 | new FP share after | pkt1 | pkt2 | ext bytes | top ASN share |', '|---|---|---|---|---|---|---|']
    for a, v in per_app.items():
        L.append(f"| {a} | {v['recall'][0]:.2f} -> {v['recall'][1]:.2f} | {v['new_fp_post']:.2f} | {v['p1'][0]:.0f} -> {v['p1'][1]:.0f} | "
                 f"{v['p2'][0]:.0f} -> {v['p2'][1]:.0f} | {v['ext_bytes'][0]:.0f} -> {v['ext_bytes'][1]:.0f} | "
                 f"{v['top_asn_share'][0]:.2f} -> {v['top_asn_share'][1]:.2f} |")
    open(f'{ROOT}/results/anatomy/b1_w08_diag.md', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
