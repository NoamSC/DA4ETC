#!/usr/bin/env python
"""Decode the top QUICEXT-25 client fingerprints around 17 Feb 2025 (sorted TLS extension type
lists; no client identifiers) and split the W08 apps' recall into top fingerprints vs the rest.
Output: results/anatomy/b1_w08_fp_decode.json"""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

B = '/home/anatbr/students/noamshakedc/da4etc/results/anatomy'
r = json.load(open(f'{B}/b1_quic_anatomy.json'))
F, classes = r['fits'], r['classes']
w8 = [a for a, f in F.items() if f['drop'] > 0.15 and f['step_wins'] and f['step_week_label'] == '2025-W08']
parts = []
for w in ('2025-W07', '2025-W08'):
    t = pq.read_table(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet',
                      columns=['ROWKEY', 'TIME_FIRST', 'FP_EXT', 'QUIC_TLS_EXT_TYPE', 'QUIC_USER_AGENT']).to_pandas()
    l = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
    l = l[l.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    z = np.load(f'{B}/quic/infer_source_2024-W41/{w}.npz')
    pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
    pr = pr[~pr.index.duplicated()]
    t['APP'] = t['ROWKEY'].map(l)
    t = t[t['APP'].isin(w8)]
    t['ok'] = t['ROWKEY'].map(pr).map(lambda i: classes[int(i)]) == t['APP']
    t['day'] = t['TIME_FIRST'].dt.strftime('%Y-%m-%d')
    parts.append(t)
df = pd.concat(parts)
df['per'] = np.where(df['day'].between('2025-02-10', '2025-02-14'), 'pre', np.where(df['day'].between('2025-02-17', '2025-02-21'), 'post', None))
df = df[df['per'].notna()]
df['fp'] = df['FP_EXT'].map(lambda v: f'{int(v) & 0xffffffff:08x}')
vc = df[df.per == 'pre']['fp'].value_counts()
top = list(vc.index[:10])
out = {'n_fingerprints_pre': int(df[df.per == 'pre']['fp'].nunique()), 'n_fingerprints_post': int(df[df.per == 'post']['fp'].nunique()),
       'top10_share_pre': float(vc.head(10).sum() / vc.sum())}
rest = df[~df['fp'].isin(top)]
out['rest'] = dict(share=[float((~df[df.per == p]['fp'].isin(top)).mean()) for p in ('pre', 'post')],
                   recall=[float(rest[rest.per == p]['ok'].mean()) for p in ('pre', 'post')])
dec = {}
for fp in top + ['5b18a005', '1c1130a3', 'ccafc8ba', '7f6c050b']:
    g = df[df['fp'] == fp]
    if not len(g):
        continue
    ext = sorted(int(x) for x in g['QUIC_TLS_EXT_TYPE'].iloc[0])
    ua = g['QUIC_USER_AGENT'].replace('', np.nan).dropna()
    dec[fp] = dict(ext_types=ext, n_ext=len(ext), has_17513_alps=17513 in ext, has_65037_ech=65037 in ext,
                   has_41_psk=41 in ext, has_57_qtp=57 in ext, ua_share=float(len(ua) / len(g)),
                   ua_example=(ua.iloc[0][:60] if len(ua) else None),
                   recall=[float(g[g.per == p]['ok'].mean()) if (g.per == p).any() else None for p in ('pre', 'post')])
out['decoded'] = dec
json.dump(out, open(f'{B}/b1_w08_fp_decode.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'decoded'}))
for fp, v in dec.items():
    print(fp, 'n_ext', v['n_ext'], 'ALPS' if v['has_17513_alps'] else '-', 'ECH' if v['has_65037_ech'] else '-', 'PSK' if v['has_41_psk'] else '-',
          'UA %.2f %s' % (v['ua_share'], v['ua_example']), 'recall', v['recall'], v['ext_types'])
