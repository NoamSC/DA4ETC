#!/usr/bin/env python
"""Are the non-Google W08 jumpers (cloudflare-cdnjs, connectad, usercentrics) collateral of the
Google front-end change? Recall / precision Mon-Fri 10-14 Feb vs 17-21 Feb and the top donor
apps of their NEW false positives (flows of other apps predicted as them). Aggregates only.
Output: results/anatomy/b1_w08_collateral.json"""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

B = '/home/anatbr/students/noamshakedc/da4etc/results/anatomy'
r = json.load(open(f'{B}/b1_quic_anatomy.json'))
classes = r['classes']
parts = []
for w in ('2025-W07', '2025-W08'):
    t = pq.read_table(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', columns=['ROWKEY', 'TIME_FIRST', 'DST_ASN']).to_pandas()
    l = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
    l = l[l.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    z = np.load(f'{B}/quic/infer_source_2024-W41/{w}.npz')
    pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
    pr = pr[~pr.index.duplicated()]
    t['app'] = t['ROWKEY'].map(l)
    t['pred'] = t['ROWKEY'].map(pr).map(lambda i: classes[int(i)])
    t['day'] = t['TIME_FIRST'].dt.strftime('%Y-%m-%d')
    parts.append(t[t['app'].isin(classes)])
df = pd.concat(parts)
df['per'] = np.where(df['day'].between('2025-02-10', '2025-02-14'), 'pre', np.where(df['day'].between('2025-02-17', '2025-02-21'), 'post', ''))
out = {}
for a in ['cloudflare-cdnjs', 'connectad', 'usercentrics']:
    rec = {}
    for p in ('pre', 'post'):
        g = df[df.per == p]
        tp = ((g.app == a) & (g.pred == a)).sum(); fp = ((g.app != a) & (g.pred == a)).sum(); fn = ((g.app == a) & (g.pred != a)).sum()
        rec[p] = dict(recall=float(tp / max(tp + fn, 1)), precision=float(tp / max(tp + fp, 1)), fp=int(fp), tp=int(tp))
        rec[p + '_fp_donors'] = g[(g.app != a) & (g.pred == a)]['app'].value_counts().head(5).to_dict()
        rec[p + '_fp_donor_asn'] = g[(g.app != a) & (g.pred == a)]['DST_ASN'].value_counts(normalize=True).head(3).round(2).to_dict()
    out[a] = rec
    print(a, 'recall %.2f->%.2f precision %.2f->%.2f FP %d->%d' % (rec['pre']['recall'], rec['post']['recall'], rec['pre']['precision'], rec['post']['precision'], rec['pre']['fp'], rec['post']['fp']))
    print('   new FP donors post:', rec['post_fp_donors'], ' donor ASN share:', rec['post_fp_donor_asn'])
json.dump(out, open(f'{B}/b1_w08_collateral.json', 'w'), indent=1, default=str)
