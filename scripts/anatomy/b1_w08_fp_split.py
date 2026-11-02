#!/usr/bin/env python
"""17 Feb 2025 (QUICEXT-25): is the recall drop of the 15 W08 apps confined to particular
client fingerprints (FP_EXT = sorted TLS extension types)? Recall of the frozen model per
fingerprint, Mon-Fri 10-14 Feb vs 17-21 Feb, for the top fingerprints by volume (>= 500 flows
in both periods). Also the same for never-drop apps on Google/Cloudflare (control).
Output: results/anatomy/b1_w08_fp_split.{json,md}; fingerprints shown as short hashes only."""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
B = f'{ROOT}/results/anatomy'
r = json.load(open(f'{B}/b1_quic_anatomy.json'))
F, classes = r['fits'], r['classes']
w8 = [a for a, f in F.items() if f['drop'] > 0.15 and f['step_wins'] and f['step_week_label'] == '2025-W08']
st = [a for a, f in F.items() if f['drop'] <= 0.15]
parts = []
for w in ('2025-W07', '2025-W08'):
    t = pq.read_table(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', columns=['ROWKEY', 'TIME_FIRST', 'FP_EXT', 'DST_ASN']).to_pandas()
    l = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
    l = l[l.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    z = np.load(f'{B}/quic/infer_source_2024-W41/{w}.npz')
    pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
    pr = pr[~pr.index.duplicated()]
    t['APP'] = t['ROWKEY'].map(l)
    t['pred'] = t['ROWKEY'].map(pr).map(lambda i: classes[int(i)])
    t['day'] = t['TIME_FIRST'].dt.strftime('%Y-%m-%d')
    parts.append(t)
df = pd.concat(parts)
df['per'] = np.where(df['day'].between('2025-02-10', '2025-02-14'), 'pre', np.where(df['day'].between('2025-02-17', '2025-02-21'), 'post', None))
df = df[df['per'].notna()]
df['ok'] = df['APP'] == df['pred']
out = {}
for name, apps in (('W08 apps', w8), ('never-drop apps', st)):
    d = df[df['APP'].isin(apps)]
    tot = d.groupby('per').size()
    rows = []
    for fp, g in d.groupby('FP_EXT'):
        n = g.groupby('per').size()
        if n.get('pre', 0) < 500 or n.get('post', 0) < 500:
            continue
        rec = g.groupby('per')['ok'].mean()
        rows.append(dict(fp=f'{int(fp) & 0xffffffff:08x}', share_pre=float(n['pre'] / tot['pre']), share_post=float(n['post'] / tot['post']),
                         recall_pre=float(rec['pre']), recall_post=float(rec['post'])))
    rows.sort(key=lambda x: -x['share_pre'])
    out[name] = dict(recall_all=[float(d[d.per == 'pre']['ok'].mean()), float(d[d.per == 'post']['ok'].mean())],
                     fingerprints=rows[:10], covered_share_pre=float(sum(x['share_pre'] for x in rows)))
    print(name, 'recall', out[name]['recall_all'], flush=True)
    for x in rows[:10]:
        print(f"  fp {x['fp']}  share {x['share_pre']:.2f}->{x['share_post']:.2f}  recall {x['recall_pre']:.2f}->{x['recall_post']:.2f}", flush=True)
json.dump(out, open(f'{B}/b1_w08_fp_split.json', 'w'), indent=1)
