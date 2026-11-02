#!/usr/bin/env python
"""17 Feb 2025 (QUICEXT-25): is the change confined to FULL handshakes (no PSK ext 41 in the
ClientHello)? Recall and per-position packet sizes (first 8 packets, signed by direction) for
resumed (PSK) vs full handshakes, Mon-Fri 10-14 Feb vs 17-21 Feb, for the 15 W08 apps and for
never-drop apps on the same operators (Google AS15169 / Cloudflare AS13335). Aggregates only.
Output: results/anatomy/b1_w08_psk.json"""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import sys
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc/scripts/anatomy')
import quic_data as Q

B = '/home/anatbr/students/noamshakedc/da4etc/results/anatomy'
r = json.load(open(f'{B}/b1_quic_anatomy.json'))
F, classes = r['fits'], r['classes']
w8 = [a for a, f in F.items() if f['drop'] > 0.15 and f['step_wins'] and f['step_week_label'] == '2025-W08']
st = [a for a, f in F.items() if f['drop'] <= 0.15]
parts = []
for w in ('2025-W07', '2025-W08'):
    d = Q.load_split(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', meta=True)
    t = pq.read_table(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', columns=['QUIC_TLS_EXT_TYPE'])
    psk = np.array([41 in (v or []) for v in t['QUIC_TLS_EXT_TYPE'].to_pylist()])
    l = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
    l = l[l.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    z = np.load(f'{B}/quic/infer_source_2024-W41/{w}.npz')
    pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
    pr = pr[~pr.index.duplicated()]
    app = pd.Series(d['ROWKEY']).map(l).to_numpy()
    ok = (pd.Series(d['ROWKEY']).map(pr).map(lambda i: classes[int(i)]).to_numpy() == app)
    day = pd.Series(d['TIME_FIRST']).dt.strftime('%Y-%m-%d').to_numpy()
    sz = d['ppi'][:, 2, :8] * d['ppi'][:, 1, :8]
    parts.append(dict(app=app, ok=ok, day=day, psk=psk, asn=d['DST_ASN'], sz=sz))
D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
per = np.where((D['day'] >= '2025-02-10') & (D['day'] <= '2025-02-14'), 'pre',
               np.where((D['day'] >= '2025-02-17') & (D['day'] <= '2025-02-21'), 'post', ''))
out = {}
for name, m in (('W08 apps', np.isin(D['app'], w8)),
                ('never-drop on Google/Cloudflare', np.isin(D['app'], st) & np.isin(D['asn'], [15169, 13335]))):
    for hs, hm in (('resumed (PSK)', D['psk']), ('full handshake', ~D['psk'])):
        rec = {}
        for p in ('pre', 'post'):
            s = m & hm & (per == p)
            rec[p] = dict(n=int(s.sum()), recall=float(D['ok'][s].mean()) if s.any() else None,
                          mean_sizes=[float(x) for x in D['sz'][s].mean(0)] if s.any() else None)
        out[f'{name} | {hs}'] = rec
        print(f"{name:32s} {hs:15s} n {rec['pre']['n']:6d}->{rec['post']['n']:6d} recall {rec['pre']['recall']:.2f}->{rec['post']['recall']:.2f}", flush=True)
        print('    sizes pre ', [round(x) for x in rec['pre']['mean_sizes']], flush=True)
        print('    sizes post', [round(x) for x in rec['post']['mean_sizes']], flush=True)
json.dump(out, open(f'{B}/b1_w08_psk.json', 'w'), indent=1)
