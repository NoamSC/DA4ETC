#!/usr/bin/env python
"""17 Feb 2025 (QUICEXT-25) as a serving-infrastructure jump: per app hosted on Google
(AS15169) or Cloudflare (AS13335), full handshakes (no PSK ext 41) vs resumed sessions:
  - dominant DST_ASN (share, weeks 2025-W06/W07)
  - status: 'jumped W08' (step at 2025-W08), 'degraded other week', or 'did not jump'
  - frozen-model recall, Mon-Fri 10-14 Feb vs 17-21 Feb
  - server handshake flight = server->client bytes within the first 10 packets (QUIC clients
    ACK almost immediately, so 'bytes until the next client packet' is a single packet);
    median before vs after
Figure: figs/anatomy/fig_quic_server_flight.png (median server flight bytes before vs after,
full handshakes, one row per app, grouped by operator; jumped apps marked).
Output: results/anatomy/b1_infra.{json,md}. Aggregates only.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quic_data as Q  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
B = f'{ROOT}/results/anatomy'
OPS = {15169: 'Google', 13335: 'Cloudflare'}


def load():
    r = json.load(open(f'{B}/b1_quic_anatomy.json'))
    F, classes = r['fits'], r['classes']
    parts = []
    for w in ('2025-W06', '2025-W07', '2025-W08'):
        d = Q.load_split(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', meta=True)
        t = pq.read_table(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', columns=['QUIC_TLS_EXT_TYPE'])
        psk = np.array([41 in (v or []) for v in t['QUIC_TLS_EXT_TYPE'].to_pylist()])
        lab = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
        lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
        z = np.load(f'{B}/quic/infer_source_2024-W41/{w}.npz')
        pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
        pr = pr[~pr.index.duplicated()]
        app = pd.Series(d['ROWKEY']).map(lab).to_numpy()
        pred = pd.Series(d['ROWKEY']).map(pr).map(lambda i: classes[int(i)]).to_numpy()
        dirs, sizes = d['ppi'][:, 1, :10], d['ppi'][:, 2, :10]
        srv = (sizes * (dirs < 0)).sum(1)
        day = pd.Series(d['TIME_FIRST']).dt.strftime('%Y-%m-%d').to_numpy()
        parts.append(pd.DataFrame(dict(app=app, ok=(pred == app), psk=psk, asn=d['DST_ASN'], srv=srv, day=day, week=w)))
        print(w, flush=True)
    return pd.concat(parts), F


def main():
    df, F = load()
    df = df[df['app'].notna() & ~df['app'].astype(str).str.contains('background')]
    base = df[df['week'].isin(['2025-W06', '2025-W07'])]
    dom = base.groupby('app')['asn'].agg(lambda s: s.value_counts(normalize=True).index[0])
    share = base.groupby('app')['asn'].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    per = np.where(df['day'].between('2025-02-10', '2025-02-14'), 'pre',
                   np.where(df['day'].between('2025-02-17', '2025-02-21'), 'post', ''))
    df = df.assign(per=per)
    rows = []
    for app, a in dom.items():
        if a not in OPS:
            continue
        f = F.get(app)
        if f is None:
            status = 'not eligible'
        elif f['drop'] > 0.15 and f['step_wins'] and f['step_week_label'] == '2025-W08':
            status = 'jumped W08'
        elif f['drop'] > 0.15:
            status = f"degraded other ({f['step_week_label']}, {'step' if f['step_wins'] else 'ramp'})"
        else:
            status = 'did not jump'
        rec = dict(app=app, operator=OPS[a], asn_share=float(share[app]), status=status)
        for hs, m in (('full', ~df['psk']), ('resumed', df['psk'])):
            for p in ('pre', 'post'):
                g = df[(df['app'] == app) & m & (df['per'] == p)]
                rec[f'{hs}_{p}_n'] = int(len(g))
                rec[f'{hs}_{p}_recall'] = float(g['ok'].mean()) if len(g) else None
                rec[f'{hs}_{p}_srv_median'] = float(g['srv'].median()) if len(g) else None
        rows.append(rec)
    out = pd.DataFrame(rows).sort_values(['operator', 'status', 'app'])
    out.to_json(f'{B}/b1_infra.json', orient='records', indent=1)
    fmt = lambda v, p=0: '–' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{p}f}'  # noqa: E731
    L = ['# 17 Feb 2025: apps behind Google / Cloudflare front ends (auto-generated)', '',
         'Server handshake flight = server->client bytes within the first 10 packets; full = no PSK in the ClientHello.', '',
         '| operator | app | ASN share | status | full-handshake recall 10-14 Feb -> 17-21 Feb | server flight median (bytes), full | resumed recall | flows/period (full) |',
         '|---|---|---|---|---|---|---|---|']
    for _, x in out.iterrows():
        L.append(f"| {x.operator} | {x.app} | {x.asn_share:.2f} | {x.status} | {fmt(x.full_pre_recall, 2)} -> {fmt(x.full_post_recall, 2)} | "
                 f"{fmt(x.full_pre_srv_median)} -> {fmt(x.full_post_srv_median)} | {fmt(x.resumed_pre_recall, 2)} -> {fmt(x.resumed_post_recall, 2)} | "
                 f"{x.full_pre_n} / {x.full_post_n} |")
    open(f'{B}/b1_infra.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
