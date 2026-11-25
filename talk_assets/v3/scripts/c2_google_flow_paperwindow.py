#!/usr/bin/env python
"""Talk v3 item C, check against the paper: the same statistics as c_google_flow.py on the paper's own window (p8_feb17_why.py:
pre = Mon-Fri 10-14 Feb 2025, post = Mon-Fri 17-21 Feb 2025, by the flow's TIME_FIRST day in UTC (the column is stored in
Europe/Prague time; p8 takes UTC days); test split of 2025-W07 + W08).

Groups (all DST_ASN 15169 = Google; full = no pre_shared_key extension 41, resumed = with it):
  google_all_full    every app (the paper's "AS15169 full handshakes": median server bytes in the first 10 packets 6,163 -> 5,404,
                     NUMBERS A3; asserted here)
  jumpers_full / jumpers_resumed   the 18 apps that step in 2025-W08 (item B)
Per group and period: n, per-position median of the first 30 signed sizes (+ client->server, - server->client), median server
bytes in the first 10 packets (srv10), median first-flight bytes (server packets from the first server packet up to the next
client packet), and for jumpers_full the typical flow (smallest L1 distance to the period's median; ties: lowest ROWKEY).
Also per group: the number of full-size (>= 1,000 B) server packets among the first 10 packets (histogram, mean), the most
common size of the last partial (< 1,000 B) server packet among them, and the most common srv10 values (rounded to 100 B):
the change is multimodal, so one median-closest flow cannot show it.
Output: talk_assets/v3/data/c_google_flow_paperwindow.json
Run (CPU job): sbatch -J v3_c2 talk_assets/scripts/talk_cpu.slurm talk_assets/v3/scripts/c2_google_flow_paperwindow.py
"""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
import quic_data as Q  # noqa: E402

DS = '/home/anatbr/dataset/CESNET-QUICEXT-25'
APPS = ['dns-doh', 'firebase-crashlytics', 'google-ads', 'google-authentication', 'google-autofill', 'google-calendar',
        'google-docs', 'google-drive', 'google-fonts', 'google-gstatic', 'google-imasdk', 'google-photos', 'google-play',
        'google-safebrowsing', 'google-translate', 'google-usercontent', 'google-www', 'youtube']
PRE, POST = pd.date_range('2025-02-10', '2025-02-14').strftime('%Y-%m-%d'), pd.date_range('2025-02-17', '2025-02-21').strftime('%Y-%m-%d')
parts = []
for w in ('2025-W07', '2025-W08'):
    t = pq.read_table(f'{DS}/weeks/{w}/test.parquet', columns=['PPI', 'DST_ASN', 'QUIC_TLS_EXT_TYPE', 'ROWKEY', 'TIME_FIRST'])
    t = t.filter(pa.array(t['DST_ASN'].to_numpy() == 15169))
    lab = pd.read_parquet(f'{DS}/labels_v2_bare1/{w}.parquet')
    lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    rk = t['ROWKEY'].to_numpy(zero_copy_only=False)
    ppi = Q.ppi_array(t['PPI'])
    parts.append(dict(sig=(ppi[:, 2, :] * ppi[:, 1, :]).astype(np.int32), rowkey=rk,
                      psk=np.array([41 in (v or []) for v in t['QUIC_TLS_EXT_TYPE'].to_pylist()]),
                      # UTC day, as p8 (TIME_FIRST is stored as timestamp[ns, tz=Europe/Prague]; to_numpy gives UTC)
                      day=pd.to_datetime(t['TIME_FIRST'].to_numpy(zero_copy_only=False)).strftime('%Y-%m-%d').to_numpy(),
                      app=pd.Series(rk).map(lab).to_numpy()))
A = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
jm = np.isin(A['app'], APPS)


def flight_bytes(sig):
    srv = sig < 0
    has = srv.any(1)
    k = np.where(has, srv.argmax(1), 0)
    pos = np.arange(sig.shape[1])[None]
    after = pos >= k[:, None]
    cli = (sig > 0) & after
    end = np.where(cli.any(1), cli.argmax(1), sig.shape[1])
    return np.where(has, (-sig * (after & (pos < end[:, None]) & srv)).sum(1), 0), has


out = dict(window=dict(pre=list(PRE), post=list(POST)), groups={})
for g, gm in (('google_all_full', ~A['psk']), ('jumpers_full', jm & ~A['psk']), ('jumpers_resumed', jm & A['psk'])):
    for per, days in (('pre', PRE), ('post', POST)):
        m = gm & np.isin(A['day'], days)
        sig = A['sig'][m]
        med = np.median(sig, 0)
        srv10 = np.where(sig[:, :10] < 0, -sig[:, :10], 0).sum(1)
        fb, has = flight_bytes(sig)
        r = dict(n=int(m.sum()), median=med.tolist(), srv10_median=float(np.median(srv10)),
                 first_flight_bytes_median=float(np.median(fb[has])),
                 median_first_server_index=int(np.flatnonzero(med < 0)[0]) + 1 if (med < 0).any() else None)
        s10 = np.where(sig[:, :10] < 0, -sig[:, :10], 0)
        nfull = (s10 >= 1000).sum(1)                           # full-size server datagrams among the first 10 packets
        lastp = np.array([row[(row > 0) & (row < 1000)][-1] if ((row > 0) & (row < 1000)).any() else 0 for row in s10])
        r.update(n_fullsize_srv10_hist={int(k): float(v) for k, v in zip(*np.unique(nfull, return_counts=True))},
                 n_fullsize_srv10_mean=float(nfull.mean()),
                 last_partial_srv10_top={int(k): int(v) for k, v in pd.Series(lastp).value_counts().head(6).items()},
                 srv10_top_modes={int(k): int(v) for k, v in pd.Series(srv10).round(-2).value_counts().head(5).items()})
        if g == 'jumpers_full':
            dist = np.abs(sig - med).sum(1)
            b = np.lexsort((A['rowkey'][m].astype(str), dist))[0]
            r.update(pick_rowkey=str(A['rowkey'][m][b]), pick_app=str(A['app'][m][b]), pick_day=str(A['day'][m][b]),
                     pick=sig[b].tolist(), pick_l1=float(dist[b]))
        out['groups'][f'{g}_{per}'] = r
pre, post = out['groups']['google_all_full_pre']['srv10_median'], out['groups']['google_all_full_post']['srv10_median']
npre, npost = out['groups']['google_all_full_pre']['n'], out['groups']['google_all_full_post']['n']
p8 = json.load(open(f'{ROOT}/results/anatomy/paper/p8_feb17_why.json'))['structure_google_full']
out['paper_check'] = dict(google_all_full_srv10=[pre, post], google_all_full_n=[npre, npost],
                          p8=dict(srv10=[p8['pre']['srv10_median'], p8['post']['srv10_median']], n=[p8['pre']['n'], p8['post']['n']]))
assert [pre, post] == out['paper_check']['p8']['srv10'] and [npre, npost] == out['paper_check']['p8']['n'], out['paper_check']
for g in ('google_all_full', 'jumpers_full', 'jumpers_resumed'):
    a, b = out['groups'][f'{g}_pre'], out['groups'][f'{g}_post']
    out[f'{g}_change'] = dict(srv10_median=b['srv10_median'] - a['srv10_median'],
                              first_flight_bytes_median=b['first_flight_bytes_median'] - a['first_flight_bytes_median'], n=[a['n'], b['n']])
json.dump(out, open(f'{ROOT}/talk_assets/v3/data/c_google_flow_paperwindow.json', 'w'), indent=1)
print('paper check', out['paper_check'])
for k, r in out['groups'].items():
    print(k, 'n_full mean', round(r['n_fullsize_srv10_mean'], 2), r['n_fullsize_srv10_hist'], 'last partial', r['last_partial_srv10_top'],
          'srv10 modes', r['srv10_top_modes'])
for g in ('google_all_full', 'jumpers_full', 'jumpers_resumed'):
    print(g, out[f'{g}_change'], 'pre median', [int(v) for v in out['groups'][f'{g}_pre']['median'][:12]],
          'post median', [int(v) for v in out['groups'][f'{g}_post']['median'][:12]])
