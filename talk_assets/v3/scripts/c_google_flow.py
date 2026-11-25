#!/usr/bin/env python
"""Talk v3 item C: Google's typical QUIC flow before vs after 17 Feb 2025 (same format as talk_assets/data/a3_flow_example.json).

Flows: CESNET-QUICEXT-25 test split (the rows the paper scores), labels labels_v2_bare1, of the 18 apps that step in 2025-W08
(item B), served by Google (DST_ASN 15169), as p13_google_weekly.py ('google_*_jumpers'):
  full handshake = ClientHello WITHOUT the pre_shared_key extension (41 not in QUIC_TLS_EXT_TYPE); resumed = with it.
Windows: before = 2025-W05..W07 (27 Jan - 16 Feb), after = 2025-W08..W10 (17 Feb - 9 Mar; W08 starts Mon 00:00, the change is
  dated to 17 Feb ~09:00 UTC, so W08 holds a few hours of old-style flows).
Per flow: the first 30 packets (PPI) as signed sizes (+ client->server, - server->client; 0 past the flow's end).
Reported per group (full / resumed x before / after): n_flows, the per-position median, the median's first server packet
index (1-based), the median over flows of the first server packet's size, of the server's first flight (consecutive server
packets from the first server packet up to the next client packet: bytes and packets) and of the server bytes in the first 10
packets (p13's srv10). Full handshakes also get one typical flow per window: the smallest L1 distance to the window's median
(ties: lowest ROWKEY), as a3_fig_flow_example.py.
Sanity: per week, n and srv10 median of full / resumed must equal results/anatomy/paper/p13_google_weekly.json.
Output: talk_assets/v3/data/c_google_flow.json; quicklook/c_google_flow.png
Run (CPU job): sbatch -J v3_c talk_assets/scripts/talk_cpu.slurm talk_assets/v3/scripts/c_google_flow.py
"""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
V3 = f'{ROOT}/talk_assets/v3'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
import quic_data as Q  # noqa: E402

DS = '/home/anatbr/dataset/CESNET-QUICEXT-25'
APPS = ['dns-doh', 'firebase-crashlytics', 'google-ads', 'google-authentication', 'google-autofill', 'google-calendar',
        'google-docs', 'google-drive', 'google-fonts', 'google-gstatic', 'google-imasdk', 'google-photos', 'google-play',
        'google-safebrowsing', 'google-translate', 'google-usercontent', 'google-www', 'youtube']
BEFORE, AFTER = ['2025-W05', '2025-W06', '2025-W07'], ['2025-W08', '2025-W09', '2025-W10']
p13 = json.load(open(f'{ROOT}/results/anatomy/paper/p13_google_weekly.json'))
assert sorted(p13['jumper_apps']) == sorted(APPS), 'p13 jumper list differs from item B'


def week(w):
    t = pq.read_table(f'{DS}/weeks/{w}/test.parquet', columns=['PPI', 'DST_ASN', 'QUIC_TLS_EXT_TYPE', 'ROWKEY', 'QUIC_SNI'])
    lab = pd.read_parquet(f'{DS}/labels_v2_bare1/{w}.parquet')
    lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    app = pd.Series(t['ROWKEY'].to_numpy(zero_copy_only=False)).map(lab).to_numpy()
    keep = np.isin(app, APPS) & (t['DST_ASN'].to_numpy() == 15169)
    t = t.filter(pa.array(keep))
    ppi = Q.ppi_array(t['PPI'])
    D, S = ppi[:, 1, :], ppi[:, 2, :]
    assert set(np.unique(D)) <= {-1.0, 0.0, 1.0}, np.unique(D)
    psk = np.array([41 in (v or []) for v in t['QUIC_TLS_EXT_TYPE'].to_pylist()])
    return dict(sig=(S * D).astype(np.int32), psk=psk, rowkey=t['ROWKEY'].to_numpy(zero_copy_only=False),
                sni=np.array(t['QUIC_SNI'].to_pylist(), dtype=object), app=app[keep], week=np.full(len(psk), w))


def flight(sig):
    """First server packet index (1-based; 0 if none), its size, and the server's first flight (bytes, packets)."""
    srv = sig < 0
    has = srv.any(1)
    k = np.where(has, srv.argmax(1), 0)
    pos = np.arange(sig.shape[1])[None]
    after = pos >= k[:, None]
    cli_after = (sig > 0) & after
    end = np.where(cli_after.any(1), cli_after.argmax(1), sig.shape[1])
    inflight = after & (pos < end[:, None]) & srv
    return (np.where(has, k + 1, 0), np.where(has, -sig[np.arange(len(sig)), k], 0),
            (-sig * inflight).sum(1), inflight.sum(1))


W = {w: week(w) for w in BEFORE + AFTER}
out = dict(apps=APPS, asn=15169, windows=dict(before=BEFORE, after=AFTER), groups={}, per_week={}, p13_check={})
for w, d in W.items():
    srv10 = np.where(d['sig'][:, :10] < 0, -d['sig'][:, :10], 0).sum(1)
    out['per_week'][w] = {g: dict(n=int(m.sum()), srv10_median=float(np.median(srv10[m])))
                          for g, m in (('full', ~d['psk']), ('resumed', d['psk']))}
    ref = p13['weeks'][w]
    out['p13_check'][w] = {g: dict(ours=out['per_week'][w][g], p13=dict(n=ref[k]['n'], srv10_median=ref[k]['srv10_median']))
                           for g, k in (('full', 'google_full_jumpers'), ('resumed', 'google_resumed_jumpers'))}
    for g, k in (('full', 'google_full_jumpers'), ('resumed', 'google_resumed_jumpers')):
        assert out['per_week'][w][g]['n'] == ref[k]['n'] and out['per_week'][w][g]['srv10_median'] == ref[k]['srv10_median'], (w, g)
for hs, want_psk in (('full', False), ('resumed', True)):
    for win, ws in (('before', BEFORE), ('after', AFTER)):
        m = [W[w]['psk'] == want_psk for w in ws]
        sig = np.concatenate([W[w]['sig'][mm] for w, mm in zip(ws, m)])
        med = np.median(sig, 0)
        fsi, fss, ffb, ffp = flight(sig)
        k_med = int(np.flatnonzero(med < 0)[0]) + 1 if (med < 0).any() else None
        g = dict(weeks=ws, n_flows=int(len(sig)), median=med.tolist(), median_first_server_index=k_med,
                 first_server_index_mode=int(np.bincount(fsi[fsi > 0]).argmax()),
                 first_server_bytes_median=float(np.median(fss[fsi > 0])),
                 first_flight_bytes_median=float(np.median(ffb[fsi > 0])), first_flight_bytes_mean=float(ffb[fsi > 0].mean()),
                 first_flight_packets_median=float(np.median(ffp[fsi > 0])),
                 srv10_median=float(np.median(np.where(sig[:, :10] < 0, -sig[:, :10], 0).sum(1))),
                 n_packets_median=float(np.median((sig != 0).sum(1))))
        if hs == 'full':
            rk = np.concatenate([W[w]['rowkey'][mm] for w, mm in zip(ws, m)])
            dist = np.abs(sig - med).sum(1)
            b = np.lexsort((rk.astype(str), dist))[0]
            sel = lambda key: np.concatenate([W[w][key][mm] for w, mm in zip(ws, m)])[b]  # noqa: E731
            g.update(pick_rowkey=str(rk[b]), pick_week=str(sel('week')), pick_app=str(sel('app')), pick_sni=str(sel('sni')),
                     pick_l1=float(dist[b]), pick=sig[b].tolist(), n_packets=int((sig[b] != 0).sum()),
                     first_server_index=int(fsi[b]), first_server_bytes=int(fss[b]), first_flight_bytes=int(ffb[b]),
                     first_flight_packets=int(ffp[b]))
        out['groups'][f'{hs}_{win}'] = g
for hs in ('full', 'resumed'):
    a, b = out['groups'][f'{hs}_before'], out['groups'][f'{hs}_after']
    out[f'{hs}_change'] = dict(first_flight_bytes_median=b['first_flight_bytes_median'] - a['first_flight_bytes_median'],
                               first_flight_bytes_mean=b['first_flight_bytes_mean'] - a['first_flight_bytes_mean'],
                               srv10_median=b['srv10_median'] - a['srv10_median'],
                               positions_changed=[i + 1 for i in range(30) if a['median'][i] != b['median'][i]])
json.dump(out, open(f'{V3}/data/c_google_flow.json', 'w'), indent=1)
for k, g in out['groups'].items():
    print(k, {x: g[x] for x in ('n_flows', 'median_first_server_index', 'first_flight_bytes_median', 'first_flight_packets_median',
                                'srv10_median', 'n_packets_median')}, 'median', [int(v) for v in g['median'][:14]])
print('full change', out['full_change'], '\nresumed change', out['resumed_change'])

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
fig, axs = plt.subplots(2, 2, figsize=(12, 5), sharey=True)
for ax, k in zip(axs.flat, ('full_before', 'full_after', 'resumed_before', 'resumed_after')):
    s = np.array(out['groups'][k]['median'])
    x = np.arange(1, 31)
    ax.bar(x[s > 0], s[s > 0], color='#2a7bd5')
    ax.bar(x[s < 0], s[s < 0], color='#ee6a3a')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_title(f"{k}: per-position median, n={out['groups'][k]['n_flows']:,}", fontsize=9)
fig.tight_layout()
fig.savefig(f'{V3}/quicklook/c_google_flow.png', dpi=110)
