#!/usr/bin/env python
"""B1: label-free sensor-artifact scan over CESNET-QUICEXT-25 weeks (before choosing
the source week). Same logic as the TLS week-10 / 22-June checks, aggregates only.

Per week and per day (test split):
  flows, mean / p90 / p99 PACKETS (both dirs), mean bytes, bytes per packet,
  share PPI_LEN == 30, FLOW_END_REASON shares, top QUIC_VERSION shares, IPv6 share,
  share of IPT == 0 (positions 2..PPI_LEN), global FP_EXT novelty (share of flows whose
  sorted-extension fingerprint held < 0.01% of flows in the 3 previous weeks).
Within-SNI (composition-free; the 300 most frequent QUIC_SNI values as app proxies):
  weekly mean PACKETS, mean log bytes, share PPI_LEN == 30, median DURATION; share of
  SNIs whose boundary shift z > 3 (z = |d| / that SNI's median |d| over boundaries).
Flags boundaries where any within-SNI share exceeds 3x its median over boundaries.
Output: results/anatomy/b1_source_checks.{json,md}
Run (CPU): python -I scripts/anatomy/b1_source_checks.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import jdump  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
WD = f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks'
OUT = f'{ROOT}/results/anatomy/b1_source_checks'
NSNI = 300


def ppi_channels(col):
    """QUIC PPI = [[IPT],[DIR],[SIZE]] per row -> (n,30) arrays."""
    arr = col.combine_chunks()
    outer = arr.offsets.to_numpy()
    inner = arr.values
    ioff = inner.offsets.to_numpy()
    vals = inner.values.to_numpy()
    n = len(outer) - 1
    res = []
    for ch in range(3):
        idx = outer[:-1] + ch
        st, en = ioff[idx], ioff[idx + 1]
        ln = np.minimum(en - st, 30)
        out = np.zeros((n, 30), np.float64)
        for j in range(30):
            m = ln > j
            out[m, j] = vals[st[m] + j]
        res.append(out)
    return res


def week_stats(key):
    cp = f'{WD}/{key}/scan.npz'
    if os.path.exists(cp):
        return dict(np.load(cp, allow_pickle=True))['d'].item()
    t = pq.read_table(f'{WD}/{key}/test.parquet',
                      columns=['TIME_FIRST', 'PACKETS', 'PACKETS_REV', 'BYTES', 'BYTES_REV', 'PPI_LEN', 'DURATION',
                               'FLOW_END_REASON', 'QUIC_VERSION', 'DST_IP_VERSION', 'QUIC_SNI', 'FP_EXT', 'PPI'])
    ipt, _, _ = ppi_channels(t['PPI'])
    df = t.drop(['PPI']).to_pandas()
    ln = df['PPI_LEN'].to_numpy()
    pos = np.arange(30)[None, :]
    zmask = (pos >= 1) & (pos < ln[:, None])
    df['ipt0'] = ((ipt == 0) & zmask).sum(1) / np.maximum(zmask.sum(1), 1)
    df['day'] = df['TIME_FIRST'].dt.strftime('%Y-%m-%d')
    df['pk'] = df['PACKETS'] + df['PACKETS_REV']
    df['by'] = df['BYTES'] + df['BYTES_REV']
    df['len30'] = (df['PPI_LEN'] == 30).astype(float)

    def agg(x):
        return dict(flows=int(len(x)), pk_mean=float(x['pk'].mean()), pk_p90=float(x['pk'].quantile(.9)),
                    pk_p99=float(x['pk'].quantile(.99)), by_mean=float(x['by'].mean()),
                    bpp=float(x['by'].sum() / max(x['pk'].sum(), 1)), len30=float(x['len30'].mean()),
                    ipt0=float(x['ipt0'].mean()), ipv6=float((x['DST_IP_VERSION'] == 6).mean()),
                    endreason={str(k): float(v) for k, v in x['FLOW_END_REASON'].value_counts(normalize=True).head(6).items()},
                    quic_version={str(k): float(v) for k, v in x['QUIC_VERSION'].value_counts(normalize=True).head(4).items()})
    d = dict(week=agg(df), days={k: agg(g) for k, g in df.groupby('day')})
    fp = df['FP_EXT'].value_counts()
    d['fp_counts'] = {int(k): int(v) for k, v in fp.items()}
    sni = df.groupby('QUIC_SNI').agg(n=('pk', 'size'), pk=('pk', 'mean'), lby=('by', lambda v: np.log1p(v).mean()),
                                     len30=('len30', 'mean'), dur=('DURATION', 'median'))
    d['sni'] = sni.to_dict('index')
    np.savez(cp, d=np.array(d, dtype=object))
    return d


def main():
    keys = sorted(k for k in os.listdir(WD) if os.path.exists(f'{WD}/{k}/week.json'))
    S = {k: week_stats(k) for k in keys}
    meta = {k: json.load(open(f'{WD}/{k}/week.json')) for k in keys}
    # global FP_EXT novelty
    nov = {}
    for i, k in enumerate(keys):
        if i < 3:
            continue
        prev = {}
        for j in range(i - 3, i):
            for f, c in S[keys[j]]['fp_counts'].items():
                prev[f] = prev.get(f, 0) + c
        tot = sum(prev.values())
        cur = S[k]['fp_counts']
        nov[k] = sum(c for f, c in cur.items() if prev.get(f, 0) / tot < 1e-4) / max(sum(cur.values()), 1)
    # within-SNI shifts
    vol = {}
    for k in keys:
        for s, v in S[k]['sni'].items():
            vol[s] = vol.get(s, 0) + v['n']
    top = [s for s, _ in sorted(vol.items(), key=lambda kv: -kv[1])[:NSNI] if s]
    F = ['pk', 'lby', 'len30', 'dur']
    X = np.full((len(keys), len(top), len(F)), np.nan)
    for i, k in enumerate(keys):
        for j, s in enumerate(top):
            v = S[k]['sni'].get(s)
            if v and v['n'] >= 100:
                X[i, j] = [v[f] for f in F]
    D = np.abs(np.diff(X, axis=0))
    z = D / np.nanmedian(D, axis=0, keepdims=True)
    share = np.nanmean(z > 3, axis=1)                      # (B, F)
    med = np.nanmedian(share, axis=0)
    bounds = []
    for b in range(len(keys) - 1):
        r = dict(boundary=f'{keys[b]}->{keys[b + 1]}', **{f'sni_shift_{f}': float(share[b, i]) for i, f in enumerate(F)})
        r['flag'] = bool(np.any(share[b] > 3 * np.maximum(med, 0.02)))
        bounds.append(r)
    res = dict(weeks=keys, week_meta={k: {x: meta[k][x] for x in ('n_rows', 'partial_week', 'outage_days', 'reduced_days', 'rowkey_duplicates')} for k in keys},
               week_stats={k: S[k]['week'] for k in keys}, fp_novelty=nov, boundaries=bounds,
               day_stats={k: S[k]['days'] for k in keys}, n_sni=len(top))
    jdump(res, OUT + '.json')
    L = ['# QUICEXT-25 label-free source-week scan (auto-generated)', '',
         '| week | flows | partial / outage | pk mean / p99 | bytes/pkt | PPI_LEN=30 | IPT=0 | IPv6 | top QUIC version share | FP novelty | flagged boundary into this week |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    fl = {b['boundary'].split('->')[1]: b for b in bounds}
    for k in keys:
        w = S[k]['week']
        qv = max(w['quic_version'].items(), key=lambda kv: kv[1])
        m = meta[k]
        b = fl.get(k)
        flag = ''
        if b and b['flag']:
            flag = 'FLAG ' + ', '.join('%s=%.2f' % (f, b['sni_shift_' + f]) for f in F)
        L.append(f"| {k} | {w['flows']} | {'P' if m['partial_week'] else ''}{' O:' + ','.join(m['outage_days']) if m['outage_days'] else ''} | "
                 f"{w['pk_mean']:.1f} / {w['pk_p99']:.0f} | {w['bpp']:.0f} | {w['len30']:.3f} | {w['ipt0']:.3f} | {w['ipv6']:.3f} | "
                 f"{qv[0]}: {qv[1]:.2f} | {nov.get(k, float('nan')):.3f} | "
                 f"{flag} |")
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')
    print('weeks', len(keys), 'flagged', [b['boundary'] for b in bounds if b['flag']])


if __name__ == '__main__':
    main()
