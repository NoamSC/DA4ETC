#!/usr/bin/env python
"""Test of J. Luxemburk's hypothesis for 22 June 2022 (TLS-Year22): flows did not get
longer; short-flow users (students) left for the summer, changing the client mix.

Hold clients fixed. For apps that never drop (week-16 fits, drop <= 0.15), in the 10%
inference sample (metadata join: results/critics_repro/lab_labels/meta_full):
  paired (app, client): same SRC_IP using the same app in both weeks, >= 3 flows in each;
  per pair: change in mean log packets, mean log bytes, and share of PPI_LEN == 30.
  Report: share of pairs whose mean packets rose, median change; pooled flow-level
  means for paired clients only, for clients seen only before, and only after.
Comparisons: 24 vs 26 (straddles 22 June); controls 21 vs 23, 28 vs 30.
Also: distinct clients per day (whole sample), 13 June - 3 July.
Aggregates only (no client identifiers leave this script).
Output: results/anatomy/a7_june22_paired_clients.{json,md}
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402
import a2_jump_taxonomy as A  # noqa: E402

DATASET = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
OUT = f'{ROOT}/results/anatomy/a7_june22_paired_clients'
COMPS = [(24, 26), (21, 23), (28, 30)]


def week_frame(w, keep_cls):
    import pyarrow.parquet as pq
    m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
    sel = np.isin(m['label'], keep_cls)
    ids = m['id'][sel]
    t = pq.read_table(DATASET / f'WEEK-2022-{w:02d}' / 'test.parquet',
                      columns=['ID', 'PACKETS', 'PACKETS_REV', 'BYTES', 'BYTES_REV', 'PPI_LEN'])
    df = t.to_pandas().set_index('ID').loc[ids]
    return pd.DataFrame({'cls': m['label'][sel], 'client': m['src_ip'][sel],
                         'lpk': np.log1p((df['PACKETS'] + df['PACKETS_REV']).to_numpy()),
                         'lby': np.log1p((df['BYTES'] + df['BYTES_REV']).to_numpy()),
                         'len30': (df['PPI_LEN'].to_numpy() == 30).astype(float)})


def day_clients(w):
    m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
    df = pd.DataFrame({'day': m['day'], 'client': m['src_ip']})
    return df.groupby('day')['client'].nunique().to_dict(), df.groupby('day').size().to_dict()


def main():
    _, fits = A.static_fits()
    stable = sorted(c for c, r in fits.items() if r['drop'] <= 0.15)
    frames = {w: week_frame(w, stable) for w in sorted({w for c in COMPS for w in c})}
    res = dict(n_stable_apps=len(stable), comparisons={})
    for a, b in COMPS:
        A_, B_ = frames[a], frames[b]
        ga = A_.groupby(['cls', 'client']).agg(n=('lpk', 'size'), lpk=('lpk', 'mean'), lby=('lby', 'mean'), len30=('len30', 'mean'))
        gb = B_.groupby(['cls', 'client']).agg(n=('lpk', 'size'), lpk=('lpk', 'mean'), lby=('lby', 'mean'), len30=('len30', 'mean'))
        j = ga.join(gb, lsuffix='_a', rsuffix='_b', how='inner')
        j = j[(j['n_a'] >= 3) & (j['n_b'] >= 3)]
        d_pk = j['lpk_b'] - j['lpk_a']
        both = set(j.index)
        keyA = list(zip(A_['cls'], A_['client']))
        keyB = list(zip(B_['cls'], B_['client']))
        pa = np.array([k in both for k in keyA])
        pb = np.array([k in both for k in keyB])
        allA = set(ga.index)
        allB = set(gb.index)
        onlyA = np.array([k not in allB for k in keyA])
        onlyB = np.array([k not in allA for k in keyB])
        r = dict(n_pairs=int(len(j)), n_apps_with_pairs=int(j.index.get_level_values(0).nunique()),
                 share_pairs_packets_up=float((d_pk > 0).mean()),
                 median_change_log_packets=float(d_pk.median()),
                 median_ratio_packets=float(np.exp(d_pk.median())),
                 median_change_len30=float((j['len30_b'] - j['len30_a']).median()),
                 share_pairs_ratio_gt2=float((np.exp(d_pk) > 2).mean()),
                 share_pairs_ratio_gt5=float((np.exp(d_pk) > 5).mean()),
                 p90_ratio_packets=float(np.exp(np.percentile(d_pk, 90))),
                 share_pairs_ratio_lt_half=float((np.exp(d_pk) < 0.5).mean()),
                 paired_p99_packets=[float(np.percentile(np.expm1(A_['lpk'][pa]), 99)), float(np.percentile(np.expm1(B_['lpk'][pb]), 99))],
                 paired_median_packets=[float(np.median(np.expm1(A_['lpk'][pa]))), float(np.median(np.expm1(B_['lpk'][pb])))],
                 paired_mean_packets=[float(np.expm1(A_['lpk'][pa]).mean()), float(np.expm1(B_['lpk'][pb]).mean())],
                 paired_len30=[float(A_['len30'][pa].mean()), float(B_['len30'][pb].mean())],
                 left_only_mean_packets=float(np.expm1(A_['lpk'][onlyA]).mean()),
                 new_only_mean_packets=float(np.expm1(B_['lpk'][onlyB]).mean()),
                 flow_share_paired=[float(pa.mean()), float(pb.mean())])
        res['comparisons'][f'{a}vs{b}'] = r
        print(f'{a}vs{b}', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    dc, df_ = {}, {}
    for w in (24, 25, 26, 27):
        c, f = day_clients(w)
        dc.update(c)
        df_.update(f)
    res['daily'] = {str(k): dict(clients=int(dc[k]), flows=int(df_[k])) for k in sorted(dc) if 20220613 <= k <= 20220703}
    jdump(res, OUT + '.json')
    L = ['# 22 June 2022: same-client test of the summer-composition hypothesis (auto-generated)', '',
         f"Apps that never drop: {len(stable)}. Pairs = (app, client) with >= 3 flows in both weeks.", '',
         '| weeks | pairs | apps | pairs with more packets/flow | median per-pair ratio of packets/flow | paired-client mean packets/flow (before -> after) | paired share PPI_LEN=30 | clients seen only before: mean packets | only after |',
         '|---|---|---|---|---|---|---|---|---|']
    for k, r in res['comparisons'].items():
        L.append(f"| {k} | {r['n_pairs']} | {r['n_apps_with_pairs']} | {r['share_pairs_packets_up']:.2f} | {r['median_ratio_packets']:.3f} | "
                 f"{r['paired_mean_packets'][0]:.1f} -> {r['paired_mean_packets'][1]:.1f} | {r['paired_len30'][0]:.3f} -> {r['paired_len30'][1]:.3f} | "
                 f"{r['left_only_mean_packets']:.1f} | {r['new_only_mean_packets']:.1f} |")
    L += ['', 'Distinct clients and flows per day in the 10% sample (day = UTC date of TIME_FIRST):', '', '| day | clients | flows |', '|---|---|---|']
    for k, v in res['daily'].items():
        L.append(f"| {k} | {v['clients']} | {v['flows']} |")
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
