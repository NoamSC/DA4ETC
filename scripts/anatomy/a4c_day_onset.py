#!/usr/bin/env python
"""Check 3a follow-up 2: date the weeks 25-26 packet-count shift to a day, and test the
segmentation signature (bytes unchanged, packets up, bytes/packet down).

Days 2022-06-06 .. 2022-07-10 (weeks 23-27) from test.parquet (TIME_FIRST), aggregates:
  global per day: flows, p50/p90/p99 PACKETS, share PPI_LEN==30, mean BYTES+BYTES_REV,
  mean bytes per packet (both directions), share of flows with >=1 PPI packet <= 100 B
  among the first 30 (small-packet share).
  within-app (apps WITHOUT a step, >=50 flows that day): median over apps of
  day/baseline ratio for mean PACKETS, mean total bytes, mean bytes per packet
  (baseline = days 2022-06-06..06-12).
Output: results/anatomy/a4c_day_onset.{json,md}
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, NCLS, jdump  # noqa: E402
import a2_jump_taxonomy as A  # noqa: E402

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
OUT = f'{ROOT}/results/anatomy/a4c_day_onset'
WEEKS = [23, 24, 25, 26, 27]
BASE_DAYS = [f'2022-06-{d:02d}' for d in range(6, 13)]


def main():
    import pyarrow.parquet as pq
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path(DATASET))
    _, fits = A.static_fits()
    nostep = np.array(sorted(c for c, r in fits.items() if not (r['drop'] > 0.15 and r['step_wins'])))
    frames = []
    for w in WEEKS:
        t = pq.read_table(f'{DATASET}/WEEK-2022-{w:02d}/test.parquet',
                          columns=['APP', 'TIME_FIRST', 'PACKETS', 'PACKETS_REV', 'BYTES', 'BYTES_REV',
                                   'PPI_LEN', 'PPI_SIZES'])
        sizes = t['PPI_SIZES'].combine_chunks()
        off = sizes.offsets.to_numpy()
        val = sizes.values.to_numpy()
        small = np.zeros(len(off) - 1, bool)
        idx = np.repeat(np.arange(len(off) - 1), np.diff(off))
        small[np.unique(idx[(val > 0) & (val <= 100)])] = True
        df = t.drop(['PPI_SIZES']).to_pandas()
        df['small'] = small
        df = df[df['APP'].isin(n2i)]
        df['cls'] = df['APP'].map(n2i).astype(int)
        df['day'] = df['TIME_FIRST'].astype(str).str[:10]
        df['pk'] = df['PACKETS'] + df['PACKETS_REV']
        df['by'] = df['BYTES'] + df['BYTES_REV']
        frames.append(df[['cls', 'day', 'PACKETS', 'pk', 'by', 'PPI_LEN', 'small']])
        print('week', w, len(df), flush=True)
    df = pd.concat(frames)
    days = sorted(d for d in df['day'].unique() if '2022-06-06' <= d <= '2022-07-10')
    g = df.groupby('day')
    glob = []
    for d in days:
        x = g.get_group(d)
        glob.append(dict(day=d, flows=len(x),
                         packets_p50=float(x['PACKETS'].quantile(.5)), packets_p90=float(x['PACKETS'].quantile(.9)),
                         packets_p99=float(x['PACKETS'].quantile(.99)), share_len30=float((x['PPI_LEN'] == 30).mean()),
                         mean_bytes=float(x['by'].mean()), bytes_per_packet=float(x['by'].sum() / x['pk'].sum()),
                         share_small_pkt=float(x['small'].mean())))
    a = df[df['cls'].isin(nostep)].groupby(['cls', 'day']).agg(n=('pk', 'size'), pk=('pk', 'mean'),
                                                               by=('by', 'mean'), small=('small', 'mean'))
    a['bpp'] = a['by'] / a['pk']
    a = a[a['n'] >= 50].reset_index()
    base = a[a['day'].isin(BASE_DAYS)].groupby('cls')[['pk', 'by', 'bpp', 'small']].mean()
    within = []
    for d in days:
        x = a[a['day'] == d].set_index('cls')
        j = x.join(base, rsuffix='_b', how='inner')
        within.append(dict(day=d, n_apps=len(j),
                           pk_ratio=float(np.median(j['pk'] / j['pk_b'])),
                           by_ratio=float(np.median(j['by'] / j['by_b'])),
                           bpp_ratio=float(np.median(j['bpp'] / j['bpp_b'])),
                           small_diff=float(np.median(j['small'] - j['small_b'])),
                           share_pk_up25=float(np.mean(j['pk'] / j['pk_b'] > 1.25))))
    res = dict(global_days=glob, within_nostep=within, n_nostep=len(nostep), base_days=BASE_DAYS)
    jdump(res, OUT + '.json')
    L = ['# 3a follow-up 2: day-level onset and segmentation signature (auto-generated)', '',
         '| day | flows | packets p50 / p90 / p99 | share PPI_LEN=30 | mean bytes | bytes/packet | share flows w/ small (<=100 B) pkt | no-step apps: median ratio packets / bytes / bytes-per-packet | d small-pkt share | share apps packets +25% |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for gr, wr in zip(glob, within):
        L.append(f"| {gr['day']} | {gr['flows']} | {gr['packets_p50']:.0f} / {gr['packets_p90']:.0f} / {gr['packets_p99']:.0f} | "
                 f"{gr['share_len30']:.3f} | {gr['mean_bytes']:.0f} | {gr['bytes_per_packet']:.0f} | {gr['share_small_pkt']:.3f} | "
                 f"{wr['pk_ratio']:.2f} / {wr['by_ratio']:.2f} / {wr['bpp_ratio']:.2f} | {wr['small_diff']:+.3f} | {wr['share_pk_up25']:.2f} |")
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')
    print('wrote', OUT + '.json')


if __name__ == '__main__':
    main()
