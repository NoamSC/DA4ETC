#!/usr/bin/env python
"""B1: CESNET-QUICEXT-25 weekly splits from the Zenodo monthly zips (no labels yet).

- Reads daily parquet files straight out of the md5-verified zips (no extracted copy).
- Week = ISO calendar week of TIME_FIRST in Europe/Prague local time (TIME_FIRST is
  clipped to the hour by the dataset). Edge weeks (Jun 2024 start, May 2025 end) are
  partial and flagged; outage days (31 Oct 2024; 11-14 Dec 2024; 15-16 Mar 2025) are
  simply absent and flagged per week.
- Adds, per flow:
    ROWKEY     int64 hash of (QUIC_OCCID, QUIC_OSCID, QUIC_SCID, DST_IP, TIME_FIRST,
               TIME_LAST, BYTES, BYTES_REV, PACKETS, PACKETS_REV): join key for the
               datazoo labels when the server is back (uniqueness reported)
    FP_EXT     int64 hash of the SORTED QUIC_TLS_EXT_TYPE list (JA4-style; Chrome
               shuffles extension order)
    FP_CLIENT  int64 hash of (sorted ext types, QUIC_USER_AGENT): the lab-session
               client proxy (coarser than one machine; there is no SRC_IP)
- 70/30 train/test split per week, seed 42 + week index (TLS-Year22 convention).
Output: /home/anatbr/dataset/CESNET-QUICEXT-25/weeks/<YYYY-Www>/{train,test}.parquet + week.json
Skips weeks whose outputs exist; builds a week only when all of its months are verified.
Run (CPU, with python -I): python -I scripts/anatomy/b1_build_weeks.py [--week 2024-W27]
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
BASE = f'/home/anatbr/dataset/CESNET-QUICEXT-25'
RAW = f'{BASE}/raw'
OUTD = f'{BASE}/weeks'
OUTAGE = {'2024-10-31', '2024-12-11', '2024-12-12', '2024-12-13', '2024-12-14', '2025-03-15', '2025-03-16'}
REDUCED = {'2024-10-30', '2024-11-01', '2024-12-10', '2024-12-15'}
START, END = dt.date(2024, 6, 1), dt.date(2025, 5, 31)


def h64(parts):
    return np.array([int.from_bytes(hashlib.blake2b(p.encode(), digest_size=8).digest(), 'little', signed=True)
                     for p in parts], dtype=np.int64)


def all_weeks():
    d, out = START, {}
    while d <= END:
        y, w, _ = d.isocalendar()
        out.setdefault(f'{y}-W{w:02d}', []).append(d)
        d += dt.timedelta(days=1)
    return out


def unify(tabs):
    """Daily files disagree on some scalar types (e.g. QUIC_TOKEN_LENGTH uint64 vs
    double when a day has nulls): cast every conflicting numeric column to float64."""
    types = {}
    for t in tabs:
        for f in t.schema:
            types.setdefault(f.name, set()).add(str(f.type))
    bad = {n for n, ts in types.items() if len(ts) > 1}
    out = []
    for t in tabs:
        for n in bad:
            if n in t.column_names:
                i = t.column_names.index(n)
                t = t.set_column(i, n, t.column(n).cast(pa.float64()))
        out.append(t)
    if bad:
        print('  cast to float64:', sorted(bad), flush=True)
    return out


def read_day(day):
    zp = f'{RAW}/{day:%Y-%m}.zip'
    if not os.path.exists(zp + '.ok'):
        return 'not_downloaded', None
    with zipfile.ZipFile(zp) as z:
        name = f'{day:%Y%m%d}.parquet'
        names = [n for n in z.namelist() if n.endswith(name)]
        if not names:
            return 'missing', None
        return 'ok', pq.read_table(io.BytesIO(z.read(names[0])))


def build_week(key, days, widx):
    od = f'{OUTD}/{key}'
    if os.path.exists(f'{od}/week.json'):
        print(key, 'exists, skip', flush=True)
        return
    tabs, status = [], {}
    for d in days:
        st, t = read_day(d)
        status[str(d)] = st
        if st == 'not_downloaded':
            print(key, 'waiting for month', f'{d:%Y-%m}', flush=True)
            return
        if t is not None:
            tabs.append(t)
    if not tabs:
        return
    tbl = pa.concat_tables(unify(tabs), promote_options='default')
    df = tbl.to_pandas()
    # ISO week by local TIME_FIRST (daily files can straddle midnight)
    tf = df['TIME_FIRST']
    iso = tf.dt.isocalendar()
    wk = iso['year'].astype(str) + '-W' + iso['week'].astype(int).map('{:02d}'.format)
    n_other_week = int((wk != key).sum())
    ext = df['QUIC_TLS_EXT_TYPE'].map(lambda v: ','.join(map(str, sorted(v))) if v is not None else '')
    ua = df['QUIC_USER_AGENT'].fillna('')
    df['FP_EXT'] = h64(ext.tolist())
    df['FP_CLIENT'] = h64((ext + '|' + ua).tolist())
    kcols = ['QUIC_OCCID', 'QUIC_OSCID', 'QUIC_SCID', 'DST_IP', 'TIME_FIRST', 'TIME_LAST',
             'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV']
    df['ROWKEY'] = h64(df[kcols].astype(str).agg('|'.join, axis=1).tolist())
    n_dup = int(df['ROWKEY'].duplicated().sum())
    rng = np.random.RandomState(42 + widx)
    is_test = rng.rand(len(df)) < 0.30
    os.makedirs(od, exist_ok=True)
    for name, m in (('train', ~is_test), ('test', is_test)):
        pq.write_table(pa.Table.from_pandas(df[m].reset_index(drop=True), preserve_index=False),
                       f'{od}/{name}.parquet', compression='zstd')
    meta = dict(week=key, week_index=widx, days=[str(d) for d in days], day_status=status,
                n_rows=len(df), n_train=int((~is_test).sum()), n_test=int(is_test.sum()),
                n_rows_time_first_in_other_week=n_other_week, rowkey_duplicates=n_dup,
                partial_week=len(days) < 7, outage_days=sorted(str(d) for d in days if str(d) in OUTAGE),
                reduced_days=sorted(str(d) for d in days if str(d) in REDUCED),
                split_seed=42 + widx)
    json.dump(meta, open(f'{od}/week.json', 'w'), indent=1)
    print(key, {k: meta[k] for k in ('n_rows', 'rowkey_duplicates', 'n_rows_time_first_in_other_week', 'partial_week', 'outage_days')}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', default=None)
    a = ap.parse_args()
    W = all_weeks()
    keys = sorted(W)
    json.dump({k: [str(d) for d in v] for k, v in W.items()}, open(f'{BASE}/week_calendar.json', 'w'), indent=1)
    for i, k in enumerate(keys):
        if a.week and k != a.week:
            continue
        build_week(k, W[k], i)


if __name__ == '__main__':
    main()
