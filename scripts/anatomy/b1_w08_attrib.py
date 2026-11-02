#!/usr/bin/env python
"""Which inputs stepped on Monday 17 Feb 2025 in QUICEXT-25? (same design as a6 part A)
Per app, <= 2000 test flows per period, gradient boosting, 3-fold CV AUC, one feature group
at a time; median over apps. Periods are Mon-Fri day ranges:
  event:    10-14 Feb  vs 17-21 Feb 2025
  controls: 3-7 Feb vs 10-14 Feb;  24-28 Feb vs 3-7 Mar
App sets: 'stable' (never degrade, drop <= 0.15) and 'W08' (the 15 apps stepping in 2025-W08).
Groups: ppi_size, ppi_dir, ppi_ipt (log), phist_size, phist_ipt, flowstats (8 scalars, log
counts), quic_meta (QUIC_VERSION, CLIENT_VERSION, TOKEN_LENGTH, MULTIPLEXED, ZERO_RTT, ClientHello
extension bytes, n extensions, number of long-header packets), endreason.
Output: results/anatomy/b1_w08_attrib.{json,md}
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quic_data as Q  # noqa: E402
from a6_june22_inputs import auc  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
WD = f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks'
LAB = f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1'
WEEKS = ['2025-W06', '2025-W07', '2025-W08', '2025-W09', '2025-W10']
PERIODS = {'03-07Feb': ('2025-02-03', '2025-02-07'), '10-14Feb': ('2025-02-10', '2025-02-14'),
           '17-21Feb': ('2025-02-17', '2025-02-21'), '24-28Feb': ('2025-02-24', '2025-02-28'),
           '03-07Mar': ('2025-03-03', '2025-03-07')}
COMPS = [('10-14Feb', '17-21Feb'), ('03-07Feb', '10-14Feb'), ('24-28Feb', '03-07Mar')]
GROUPS = ['ppi_size', 'ppi_dir', 'ppi_ipt', 'phist_size', 'phist_ipt', 'flowstats', 'quic_meta', 'endreason']
NMAX = 2000
RNG = np.random.default_rng(0)


def load():
    parts = []
    for w in WEEKS:
        d = Q.load_split(f'{WD}/{w}/test.parquet', meta=True)
        t = pq.read_table(f'{WD}/{w}/test.parquet', columns=['QUIC_CLIENT_VERSION', 'QUIC_TOKEN_LENGTH', 'QUIC_MULTIPLEXED',
                                                              'QUIC_ZERO_RTT', 'QUIC_TLS_EXT_LEN', 'QUIC_PACKETS'])
        el = t['QUIC_TLS_EXT_LEN'].combine_chunks()
        off = el.offsets.to_numpy()
        ext_b = np.add.reduceat(np.r_[el.values.to_numpy(), 0], off[:-1]) * (np.diff(off) > 0)
        qp = t['QUIC_PACKETS'].combine_chunks()
        meta = np.stack([d['QUIC_VERSION'].astype(float), t['QUIC_CLIENT_VERSION'].to_numpy().astype(float),
                         t['QUIC_TOKEN_LENGTH'].to_numpy().astype(float), t['QUIC_MULTIPLEXED'].to_numpy().astype(float),
                         t['QUIC_ZERO_RTT'].to_numpy().astype(float), ext_b.astype(float), np.diff(off).astype(float),
                         np.diff(qp.offsets.to_numpy()).astype(float)], 1)
        lab = pd.read_parquet(f'{LAB}/{w}.parquet')
        lab = lab[lab['SPLIT'] == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
        day = pd.Series(d['TIME_FIRST']).dt.strftime('%Y-%m-%d').to_numpy()
        parts.append(dict(ppi=d['ppi'], fs=d['fs'], meta=meta, app=pd.Series(d['ROWKEY']).map(lab).to_numpy(), day=day))
        print(w, len(day), flush=True)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def gmat(D, g, ix):
    if g == 'ppi_size':
        return D['ppi'][ix, 2, :]
    if g == 'ppi_dir':
        return D['ppi'][ix, 1, :]
    if g == 'ppi_ipt':
        return np.log1p(D['ppi'][ix, 0, :])
    if g == 'phist_size':
        return D['fs'][ix, 8:24]
    if g == 'phist_ipt':
        return D['fs'][ix, 24:40]
    if g == 'flowstats':
        x = D['fs'][ix, :8].astype(float).copy()
        x[:, :4] = np.log1p(x[:, :4])
        return x
    if g == 'quic_meta':
        return D['meta'][ix]
    if g == 'endreason':
        return D['fs'][ix, 40:44]


def main():
    r = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))
    F = r['fits']
    sets = {'stable': [a for a, f in F.items() if f['drop'] <= 0.15],
            'W08': [a for a, f in F.items() if f['drop'] > 0.15 and f['step_wins'] and f['step_week_label'] == '2025-W08']}
    D = load()
    inp = {p: (D['day'] >= a) & (D['day'] <= b) for p, (a, b) in PERIODS.items()}
    res = {}
    for sname, apps in sets.items():
        for pa, pb in COMPS:
            per = {g: [] for g in GROUPS}
            for app in apps:
                ia = np.where(inp[pa] & (D['app'] == app))[0]
                ib = np.where(inp[pb] & (D['app'] == app))[0]
                if len(ia) < 200 or len(ib) < 200:
                    continue
                ia = RNG.permutation(ia)[:NMAX]
                ib = RNG.permutation(ib)[:NMAX]
                for g in GROUPS:
                    v = auc(gmat(D, g, ia), gmat(D, g, ib))
                    if v is not None:
                        per[g].append(v)
            key = f'{sname}|{pa} vs {pb}'
            res[key] = {g: dict(n=len(v), median=float(np.median(v)) if v else None,
                                share_ge_0p7=float(np.mean(np.array(v) >= 0.7)) if v else None) for g, v in per.items()}
            print(key, {g: (round(x['median'], 3) if x['median'] is not None else None) for g, x in res[key].items()}, flush=True)
    json.dump(res, open(f'{ROOT}/results/anatomy/b1_w08_attrib.json', 'w'), indent=1)
    L = ['# QUICEXT-25: which inputs stepped on 17 Feb 2025? (median per-app pre/post AUC; auto-generated)', '',
         '| apps | comparison | ' + ' | '.join(GROUPS) + ' |', '|---|---|' + '---|' * len(GROUPS)]
    for k, v in res.items():
        s, c = k.split('|')
        L.append(f'| {s} | {c} | ' + ' | '.join('-' if v[g]['median'] is None else f"{v[g]['median']:.2f}" for g in GROUPS) + ' |')
    open(f'{ROOT}/results/anatomy/b1_w08_attrib.md', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
