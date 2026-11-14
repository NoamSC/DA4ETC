#!/usr/bin/env python
"""A11: the histogram-export / curation artifact in CESNET-TLS-Year22 (dataset author's note, Nov 2026).

Until 22 June 2022 three peering links exported flows without packet histograms; curation then dropped their flows with
PPI_LEN = 30, so the share of PPI_LEN = 30 flows of the apps carried on those links jumps when the export came back
(22 June 10:38-10:52 UTC) and drops when it was disabled (one link 18 January; two links on an unknown date, February-June).
  --build    per day x app and per hour (all apps): flows, flows with PPI_LEN = 30 (published daily parquet files)
             -> results/anatomy/a11_ppilen30.npz
  --exposure per day x app, 15-29 June: flows with PPI_LEN < 30 and those whose histogram total equals PPI_LEN (histograms
             rebuilt from the sequence match it exactly; exported ones differ) -> results/anatomy/a11_phist_exact.npz;
             exposure = exact share 15-21 June minus 23-29 June (~ the app's share of flows on the three links)
  --analyze  affected apps (PPI_LEN = 30 share 13-21 June vs 23 June - 1 July, against the same statistic at every other
             day boundary of the year as the null) and the dates where the affected apps' daily share changes most
             -> results/anatomy/a11_link_artifact.json
Aggregates only (no per-flow or per-client output).
"""
import argparse
import glob
import json
import os
import sys
from datetime import date, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402

DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
NPZ = f'{ROOT}/results/anatomy/a11_ppilen30.npz'
EXP = f'{ROOT}/results/anatomy/a11_phist_exact.npz'
EXP_DAYS = [date(2022, 6, 15) + timedelta(d) for d in range(15)]
OUT = f'{ROOT}/results/anatomy/a11_link_artifact.json'
APPS = json.load(open(f'{DS}/label_mapping.json'))
NA = len(APPS)
DAYS = [date(2022, 1, 1) + timedelta(d) for d in range(365)]
WIN = 9                          # days on each side of a boundary for the affected-app test
MIN_FLOWS = 300                  # flows per side for an app to be tested


def build():
    import pandas as pd
    import pyarrow.parquet as pq
    N = np.zeros((len(DAYS), NA), np.int64)
    N30 = np.zeros_like(N)
    H, H30 = np.zeros(len(DAYS) * 24, np.int64), np.zeros(len(DAYS) * 24, np.int64)
    for i, d in enumerate(DAYS):
        f = glob.glob(f'{DS}/WEEK-2022-*/{d}/flows-{d:%Y%m%d}.parquet')
        if not f:
            print('missing', d, flush=True)
            continue
        t = pq.read_table(f[0], columns=['APP', 'PPI_LEN', 'TIME_FIRST']).to_pandas()
        a = t['APP'].map(APPS).to_numpy()
        is30 = (t['PPI_LEN'].to_numpy() == 30)
        N[i] = np.bincount(a, minlength=NA)
        N30[i] = np.bincount(a, weights=is30, minlength=NA).astype(np.int64)
        ts = pd.to_datetime(t['TIME_FIRST'])
        h = ((ts - pd.Timestamp('2022-01-01')).dt.total_seconds() // 3600).astype(np.int64).to_numpy()
        ok = (h >= 0) & (h < len(H))
        H += np.bincount(h[ok], minlength=len(H))
        H30 += np.bincount(h[ok], weights=is30[ok], minlength=len(H)).astype(np.int64)
        print(d, len(t), flush=True)
    np.savez_compressed(NPZ, days=np.array([str(d) for d in DAYS]), apps=np.array(sorted(APPS, key=APPS.get)),
                        N=N, N30=N30, H=H, H30=H30)


def exposure_build():
    import pandas as pd
    import pyarrow.parquet as pq

    def hsum(col):
        return col.str.strip('[]').str.split(',', expand=True).astype(np.int64).sum(1).to_numpy()
    n, ex = np.zeros((len(EXP_DAYS), NA), np.int64), np.zeros((len(EXP_DAYS), NA), np.int64)
    for i, d in enumerate(EXP_DAYS):
        f = glob.glob(f'{DS}/WEEK-2022-*/{d}/flows-{d:%Y%m%d}.parquet')[0]
        t = pq.read_table(f, columns=['APP', 'PPI_LEN', 'PHIST_SRC_SIZES', 'PHIST_DST_SIZES']).to_pandas()
        short = t['PPI_LEN'].to_numpy() < 30
        a = t['APP'].map(APPS).to_numpy()[short]
        exact = (hsum(t['PHIST_SRC_SIZES'][short]) + hsum(t['PHIST_DST_SIZES'][short])) == t['PPI_LEN'].to_numpy()[short]
        n[i], ex[i] = np.bincount(a, minlength=NA), np.bincount(a, weights=exact, minlength=NA).astype(np.int64)
        print(d, int(short.sum()), flush=True)
    np.savez_compressed(EXP, days=np.array([str(d) for d in EXP_DAYS]), n=n, exact=ex)


def side_shares(N, N30, i):
    """PPI_LEN = 30 share per app over WIN days before day i and WIN days after day i (day i itself excluded)."""
    b, a = slice(max(0, i - WIN), i), slice(i + 1, i + 1 + WIN)
    nb, na = N[b].sum(0), N[a].sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return N30[b].sum(0) / nb, N30[a].sum(0) / na, np.minimum(nb, na)


def analyze():
    z = np.load(NPZ)
    N, N30, apps = z['N'], z['N30'], list(z['apps'])
    i22 = [str(d) for d in z['days']].index('2022-06-22')
    sb, sa, n = side_shares(N, N30, i22)
    ok = n >= MIN_FLOWS
    jump = np.where(ok, sa - sb, np.nan)
    # null: the same jump at every other day boundary of the year (days >= WIN + 1 from 22 June and from the year ends)
    null = []
    for i in range(WIN, len(N) - WIN - 1):
        if abs(i - i22) <= WIN:
            continue
        b, a, m = side_shares(N, N30, i)
        null.append(np.where(m >= MIN_FLOWS, a - b, np.nan))
    null = np.array(null)
    p99 = np.nanpercentile(np.abs(null), 99, axis=0)          # per-app 99th percentile of |jump| at other boundaries
    affected = [int(c) for c in np.where(ok & (jump > p99) & (jump >= 0.03))[0]]
    # dates: daily PPI_LEN = 30 share of the affected apps (pooled); largest day-over-day changes (7-day means either side)
    daily = N30[:, affected].sum(1) / np.maximum(1, N[:, affected].sum(1))
    other = [c for c in range(NA) if c not in affected]
    daily_o = N30[:, other].sum(1) / np.maximum(1, N[:, other].sum(1))
    steps = []
    for i in range(7, len(daily) - 7):
        steps.append((float(daily[i:i + 7].mean() - daily[i - 7:i].mean()), str(z['days'][i])))
    big = sorted(steps, key=lambda x: -abs(x[0]))
    picked = []
    for s, d in big:                                            # keep local extrema at least 10 days apart
        if all(abs((date.fromisoformat(d) - date.fromisoformat(p[1])).days) >= 10 for p in picked):
            picked.append((s, d))
        if len(picked) == 6:
            break
    hrs = np.arange(len(z['H']))
    h22 = slice(i22 * 24 - 24, i22 * 24 + 48)
    out = dict(
        rule=f'affected = PPI_LEN=30 share rises by >= 0.03 from 13-21 Jun to 23 Jun-1 Jul and beyond the app\'s 99th pct |change| '
             f'at every other day boundary ({WIN}-day windows, >= {MIN_FLOWS} flows per side)',
        n_affected=len(affected),
        affected=sorted([dict(app=apps[c], share_before=round(float(sb[c]), 3), share_after=round(float(sa[c]), 3),
                              null_p99=round(float(p99[c]), 3), flows_per_day=int(N[:, c].sum() / 365)) for c in affected],
                        key=lambda r: -(r['share_after'] - r['share_before'])),
        affected_share_of_flows=float(N[:, affected].sum() / N.sum()),
        daily_share_affected=[round(float(x), 4) for x in daily], daily_share_other=[round(float(x), 4) for x in daily_o],
        days=[str(d) for d in z['days']],
        largest_changes_affected=[dict(date=d, change_7d=round(s, 4)) for s, d in picked],
        hourly_22jun_utc=[dict(hour=str(np.datetime64('2022-01-01T00') + np.timedelta64(int(h), 'h')),
                               share30=round(float(z['H30'][h] / max(1, z['H'][h])), 4)) for h in hrs[h22]])
    if os.path.exists(EXP):
        e = np.load(EXP)
        k = [str(d) for d in e['days']].index('2022-06-22')
        with np.errstate(invalid='ignore', divide='ignore'):
            pre, post = e['exact'][:k].sum(0) / e['n'][:k].sum(0), e['exact'][k + 1:].sum(0) / e['n'][k + 1:].sum(0)
        out['exposure'] = {apps[c]: round(float(pre[c] - post[c]), 3) for c in range(NA) if np.isfinite(pre[c] - post[c])}
        out['exposure_rule'] = 'exact histogram-total = PPI_LEN share of PPI_LEN < 30 flows, 15-21 June minus 23-29 June'
    jdump(out, OUT)
    print(json.dumps({k: out[k] for k in ('n_affected', 'affected_share_of_flows', 'largest_changes_affected')}, indent=1))
    print([r['app'] for r in out['affected']])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--analyze', action='store_true')
    ap.add_argument('--exposure', action='store_true')
    a = ap.parse_args()
    if a.exposure and not os.path.exists(EXP):
        exposure_build()
    if a.build and not os.path.exists(NPZ):
        build()
    if a.analyze:
        analyze()
