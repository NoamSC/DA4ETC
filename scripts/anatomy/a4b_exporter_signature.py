#!/usr/bin/env python
"""Check 3a follow-up: does the weeks 25-26 shift carry an exporter/timeout signature?

Weeks 8-12 (week-10 control) and 18-32, test.parquet, aggregates only:
  - FLOW_ENDREASON_{IDLE,ACTIVE,END,OTHER} shares (a timeout-config change moves these)
  - global DURATION and PACKETS quantiles (p50, p90, p99, p99.9, max): an active-timeout
    change moves the upper tail / cap of DURATION
  - within-app (composition-free) change for apps WITHOUT a step (week-16 fits):
    per-app mean PACKETS, share PPI_LEN==30, share ended by ACTIVE timeout, p90 DURATION;
    median over apps of the ratio (week w / mean of weeks 20-23), so app-mix changes
    cannot produce it.
Output: results/anatomy/a4b_exporter_signature.{json,md}
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, NCLS, jdump  # noqa: E402
import a2_jump_taxonomy as A  # noqa: E402

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
OUT = f'{ROOT}/results/anatomy/a4b_exporter_signature'
WEEKS = list(range(8, 13)) + list(range(18, 33))
ER = ['FLOW_ENDREASON_IDLE', 'FLOW_ENDREASON_ACTIVE', 'FLOW_ENDREASON_END', 'FLOW_ENDREASON_OTHER']
Q = [50, 90, 99, 99.9, 100]
BASE = [20, 21, 22, 23]


def main():
    import pyarrow.parquet as pq
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path(DATASET))
    _, fits = A.static_fits()
    nostep = sorted(c for c, r in fits.items() if not (r['drop'] > 0.15 and r['step_wins']))
    rows, per_app = [], {}
    for w in WEEKS:
        df = pq.read_table(f'{DATASET}/WEEK-2022-{w:02d}/test.parquet',
                           columns=['APP', 'DURATION', 'PACKETS', 'PPI_LEN'] + ER).to_pandas()
        df = df[df['APP'].isin(n2i)]
        df['cls'] = df['APP'].map(n2i).astype(int)
        df['len30'] = (df['PPI_LEN'] == 30).astype(float)
        r = dict(week=w, n=len(df))
        for e in ER:
            r[e.split('_')[-1].lower()] = float(df[e].mean())
        for col in ('DURATION', 'PACKETS'):
            qs = np.percentile(df[col].to_numpy(), Q)
            for q, v in zip(Q, qs):
                r[f'{col.lower()}_p{q}'] = float(v)
        rows.append(r)
        g = df.groupby('cls')
        m = g.agg(packets=('PACKETS', 'mean'), len30=('len30', 'mean'),
                  active=('FLOW_ENDREASON_ACTIVE', 'mean'), n=('PACKETS', 'size'))
        m['dur_p90'] = g['DURATION'].quantile(0.9)
        per_app[w] = m
        print(w, {k: round(v, 3) for k, v in r.items() if k in ('idle', 'active', 'end', 'other', 'duration_p99.9', 'duration_p100', 'packets_p50', 'packets_p99')}, flush=True)
    # within-app ratios for no-step apps
    within = []
    base = {k: np.nanmean(np.stack([per_app[b][k].reindex(range(NCLS)).to_numpy() for b in BASE]), axis=0)
            for k in ('packets', 'len30', 'active', 'dur_p90')}
    nb = np.nanmin(np.stack([per_app[b]['n'].reindex(range(NCLS)).to_numpy() for b in BASE]), axis=0)
    for w in WEEKS:
        m = per_app[w].reindex(range(NCLS))
        ok = np.zeros(NCLS, bool)
        ok[nostep] = True
        ok &= (m['n'].to_numpy() >= 100) & (nb >= 100)
        row = dict(week=w, n_apps=int(ok.sum()))
        for k in ('packets', 'len30', 'active', 'dur_p90'):
            v = m[k].to_numpy()[ok]
            b = base[k][ok]
            with np.errstate(invalid='ignore', divide='ignore'):
                if k in ('len30', 'active'):
                    d = v - b
                    row[f'{k}_median_diff'] = float(np.nanmedian(d))
                    row[f'{k}_share_up_0.05'] = float(np.nanmean(d > 0.05))
                else:
                    ratio = v / b
                    row[f'{k}_median_ratio'] = float(np.nanmedian(ratio))
                    row[f'{k}_share_ratio_gt_1.25'] = float(np.nanmean(ratio > 1.25))
        within.append(row)
    res = dict(weeks=WEEKS, global_rows=rows, within_nostep=within, baseline_weeks=BASE,
               n_nostep_apps=len(nostep))
    jdump(res, OUT + '.json')
    L = ['# 3a follow-up: exporter / timeout signature (auto-generated)', '',
         '| week | flows | end: idle | active | end | other | duration p90 / p99 / p99.9 / max (s) | packets p50 / p90 / p99 |',
         '|---|---|---|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {r['week']} | {r['n']} | {r['idle']:.3f} | {r['active']:.3f} | {r['end']:.3f} | {r['other']:.3f} | "
                 f"{r['duration_p90']:.1f} / {r['duration_p99']:.1f} / {r['duration_p99.9']:.1f} / {r['duration_p100']:.1f} | "
                 f"{r['packets_p50']:.0f} / {r['packets_p90']:.0f} / {r['packets_p99']:.0f} |")
    L += ['', f'Within-app, apps WITHOUT a step (n={len(nostep)} eligible; >=100 flows), vs mean of weeks {BASE}:', '',
          '| week | apps | median ratio mean packets | share ratio > 1.25 | median d share PPI_LEN=30 | share up > 0.05 | median d share ACTIVE-timeout end | share up > 0.05 | median ratio p90 duration |',
          '|---|---|---|---|---|---|---|---|---|']
    for r in within:
        L.append(f"| {r['week']} | {r['n_apps']} | {r['packets_median_ratio']:.2f} | {r['packets_share_ratio_gt_1.25']:.2f} | "
                 f"{r['len30_median_diff']:+.3f} | {r['len30_share_up_0.05']:.2f} | {r['active_median_diff']:+.3f} | "
                 f"{r['active_share_up_0.05']:.2f} | {r['dur_p90_median_ratio']:.2f} |")
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')
    print('wrote', OUT + '.json')


if __name__ == '__main__':
    main()
