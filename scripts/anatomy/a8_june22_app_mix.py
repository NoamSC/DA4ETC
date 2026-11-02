#!/usr/bin/env python
"""Does a change in the APP MIX explain the 22 June 2022 jump in flow size (TLS-Year22)?
(App-level version of J. Luxemburk's summer-holiday hypothesis: short-flow traffic fades,
so the mix shifts toward long-flow apps.)

Full test splits, weeks 21, 23, 24, 26, 28, 30, aggregates only:
  1. App-mix change: total variation distance (TVD) between the app distributions of
     24 vs 26, against controls 21 vs 23 and 28 vs 30; the apps whose share moves most.
  2. Shift-share: global mean packets/flow, p90/p99 packets/flow, share PPI_LEN == 30, mean
     bytes/flow for (a) week a, (b) week b, (c) week b reweighted to week a's app mix
     (within-app change only), (d) week a reweighted to week b's app mix (mix change only).
     Share of the change explained by the mix = (d - a) / (b - a).
  3. Short-flow apps (median packets/flow in week a <= 12): their share of flows, a vs b.
Note: the dataset samples flows per service before the 1:10 split, so dataset app shares are
not raw network volumes; they are, however, exactly the mix the classifier sees.
Output: results/anatomy/a8_june22_app_mix.{json,md}
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
OUT = f'{ROOT}/results/anatomy/a8_june22_app_mix'
COMPS = [(24, 26), (21, 23), (28, 30)]


def load(w):
    import pyarrow.parquet as pq
    df = pq.read_table(f'{DATASET}/WEEK-2022-{w:02d}/test.parquet',
                       columns=['APP', 'PACKETS', 'PACKETS_REV', 'BYTES', 'BYTES_REV', 'PPI_LEN']).to_pandas()
    return pd.DataFrame({'app': df['APP'], 'pk': df['PACKETS'] + df['PACKETS_REV'],
                         'by': df['BYTES'] + df['BYTES_REV'], 'len30': (df['PPI_LEN'] == 30).astype(float)})


def wquant(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(cw, q)])


def stats(df, w=None):
    w = np.ones(len(df)) if w is None else w
    pk = df['pk'].to_numpy().astype(float)
    return dict(mean_pk=float(np.average(pk, weights=w)), p90_pk=wquant(pk, w, .90), p99_pk=wquant(pk, w, .99),
                len30=float(np.average(df['len30'], weights=w)), mean_by=float(np.average(df['by'], weights=w)))


def reweight(src, target_mix):
    """weights making src's app distribution equal target_mix (apps absent in src dropped)."""
    cur = src['app'].value_counts(normalize=True)
    ratio = (target_mix.reindex(cur.index).fillna(0) / cur)
    return src['app'].map(ratio).fillna(0).to_numpy()


def main():
    W = {w: load(w) for w in sorted({w for c in COMPS for w in c})}
    res = {}
    for a, b in COMPS:
        A, B = W[a], W[b]
        pa, pb = A['app'].value_counts(normalize=True), B['app'].value_counts(normalize=True)
        idx = pa.index.union(pb.index)
        pa, pb = pa.reindex(idx).fillna(0), pb.reindex(idx).fillna(0)
        tvd = 0.5 * float(np.abs(pa - pb).sum())
        movers = (pb - pa).sort_values()
        sa, sb = stats(A), stats(B)
        sb_within = stats(B, reweight(B, pa))
        sa_mix = stats(A, reweight(A, pb))
        expl = {k: ((sa_mix[k] - sa[k]) / (sb[k] - sa[k]) if abs(sb[k] - sa[k]) > 1e-12 else None) for k in sa}
        med = A.groupby('app')['pk'].median()
        short = med[med <= 12].index
        res[f'{a}vs{b}'] = dict(
            tvd_app_mix=tvd, n_apps=int(len(idx)),
            top_share_gainers={k: float(v) for k, v in movers.tail(5)[::-1].items()},
            top_share_losers={k: float(v) for k, v in movers.head(5).items()},
            week_a=sa, week_b=sb, week_b_at_a_mix=sb_within, week_a_at_b_mix=sa_mix,
            share_of_change_explained_by_mix=expl,
            short_flow_apps=int(len(short)), short_flow_share=[float(pa[short].sum()), float(pb.reindex(short).fillna(0).sum())])
        print(f'{a}vs{b}', 'TVD', round(tvd, 3), 'explained by mix', {k: (round(v, 3) if v is not None else None) for k, v in expl.items()}, flush=True)
    jdump(res, OUT + '.json')
    L = ['# 22 June 2022: does the app mix explain the flow-size jump? (auto-generated)', '',
         '| weeks | app-mix TVD | short-flow apps\' share (a -> b) | p99 packets/flow: a / b / b at a\'s mix / a at b\'s mix | share PPI_LEN=30: a / b / b at a\'s mix / a at b\'s mix | mean bytes/flow: a / b / b at a\'s mix |',
         '|---|---|---|---|---|---|']
    for k, r in res.items():
        f = lambda key, p=0: ' / '.join(f'{r[s][key]:.{p}f}' for s in ('week_a', 'week_b', 'week_b_at_a_mix', 'week_a_at_b_mix'))  # noqa: E731
        L.append(f"| {k} | {r['tvd_app_mix']:.3f} | {r['short_flow_share'][0]:.3f} -> {r['short_flow_share'][1]:.3f} | {f('p99_pk')} | "
                 f"{f('len30', 3)} | {r['week_a']['mean_by']:.0f} / {r['week_b']['mean_by']:.0f} / {r['week_b_at_a_mix']['mean_by']:.0f} |")
    L += ['', 'Share of each change explained by the app mix alone ((a at b\'s mix - a) / (b - a)):', '']
    for k, r in res.items():
        L.append(f"- {k}: " + ', '.join(f"{m}: {v:.2f}" for m, v in r['share_of_change_explained_by_mix'].items() if v is not None))
    L += ['', 'Largest share gainers / losers (share points):', '']
    for k, r in res.items():
        L.append(f"- {k}: up " + ', '.join(f"{a} {v:+.3f}" for a, v in r['top_share_gainers'].items()) +
                 '; down ' + ', '.join(f"{a} {v:+.3f}" for a, v in r['top_share_losers'].items()))
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
