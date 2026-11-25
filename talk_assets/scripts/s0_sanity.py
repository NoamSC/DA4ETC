#!/usr/bin/env python
"""Talk sanity check: recompute the paper's Table 2 shares and the Fig. 10 last-12-week macro-F1 values from the stored
per-week outputs (not from the summary JSONs), then compare with the JSONs the paper numbers come from.

  Table 2  TLS: refit every app from figs_repro/isolation_scores_cache.npz with the paper rule (anat_common.fit_all + gate,
           22 June and week-50 artifact steps removed; p30_hero_candidates.anatomy). QUIC: refit from the source_final panel
           (p30_hero_candidates.quic_anatomy). Spot check: the cache's per-app F1 equals F1 recomputed from the raw
           predictions (results/inference/cesnet_mm_repro_w16_vanilla) for three weeks.
  Fig. 10  TLS static and DANN (last epoch): macro-F1 over all 180 apps (absent = 0) on the evaluation rows
           (lab_labels_grid.eidx_dense) recomputed from the prediction npz files, weeks 41-52. QUIC static: source_final
           predictions on the repair-pool rows, all 50 apps, the 12 weeks of results/anatomy/quic/fq_weeks.json (p14 logic).
Output: talk_assets/data/s0_sanity.json
Run (repo root): python talk_assets/scripts/s0_sanity.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path[:0] = [f'{ROOT}/scripts/anatomy', f'{ROOT}/scripts/analysis']
from anat_common import counts_from_labels, f1_from_counts, jdump  # noqa: E402
import p30_hero_candidates as H  # noqa: E402

R = f'{ROOT}/results/anatomy/paper'
out = {}

# ---------------------------------------------------------------- Table 2
W, F1, N, ref, ft, st, chk = H.anatomy()            # asserts (eligible, degraded, step) == p25 A9_w50mech
deg = [c for c, r in ft.items() if r['drop'] > 0.15]
g = {c: dict(ft[c], step_wins=ft[c]['step_wins'] and ft[c]['step_pre'] - ft[c]['step_post'] >= H.GATE) for c in deg}
d = np.array([g[c]['drop'] for c in deg])
s = np.array([g[c]['step_wins'] for c in deg])
out['tls_table2'] = dict(eligible=len(ft), degraded=len(deg), step=int(s.sum()), share=float(s.mean()),
                         lost_f1_in_steps=float(d[s].sum() / d.sum()), json=chk['step_fraction'])
dates, Y, fq, stq, classes, wk, nw = H.quic_anatomy()   # asserts == p1 QUIC gated
degq = [c for c, r in fq.items() if r['drop'] > 0.15]
out['quic_table2'] = dict(eligible=len(fq), degraded=len(degq), step=len(stq), share=len(stq) / len(degq))

# spot check: cache F1 == F1 from raw predictions (all rows of the week)
cz = np.load(f'{ROOT}/figs_repro/isolation_scores_cache.npz', allow_pickle=True)
spot = {}
for w in (17, 30, 52):
    z = np.load(f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla/WEEK-2022-{w:02d}.npz')
    f = f1_from_counts(counts_from_labels(z['true_labels'].astype(int), z['pred_labels'].astype(int)))[0]
    i = list(cz['week_nums']).index(w)
    m = cz['Ntrue'][i] >= 30
    spot[w] = float(np.nanmax(np.abs(f[m] - cz['F1_true'][i][m])))
out['tls_cache_vs_raw_maxabs'] = spot

# ---------------------------------------------------------------- Fig. 10 (macro-F1, last 12 weeks)
import lab_labels_grid as G  # noqa: E402


def tls_macro(d, weeks=range(41, 53)):
    v = {}
    for w in weeks:
        z = np.load(f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz')
        t, p = z['true_labels'].astype(int), z['pred_labels'].astype(int)
        ev = G.eidx_dense(w)
        if len(t) != len(ev):
            t, p = t[ev], p[ev]
        v[w] = float(f1_from_counts(counts_from_labels(t, p))[0].mean())
    return float(np.mean(list(v.values()))), v


a1 = json.load(open(f'{R}/a1_tls_v2.json'))['MM-w16']
dann_dir = a1['methods']['DANN last epoch (label-free, Agent-1 P1)']['dir']
out['tls_static_fq'], _ = tls_macro(a1['static'])
out['tls_dann_fq'], _ = tls_macro(dann_dir)
out['tls_dirs'] = dict(static=a1['static'], dann=dann_dir)
anc = json.load(open(f'{ROOT}/results/critics_repro/lab_labels/corrected_anchor.json'))
out['tls_static_json'] = anc['static_eval_rows']

from b7_uda_quic import QD, RUN, test_labels  # noqa: E402
fqw = json.load(open(f'{QD}/fq_weeks.json'))
cls = json.load(open(f'{QD}/{RUN}/classes.json'))['classes']
c2i = {c: i for i, c in enumerate(cls)}
qv = {}
for w in fqw:
    z = np.load(f'{QD}/infer_{RUN}/{w}.npz')
    ei = z['embedding_indices']
    app = pd.Series(z['rowkey'][ei]).map(test_labels(w))
    k = app.isin(c2i).to_numpy()
    t = app[k].map(c2i).to_numpy().astype(int)
    p = z['pred'][ei[k]].astype(int)
    qv[w] = float(f1_from_counts(counts_from_labels(t, p, len(cls)))[0].mean())
out['quic_static_last12'] = float(np.mean(list(qv.values())))
out['quic_static_json'] = json.load(open(f'{R}/p14_quic_uda.json'))['methods']['static']['last12_mean']
out['quic_fq_weeks'] = fqw

exp = dict(tls_deg=116, tls_share=0.53, quic_deg=33, quic_share=0.85, tls_static=0.625, quic_static=0.655, tls_dann=0.646)
got = dict(tls_deg=out['tls_table2']['degraded'], tls_share=round(out['tls_table2']['share'], 2),
           quic_deg=out['quic_table2']['degraded'], quic_share=round(out['quic_table2']['share'], 2),
           tls_static=round(out['tls_static_fq'], 3), quic_static=round(out['quic_static_last12'], 3),
           tls_dann=round(out['tls_dann_fq'], 3))
out['check'] = {k: dict(paper=exp[k], recomputed=got[k], ok=exp[k] == got[k]) for k in exp}
out['all_ok'] = all(v['ok'] for v in out['check'].values())
for k, v in out['check'].items():
    print(f"{k:12s} paper {v['paper']}  recomputed {v['recomputed']}  {'OK' if v['ok'] else 'MISMATCH'}")
print('cache vs raw max |dF1|:', spot)
jdump(out, f'{ROOT}/talk_assets/data/s0_sanity.json')
print('wrote talk_assets/data/s0_sanity.json; all_ok =', out['all_ok'])
