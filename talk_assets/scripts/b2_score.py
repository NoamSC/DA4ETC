#!/usr/bin/env python
"""Talk B2 scoring: weekly macro-F1 of QUIC test-time-adaptation runs on the paper's QUIC evaluation rows (repair-pool rows =
source_final embedding_indices of each week's test split, all 50 apps, absent app = 0; p14_quic_uda.py logic and row
alignment). Reports the mean over the first 4 forward weeks (before the 2025-W08 Google week) and over the last 12 weeks
(results/anatomy/quic/fq_weeks.json), each vs the static model on the same rows.
Runs scored: static; paper outputs (results/anatomy/quic/infer_tta_tent_bs64, infer_cotta, infer_dann); talk runs under
talk_assets/data/b2_runs/<name>/ (whatever exists): a_ = paper setting rerun, b_ = batch 256, c_ = B3 lr sweep (batch 64),
d_ = B3 DANN lambda sweep, e_ = AdaBN control at batch 64. 'oracle' = B3: per method, the grid point with the best last-12 macro-F1 (chosen on target labels),
grid = a_ (lr 1e-3) + c_ runs for TENT / CoTTA, d_ runs for DANN; only runs covering all 12 weeks.
Output: talk_assets/data/b2_score.json
Run (repo root): python talk_assets/scripts/b2_score.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
from b7_uda_quic import QD, RUN, forward_weeks, test_labels  # noqa: E402
from p14_quic_uda import align  # noqa: E402
from anat_common import counts_from_labels, f1_from_counts, jdump  # noqa: E402

TA = f'{ROOT}/talk_assets/data/b2_runs'
fw = forward_weeks()
first4 = fw[:4]
last12 = json.load(open(f'{QD}/fq_weeks.json'))
weeks = first4 + [w for w in last12 if w not in first4]
classes = json.load(open(f'{QD}/{RUN}/classes.json'))['classes']
c2i = {c: i for i, c in enumerate(classes)}
runs = {'static': None, 'paper TENT (bs64)': f'{QD}/infer_tta_tent_bs64', 'paper CoTTA (bs64)': f'{QD}/infer_cotta',
        'paper DANN (lambda 1)': f'{QD}/infer_dann', 'paper AdaBN (bs256)': f'{QD}/infer_tta_bnstats_bs256'}
if os.path.isdir(TA):
    for n in sorted(os.listdir(TA)):
        runs[n] = f'{TA}/{n}'
res = {n: {} for n in runs}
agree = {}
for w in weeks:
    z = np.load(f'{QD}/infer_{RUN}/{w}.npz')
    ei = z['embedding_indices']
    app = pd.Series(z['rowkey'][ei]).map(test_labels(w))
    k = app.isin(c2i).to_numpy()
    rows, rk, true = ei[k], z['rowkey'][ei][k], app[k].map(c2i).to_numpy().astype(np.int64)
    preds = {}
    for n, d in runs.items():
        if d is None:
            pred = z['pred'][rows].astype(np.int64)
        else:
            if not os.path.exists(f'{d}/{w}.npz'):
                continue
            pred = align(np.load(f'{d}/{w}.npz'), rows, rk)
            assert (pred >= 0).all(), (n, w, 'rows not covered')
        preds[n] = pred
        res[n][w] = float(f1_from_counts(counts_from_labels(true, pred, len(classes)))[0].mean())
    for n in preds:                                   # reruns of the paper setting: share of identical predictions
        if n.startswith('a_') or n == 'd_dann_lam1':
            ref = 'paper TENT (bs64)' if 'tent' in n else 'paper CoTTA (bs64)' if 'cotta' in n else 'paper DANN (lambda 1)'
            agree.setdefault(n, {})[w] = float((preds[n] == preds[ref]).mean())
out = dict(first4_weeks=first4, last12_weeks=last12, per_week=res, rerun_agreement=agree, summary={})
st = res['static']
for n, v in res.items():
    s = {}
    for tag, ws in (('first4', first4), ('last12', last12)):
        if all(w in v for w in ws):
            m = float(np.mean([v[w] for w in ws]))
            s[tag] = dict(macro_f1=m, minus_static=m - float(np.mean([st[w] for w in ws])))
    out['summary'][n] = s
    print(f"{n:28s}", '  '.join(f"{t}: {x['macro_f1']:.3f} ({x['minus_static']:+.3f})" for t, x in s.items()))
orc = {}
for m, grid in (('TENT', ('a_tent_bs64', 'c_tent_bs64_lr0.0001', 'c_tent_bs64_lr1e-05')),
                ('CoTTA', ('a_cotta_bs64', 'c_cotta_bs64_lr0.0001', 'c_cotta_bs64_lr1e-05')),
                ('DANN', ('d_dann_lam0.1', 'd_dann_lam0.3', 'd_dann_lam1'))):
    done = {g: out['summary'][g]['last12'] for g in grid if 'last12' in out['summary'].get(g, {})}
    if done:
        b = max(done, key=lambda g: done[g]['macro_f1'])
        orc[m] = dict(grid=done, missing=[g for g in grid if g not in done], best=b, **done[b])
        print(f"oracle {m}: best {b} last12 {done[b]['macro_f1']:.3f} ({done[b]['minus_static']:+.3f})",
              '' if len(done) == len(grid) else f'(missing {orc[m]["missing"]})')
out['oracle'] = orc
jdump(out, f'{ROOT}/talk_assets/data/b2_score.json')
