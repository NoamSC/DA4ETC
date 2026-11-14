#!/usr/bin/env python
"""P14: QUIC maintenance-figure numbers for the static model and every label-free method of the TLS figure (CPU).

Rows (A5b protocol on QUIC): each forward week's repair-pool rows = the source inference's embedding_indices (results/anatomy/
quic/infer_<SRC_RUN>/<week>.npz, the 1/10 subsample of the test split) of the 50 apps; macro-F1 over all 50 apps (an absent app
scores 0). Method predictions are aligned by test.parquet position (key 'row') or else by ROWKEY. Static = SRC_RUN on the same
rows. last12 = mean over results/anatomy/quic/fq_weeks.json (only when all 12 weeks exist). 'controls' (not figure methods):
UniAlign without the alignment loss (b8 --alpha 0).
Output: results/anatomy/paper/p14_quic_uda.json
Run: python scripts/anatomy/p14_quic_uda.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from b7_uda_quic import ROOT, QD, RUN, forward_weeks, test_labels  # noqa: E402
from b1_anatomy import counts, f1  # noqa: E402

METHODS = {'static': f'infer_{RUN}', 'adabn': 'infer_tta_bnstats_bs256', 'tent': 'infer_tta_tent_bs64', 'cotta': 'infer_cotta',
           'selftrain': 'infer_selftrain', 'unialign': 'infer_unialign', 'droidevolver': 'infer_droidevolver',
           'proteus': 'infer_proteus', 'dann': 'infer_dann'}
CONTROLS = {'unialign_noalign': 'infer_unialign_noalign',   # not figure methods: matched controls (extra training without adaptation)
            'dann_l0': 'infer_dann_l0', 'dann_notarget': 'infer_dann_notarget', 'selftrain_ctrl': 'infer_selftrain_ctrl',
            'proteus_ctrl': 'infer_proteus_ctrl', 'droidevolver_pool0': 'infer_droidevolver_pool0'}


def align(y, rows, rk):
    """Method predictions on the eval rows (by test.parquet position 'row', else by ROWKEY); -1 = row not covered."""
    if 'row' in y.files:
        pred = pd.Series(y['pred'].astype(np.int64), index=y['row']).reindex(rows).to_numpy()
    else:
        s = pd.Series(y['pred'].astype(np.int64), index=y['rowkey'])
        pred = s[~s.index.duplicated()].reindex(rk).to_numpy()
    return np.where(np.isfinite(pred), pred, -1).astype(np.int64)


def main():
    weeks = forward_weeks()
    fq = json.load(open(f'{QD}/fq_weeks.json'))
    classes = json.load(open(f'{QD}/{RUN}/classes.json'))['classes']
    c2i = {c: i for i, c in enumerate(classes)}
    C = len(classes)
    allm = dict(METHODS, **CONTROLS)
    res = {m: dict(dir=f'results/anatomy/quic/{d}', per_week={}, coverage={}) for m, d in allm.items()}
    n_rows = {}
    for w in weeks:
        z = np.load(f'{QD}/infer_{RUN}/{w}.npz')
        ei = z['embedding_indices']
        app = pd.Series(z['rowkey'][ei]).map(test_labels(w))
        k = app.isin(c2i).to_numpy()
        rows, rk, true = ei[k], z['rowkey'][ei][k], app[k].map(c2i).to_numpy().astype(np.int64)
        n_rows[w] = int(len(rows))
        for m, d in allm.items():
            if m == 'static':
                pred = z['pred'][rows].astype(np.int64)
            else:
                f = f'{QD}/{d}/{w}.npz'
                if not os.path.exists(f):
                    continue
                y = np.load(f)
                assert list(y['classes']) == classes, (m, w)
                pred = align(y, rows, rk)
                cov = float((pred >= 0).mean())
                res[m]['coverage'][w] = cov
                if cov < 1:
                    print('WARNING', m, w, 'coverage', cov, flush=True)
            ok = pred >= 0                              # an uncovered row counts as wrong (no class predicted)
            c = counts(np.where(ok, pred, C), true, C + 1)[:, :C]
            res[m]['per_week'][w] = float(f1(c).sum() / C)
    for m, r in res.items():
        pw = r['per_week']
        r['n_weeks'] = len(pw)
        r['complete_year'] = len(pw) == len(weeks)
        r['last12_mean'] = float(np.mean([pw[w] for w in fq])) if all(w in pw for w in fq) else None
        r['year_mean'] = float(np.mean(list(pw.values()))) if r['complete_year'] else None
        r['min_coverage'] = min(r['coverage'].values()) if r['coverage'] else None
        st = res['static']
        r['last12_minus_static'] = r['last12_mean'] - st['last12_mean'] if r['last12_mean'] is not None else None
    out = dict(protocol='repair-pool rows (source embedding_indices, 50-app rows) of each forward week; macro-F1 over all 50 apps, '
                        'absent app = 0; last12 = fq_weeks.json', source_run=RUN, forward_weeks=weeks, last12_weeks=fq,
               eval_rows_per_week=n_rows, methods={m: res[m] for m in METHODS},
               controls={m: res[m] for m in CONTROLS})
    os.makedirs(f'{ROOT}/results/anatomy/paper', exist_ok=True)
    json.dump(out, open(f'{ROOT}/results/anatomy/paper/p14_quic_uda.json', 'w'), indent=1)
    for m, r in res.items():
        print(f"{m:13s} weeks {r['n_weeks']:2d} last12 {r['last12_mean'] if r['last12_mean'] is None else round(r['last12_mean'], 4)} "
              f"d_static {r['last12_minus_static'] if r['last12_minus_static'] is None else round(r['last12_minus_static'], 4)}")


if __name__ == '__main__':
    main()
