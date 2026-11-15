#!/usr/bin/env python
"""P23: LAME, SAR and SHOT (b12_robust_tta_quic.py) on CESNET-QUICEXT-25 next to the static model and the Sec. 6 methods (CPU).

Same rows, weeks and metric as p14 (repair-pool rows of each forward week, macro-F1 over all 50 apps, absent app = 0, last12 =
fq_weeks.json) and the same never-changed analysis as p15 (p15.main run read-only with the method list replaced and its output
captured instead of written; groups, Ntrue >= 30, app-cluster bootstrap, 'pool' and 'all' rows unchanged). Matched controls:
static (LAME: the frozen model it post-processes), AdaBN and TENT (SAR: same BN batch statistics, same parameters, batches and
order), shot_ctrl (SHOT: same optimizer, steps and train mode on labeled source rows). Seed replicates: SAR stream orders 42
(the b5 order) / 43 / 44, SHOT seeds 0 / 1 / 2. Existing Sec. 6 methods are copied from p14_quic_uda.json / p15 (not recomputed).
Per-app: FQ mean dF1 vs static of every never-changed app (pool rows, Ntrue >= 30 app-weeks).
Output: results/anatomy/paper/p23_quic_robust_tta.json. Run: python scripts/anatomy/p23_quic_robust_tta.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p15_quic_neverchanged as P15  # noqa: E402
from anat_common import ROOT, jdump  # noqa: E402
from b1_anatomy import counts, f1  # noqa: E402
from b7_uda_quic import QD, RUN, forward_weeks, test_labels  # noqa: E402
from p14_quic_uda import align  # noqa: E402

NEW = {'lame': 'infer_lame', 'sar': 'infer_sar', 'sar_o43': 'infer_sar_o43', 'sar_o44': 'infer_sar_o44',
       'shot_s0': 'infer_shot_s0', 'shot_s1': 'infer_shot_s1', 'shot_s2': 'infer_shot_s2'}
CTRL = {'adabn': 'infer_tta_bnstats_bs256', 'tent': 'infer_tta_tent_bs64', 'shot_ctrl_s0': 'infer_shot_ctrl_s0'}
SEEDS = {'sar': ['sar', 'sar_o43', 'sar_o44'], 'shot': ['shot_s0', 'shot_s1', 'shot_s2']}


def main():
    weeks = forward_weeks()
    fq = json.load(open(f'{QD}/fq_weeks.json'))
    classes = json.load(open(f'{QD}/{RUN}/classes.json'))['classes']
    c2i = {c: i for i, c in enumerate(classes)}
    C = len(classes)
    p15 = json.load(open(f'{ROOT}/results/anatomy/paper/p15_quic_neverchanged.json'))
    nc = [c2i[a] for a in p15['never_changed_apps']]
    meths = dict(NEW, **CTRL)
    pw = {m: {} for m in ['static'] + list(meths)}
    app = {m: {} for m in meths}                      # m -> week -> (dF1 per app, Ntrue)
    for w in weeks:
        z = np.load(f'{QD}/infer_{RUN}/{w}.npz')
        ei = z['embedding_indices']
        a = pd.Series(z['rowkey'][ei]).map(test_labels(w))
        k = a.isin(c2i).to_numpy()
        rows, rk, true = ei[k], z['rowkey'][ei][k], a[k].map(c2i).to_numpy().astype(np.int64)
        cs = counts(z['pred'][rows].astype(np.int64), true, C)
        pw['static'][w] = float(f1(cs).sum() / C)
        for m, d in meths.items():
            f = f'{QD}/{d}/{w}.npz'
            if not os.path.exists(f):
                continue
            y = np.load(f)
            assert list(y['classes']) == classes, (m, w)
            pred = align(y, rows, rk)
            assert (pred >= 0).all(), (m, w, 'coverage')
            cm = counts(pred, true, C)
            pw[m][w] = float(f1(cm).sum() / C)
            app[m][w] = (f1(cm) - f1(cs), cs[3])
    res = {}
    for m, p in pw.items():
        r = dict(per_week=p, n_weeks=len(p), last12_mean=float(np.mean([p[w] for w in fq])) if all(w in p for w in fq) else None,
                 year_mean=float(np.mean(list(p.values()))) if len(p) == len(weeks) else None)
        if m != 'static':
            r['last12_minus_static'] = r['last12_mean'] - res['static']['last12_mean'] if r['last12_mean'] is not None else None
            r['year_minus_static'] = r['year_mean'] - res['static']['year_mean'] if r['year_mean'] is not None else None
            per_app = {}
            for c in nc:
                v = [app[m][w][0][c] for w in fq if w in app[m] and app[m][w][1][c] >= 30]
                if v:
                    per_app[classes[c]] = dict(fq_mean_dF1=float(np.mean(v)), n_weeks=len(v))
            r['never_changed_per_app_fq'] = per_app
        res[m] = r
    seeds = {}
    for k, ms in SEEDS.items():
        v = [res[m]['last12_mean'] for m in ms if res[m]['last12_mean'] is not None]
        y = [res[m]['year_mean'] for m in ms if res[m]['year_mean'] is not None]
        seeds[k] = dict(runs=ms, n=len(v), last12_mean=float(np.mean(v)) if v else None, last12_sd=float(np.std(v, ddof=1)) if len(v) > 1 else None,
                        year_mean=float(np.mean(y)) if y else None, year_sd=float(np.std(y, ddof=1)) if len(y) > 1 else None)
    # never-changed group statistics: p15 unchanged, method list replaced, output captured
    cap = {}
    P15.METHODS = dict({'static': f'infer_{RUN}'}, **{m: d for m, d in meths.items() if m in NEW})
    P15.CONTROLS = {m: d for m, d in CTRL.items()}
    P15.jdump = lambda obj, path: cap.update(obj)
    P15.main()
    p14 = json.load(open(f'{ROOT}/results/anatomy/paper/p14_quic_uda.json'))
    existing = {m: dict(last12_mean=r['last12_mean'], year_mean=r['year_mean'], last12_minus_static=r['last12_minus_static'],
                        never_changed_fq=p15['rows']['pool'].get(m, {}).get('fq'))
                for m, r in list(p14['methods'].items()) + list(p14['controls'].items()) if m != 'static'}
    out = dict(protocol=__doc__.split('\n')[2:9], source_run=RUN, last12_weeks=fq, forward_weeks=weeks,
               methods=res, seeds=seeds, never_changed=dict(apps=p15['never_changed_apps'], rows=cap.get('rows')),
               existing_sec6=existing)
    jdump(out, f'{ROOT}/results/anatomy/paper/p23_quic_robust_tta.json')
    for m, r in res.items():
        print(f"{m:13s} weeks {r['n_weeks']:2d} last12 {r['last12_mean']} d {r.get('last12_minus_static')}", flush=True)
    print(json.dumps(seeds, indent=1))


if __name__ == '__main__':
    main()
