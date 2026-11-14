#!/usr/bin/env python
"""P15: never-changed apps on QUIC for every label-free method of the maintenance figure (CPU).

Same grouping and aggregation as p5_a1_paper.quic() (imported read-only, not edited): groups from the static model's fits on the
full-test-split panel (b1_anatomy.panel(SRC_RUN); a1_adaptation_damage.groups_from_fits on anat_common.gate_steps, THR 0.15):
never changed = eligible app with drop <= 0.15. dF1 = method minus static on the same rows per app-week, Ntrue >= 30
(a1.aggregate), app-cluster bootstrap 95% CI (1000 draws, default_rng(0) per method and period). FQ = last 12 used weeks.
Row sets: 'pool' = the repair-pool rows (p14 / A5b rows) for all methods (CoTTA and DroidEvolver++ exist only there);
'all' = every 50-app test row (p5 rows) for the methods that cover them (AdaBN / TENT here reproduce p5_a1_quic.json).
Controls (not figure methods): UniAlign without the alignment loss (b8 --alpha 0).
Output: results/anatomy/paper/p15_quic_neverchanged.json. Run: python scripts/anatomy/p15_quic_neverchanged.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from anat_common import ROOT, fit_all, gate_steps, jdump  # noqa: E402
import a1_adaptation_damage as A  # noqa: E402
import b1_anatomy as B  # noqa: E402
from b7_uda_quic import QD, RUN, test_labels  # noqa: E402
from p14_quic_uda import METHODS, CONTROLS, align  # noqa: E402

_groups = A.groups_from_fits
GROUPS = lambda fits, thr: _groups(gate_steps(fits), thr)   # noqa: E731  (p5's paper step rule)


def main():
    weeks, C, classes = B.panel(RUN)
    K = len(classes)
    A.NCLS = K
    idx = {w: i for i, w in enumerate(weeks)}
    src = B.Q.SRC_WEEK
    ref = np.where(C[idx[src]][3] > 0, B.f1(C[idx[src]]), np.nan)
    fwd = [w for w in weeks if w > src and w not in B.EXCL]
    F1 = np.stack([B.f1(C[idx[w]]) for w in fwd])
    N = np.stack([C[idx[w]][3] for w in fwd])
    g = GROUPS(fit_all(np.array([idx[w] for w in fwd], float), F1, N, ref), A.THR_MAIN)
    year, fq = {idx[w] for w in fwd}, {idx[w] for w in fwd[-12:]}
    stable = sorted(classes[c] for c, v in g.items() if v[0] == 'stable')
    c2i = {c: i for i, c in enumerate(classes)}
    meths = {m: d for m, d in METHODS.items() if m != 'static'}
    meths.update(CONTROLS)
    scnt = {'pool': {}, 'all': {idx[w]: C[idx[w]] for w in fwd}}
    mcnt = {s: {m: {} for m in meths} for s in ('pool', 'all')}
    for w in fwd:
        z = np.load(f'{QD}/infer_{RUN}/{w}.npz')
        ei = z['embedding_indices']
        app = pd.Series(z['rowkey'][ei]).map(test_labels(w))
        k = app.isin(c2i).to_numpy()
        rows, rk, true = ei[k], z['rowkey'][ei][k], app[k].map(c2i).to_numpy().astype(np.int64)
        scnt['pool'][idx[w]] = B.counts(z['pred'][rows].astype(np.int64), true, K)
        for m, d in meths.items():
            f = f'{QD}/{d}/{w}.npz'
            if not os.path.exists(f):
                continue
            y = np.load(f)
            assert list(y['classes']) == classes, (m, w)
            pred = align(y, rows, rk)
            mcnt['pool'][m][idx[w]] = B.counts(np.where(pred >= 0, pred, K), true, K + 1)[:, :K]
            if len(y['pred']) == C[idx[w]][3].sum():                     # covers every 50-app test row
                mcnt['all'][m][idx[w]] = B.counts(y['pred'].astype(np.int64), y['true'].astype(np.int64), K)
        print(w, flush=True)
    out = dict(source_run=RUN, groups={k: sum(v[0] == k for v in g.values()) for k in ('stable', 'jump', 'ramp')},
               never_changed_apps=stable, fq_weeks=fwd[-12:], rows={}, protocol=__doc__.split('\n')[2:8])
    for s in ('pool', 'all'):
        out['rows'][s] = {}
        for m in meths:
            mc = mcnt[s][m]
            if s == 'all' and len(mc) < len(fwd):
                continue
            if not mc:
                continue
            dl = A.method_deltas(scnt[s], mc, sorted(scnt[s]))
            r = dict(n_weeks=len(dl), missing=[w for w in fwd if idx[w] not in mc])
            for name, per in (('fq', fq), ('year', year)):
                agg = A.aggregate(dl, g, per, np.random.default_rng(0))
                st = agg.get('stable', {})
                r[name] = dict(d_macroF1=agg.get('d_macroF1'), never_changed_mean_dF1=st.get('mean_dF1'),
                               never_changed_ci95=st.get('ci95'), n_app_weeks=st.get('n_app_weeks'), n_apps=st.get('n_apps'),
                               frac_harmed=st.get('frac_harmed'), frac_helped=st.get('frac_helped'),
                               jump_post_mean_dF1=agg.get('jump_post', {}).get('mean_dF1'))
            out['rows'][s][m] = r
            f_ = r['fq']
            print(s, m, r['n_weeks'], 'FQ never-changed %+.3f %s' % (f_['never_changed_mean_dF1'],
                  [round(x, 3) for x in f_['never_changed_ci95']]), 'dmacro %+.3f' % f_['d_macroF1'], flush=True)
    jdump(out, f'{ROOT}/results/anatomy/paper/p15_quic_neverchanged.json')


if __name__ == '__main__':
    main()
