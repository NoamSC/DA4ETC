#!/usr/bin/env python
"""Score the SPARSE-CADENCE budget retrain (retrain_sparse_cadence.py): one
from-scratch model trained at the FQ-onset week, held FROZEN across the FQ. Same
p2 (per-class F1 over 180, on the week-16 vanilla subsample) as
score_retrain_budget_curve.py, so the weekly-diagonal and held-frozen curves
overlay. Prints FQ per budget = mean over eval weeks (degradation included).
RUN (CPU): python scripts/critics/score_retrain_sparse_cadence.py
"""
import argparse, json, os
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
VAN_DIR = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
DIR = ROOT / 'results/critics/retrain_sparse_cadence'
N = 180


def p2(true, pred):
    f1 = np.zeros(N)
    for cc in range(N):
        tm, pm = true == cc, pred == cc
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[cc] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def score(npz, w):
    if not npz.exists():
        return None
    d = np.load(npz); t, pr = d['true_labels'], d['pred_labels']
    v = np.load(VAN_DIR / f'WEEK-2022-{w:02d}.npz'); sub = v['embedding_indices']; tv = v['true_labels']
    if len(t) == len(tv) and np.array_equal(t, tv):
        t, pr = t[sub], pr[sub]
    return dict(macro_f1=p2(t, pr),
                rows=int(d['total_train_rows']) if 'total_train_rows' in d.files else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_week', type=int, default=41)
    ap.add_argument('--eval_weeks', default='41,44,47,50,52')
    ap.add_argument('--budgets', default='100,250,500,1000,2000')
    ap.add_argument('--out_json', default='results/critics/retrain_sparse_cadence.json')
    a = ap.parse_args()
    tw = a.train_week
    weeks = [int(x) for x in a.eval_weeks.split(',')]
    budgets = sorted(int(x) for x in a.budgets.split(','))

    # subset refs (same 5 weeks) from the canonical maintenance json
    mj = ROOT / 'results/critics/medic_fullrlls_maintenance_w16.json'
    refs = {}
    if mj.exists():
        pw = json.load(open(mj)).get('per_week', {})
        for key, arm in (('medic', 'medic_narrow'), ('flat', 'medic_wide'),
                         ('deployed', 'deployed'), ('retrain', 'oracle_weekly')):
            if key in pw:
                vals = [pw[key][str(w)] for w in weeks if str(w) in pw[key]]
                if len(vals) == len(weeks):
                    refs[arm] = float(np.mean(vals))

    per_budget = {}
    for Nb in budgets:
        wk = {w: score(DIR / f'EVAL-{w:02d}_N{Nb}_from{tw}.npz', w) for w in weeks}
        wk = {w: r for w, r in wk.items() if r is not None}
        have = sorted(wk)
        fq = float(np.mean([wk[w]['macro_f1'] for w in have])) if have else float('nan')
        rows = [wk[w]['rows'] for w in have if wk[w]['rows']]
        per_budget[Nb] = dict(fq_macro_f1=fq, rows_per_event=int(np.mean(rows)) if rows else Nb * N,
                              per_week={str(w): wk[w]['macro_f1'] for w in have},
                              complete=(len(have) == len(weeks)))
        print(f"[N={Nb:5d}/app] held-frozen FQ={fq:.4f} rows~{per_budget[Nb]['rows_per_event']} "
              f"weeks={have}" + ('' if per_budget[Nb]['complete'] else ' PARTIAL'), flush=True)

    out = dict(description='Sparse-cadence retrain: one from-scratch budget model '
               'trained at FQ-onset week %d, held frozen across the FQ (degradation '
               'included). p2 on wk16 vanilla subsample.' % tw,
               train_week=tw, eval_weeks=weeks, refs_subset=refs,
               per_budget={str(k): v for k, v in per_budget.items()})
    outp = ROOT / a.out_json
    json.dump(out, open(outp, 'w'), indent=2)
    print(f"[json] -> {outp}")
    print(f"refs(subset): {refs}")


if __name__ == '__main__':
    main()
