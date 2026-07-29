#!/usr/bin/env python
"""REPRO-namespace builder for the fig:kchoice combined figure.

Emits new-backbone versions of the two input jsons the render script expects,
computed purely from repro-namespace sources. NEVER touches old-backbone caches.

Inputs (new backbone):
  results/critics_repro/detector_value_repro.json   -> targeted(narrow)/uniform(wide)
  results/critics_repro/retrain_budget_curve/*.npz  -> per-budget from-scratch retrain

Outputs (repro namespace):
  results/critics_repro/medic_k_crossover.json
  results/critics_repro/retrain_budget_curve.json

Schema mirrors results/critics/*.json so the (repro) render can consume it.
"""
import json, glob, os, re
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
REPRO = ROOT / 'results/critics_repro'

C = 180  # all-180 macro-F1 (per-class F1, 0 for absent classes)


def macro_f1(true, pred, n_classes=C):
    true = np.asarray(true); pred = np.asarray(pred)
    f1s = []
    for c in range(n_classes):
        tp = np.count_nonzero((pred == c) & (true == c))
        fp = np.count_nonzero((pred == c) & (true != c))
        fn = np.count_nonzero((pred != c) & (true == c))
        if tp + fp + fn == 0:
            f1s.append(0.0)
            continue
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * p * r / (p + r) if (p + r) else 0.0)
    return float(np.mean(f1s))


# ---------------------------------------------------------------- K-crossover #
def build_kcrossover():
    dv = json.load(open(REPRO / 'detector_value_repro.json'))
    tgt = dv['targeted']   # narrow: K -> {fq_f1, labels_wk, labels_year}
    uni = dv['uniform']    # wide:   budget -> {fq_f1, labels_wk, labels_year}

    # narrow curve (native): sorted by K
    narrow_K = sorted(int(k) for k in tgt)
    narrow_x = [tgt[str(k)]['labels_wk'] for k in narrow_K]
    narrow_y = [tgt[str(k)]['fq_f1'] for k in narrow_K]

    # wide curve (native): sorted by per-week budget
    wide_B = sorted(int(b) for b in uni)
    wide_x = [uni[str(b)]['labels_wk'] for b in wide_B]
    wide_y = [uni[str(b)]['fq_f1'] for b in wide_B]

    out = {
        'regime': dv.get('regime', 'w16'),
        'reference_week': dv.get('reference_week', 16),
        'source': 'built by scripts/scratch/build_kchoice_repro_jsons.py from detector_value_repro.json',
        'note': ('narrow=targeted (MEDIC-narrow, RLLS prior), keyed by K on its own '
                 'labels_wk axis; wide=uniform (MEDIC-wide, flat budget). Each curve '
                 'keeps its native labels_wk x-values (targeted and uniform do NOT '
                 'share a budget per K, unlike the old-backbone json).'),
        'narrow': {'K': narrow_K, 'labels_wk': narrow_x, 'fq_f1': narrow_y},
        'wide': {'budget': wide_B, 'labels_wk': wide_x, 'fq_f1': wide_y},
    }
    p = REPRO / 'medic_k_crossover.json'
    json.dump(out, open(p, 'w'), indent=2)
    print('->', os.path.relpath(p, ROOT))
    return out


# ------------------------------------------------------------- retrain curve #
def build_retrain():
    files = sorted(glob.glob(str(REPRO / 'retrain_budget_curve' / 'WEEK-*_N*.npz')))
    # group by budget N
    per = {}  # N -> {week -> {macro_f1, total_train_rows}}
    pat = re.compile(r'WEEK-(\d+)_N(\d+)\.npz$')
    for f in files:
        m = pat.search(os.path.basename(f))
        wk, N = int(m.group(1)), int(m.group(2))
        d = np.load(f)
        f1 = macro_f1(d['true_labels'], d['pred_labels'])
        rows = int(d['total_train_rows']) if 'total_train_rows' in d else None
        per.setdefault(N, {})[wk] = {'macro_f1': f1, 'total_train_rows': rows}

    per_budget = {}
    for N in sorted(per):
        wks = sorted(per[N])
        f1s = [per[N][w]['macro_f1'] for w in wks]
        rows = [per[N][w]['total_train_rows'] for w in wks]
        per_budget[str(N)] = {
            'budget_per_app': N,
            'fq_macro_f1': float(np.mean(f1s)),
            'mean_train_rows_per_event': float(np.mean(rows)),
            'weeks_have': wks,
            'per_week': {str(w): {'macro_f1': per[N][w]['macro_f1'],
                                  'total_train_rows': per[N][w]['total_train_rows']}
                         for w in wks},
        }

    # oracle = full-week retrain top-out. No repro oracle npz here; anchor to the
    # top budget's FQ (biggest N is the closest available proxy to full-data).
    top_N = max(per)
    oracle = per_budget[str(top_N)]['fq_macro_f1']

    all_weeks = sorted({w for N in per for w in per[N]})
    out = {
        'description': ('REPRO from-scratch retrain vs per-app label budget '
                        '(diagonal train-w/eval-w), new multimodal backbone.'),
        'scoring': 'all-180 macro-F1 (per-class F1 mean, 0 for absent); FQ = mean over eval weeks',
        'source': 'built by scripts/scratch/build_kchoice_repro_jsons.py from retrain_budget_curve/*.npz',
        'fq_weeks': all_weeks,
        'refs_subset': {'oracle': oracle,
                        'oracle_note': f'proxy = top budget N={top_N} FQ (no full-week repro npz)'},
        'per_budget': per_budget,
    }
    p = REPRO / 'retrain_budget_curve.json'
    json.dump(out, open(p, 'w'), indent=2)
    print('->', os.path.relpath(p, ROOT))
    return out


if __name__ == '__main__':
    kc = build_kcrossover()
    rc = build_retrain()
    print('\nnarrow (K, labels_wk, fq_f1):')
    for K, x, y in zip(kc['narrow']['K'], kc['narrow']['labels_wk'], kc['narrow']['fq_f1']):
        print(f'  K={K:>3}  {x:8.1f}/wk  {y:.4f}')
    print('wide (budget, labels_wk, fq_f1):')
    for b, x, y in zip(kc['wide']['budget'], kc['wide']['labels_wk'], kc['wide']['fq_f1']):
        print(f'  B={b:>4}  {x:8.1f}/wk  {y:.4f}')
    print('retrain (N, rows/wk, fq_f1):')
    for N in sorted(rc['per_budget'], key=int):
        e = rc['per_budget'][N]
        print(f"  N={int(N):>5}/app  {e['mean_train_rows_per_event']:9.0f}/wk  {e['fq_macro_f1']:.4f}")
    print('oracle:', rc['refs_subset']['oracle'])
