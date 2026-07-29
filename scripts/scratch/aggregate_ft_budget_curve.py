#!/usr/bin/env python
"""
Aggregate the FULL-NETWORK FT budget x week cells into ONE curve json.
======================================================================
Merges results/critics_repro/ft_budget_curve/cell_N<N>_w<week>.json (written by
scripts/scratch/ft_budget_curve_cell.py) into
  results/critics_repro/ft_budget_curve_repro.json
with the SAME schema as results/critics_repro/retrain_budget_curve.json so the
fig can consume both identically:
  per_budget[str(N)] = { budget_per_app, fq_macro_f1 (mean over eval weeks),
                         mean_train_rows_per_event, weeks_have,
                         per_week[str(w)] = { macro_f1, total_train_rows } }

Sanity: prints a comparison line for the MEDIC-wide-spend region (~N=500-1000)
against the old single budget-matched FT point (~0.70).
"""
import glob
import json
import os
import re
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
REPRO = ROOT / 'results/critics_repro'
CELL_DIR = REPRO / 'ft_budget_curve'
OUT = REPRO / 'ft_budget_curve_repro.json'

pat = re.compile(r'cell_N(\d+)_w(\d+)\.json$')


def main():
    files = sorted(glob.glob(str(CELL_DIR / 'cell_N*_w*.json')))
    per = {}  # N -> {week -> {macro_f1, total_train_rows}}
    for f in files:
        m = pat.search(os.path.basename(f))
        if not m:
            continue
        N, wk = int(m.group(1)), int(m.group(2))
        d = json.load(open(f))
        per.setdefault(N, {})[wk] = {
            'macro_f1': float(d['macro_f1']),
            'total_train_rows': int(d['total_train_rows'])}

    if not per:
        raise SystemExit(f"no cells found under {CELL_DIR}")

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
            'per_week': {str(w): per[N][w] for w in wks},
        }

    all_weeks = sorted({w for N in per for w in per[N]})
    out = {
        'description': ('REPRO full-network fine-tune vs per-app label budget '
                        '(diagonal train-w/eval-w), new clip+mask multimodal '
                        'backbone, wk16 source. Comparable cell-for-cell to '
                        'retrain_budget_curve.json (same sampling/eval/scoring; '
                        'FT keeps source weights vs from-scratch reinit).'),
        'scoring': 'all-180 macro-F1 (per-class F1 mean, 0 for absent); FQ = mean over eval weeks',
        'source': 'built by scripts/scratch/aggregate_ft_budget_curve.py from ft_budget_curve/cell_*.json',
        'fq_weeks': all_weeks,
        'per_budget': per_budget,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix('.json.tmp')
    json.dump(out, open(tmp, 'w'), indent=2)
    tmp.replace(OUT)

    print(f"-> {os.path.relpath(OUT, ROOT)}")
    print("FT budget curve (N/app, rows/wk, FQ macro-F1, #weeks):")
    for N in sorted(per_budget, key=int):
        e = per_budget[N]
        print(f"  N={int(N):>5}/app  {e['mean_train_rows_per_event']:9.0f}/wk  "
              f"{e['fq_macro_f1']:.4f}  ({len(e['weeks_have'])}/5 wk)")

    # sanity vs old single budget-matched FT point (~0.70 at MEDIC-wide spend)
    old = REPRO / 'budget_matched_retrain_w16_repro.json'
    if old.exists():
        o = json.load(open(old))
        print(f"\n[sanity] old single budget-matched FT point (MEDIC-wide spend): "
              f"FQ={o.get('final_quarter'):.4f}")
        near = [n for n in (500, 1000) if str(n) in per_budget]
        for n in near:
            print(f"          new N={n}/app FT FQ={per_budget[str(n)]['fq_macro_f1']:.4f}")


if __name__ == '__main__':
    main()
