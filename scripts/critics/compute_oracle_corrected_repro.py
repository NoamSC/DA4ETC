#!/usr/bin/env python
"""Recompute the corrected weekly-retrain ORACLE ceiling after the 44-52 fix.

The weekly-retrain oracle = each week-i model evaluated on week i's own test
split (the diagonal). Weeks 44-52 were previously undertrained (epoch 6-69), so
the final-quarter oracle macro-F1 was deflated to ~0.840, inflating every
gap-closed number. After retraining those 9 weeks to 100 epochs and re-running
diagonal inference, this recomputes:

  - per-week diagonal macro-F1 (weeks 17..52)
  - corrected oracle whole-year FQ  = mean over weeks 41..52   (paper FQ window)
  - corrected oracle whole-year mean = mean over weeks 17..52
  - corrected gap-closed for MEDIC-narrow (FQ 0.773) and MEDIC-wide (FQ 0.783)
    against static baseline FQ 0.625:  gap = (medic - 0.625) / (oracle - 0.625)

macro-F1 over 180 classes matches oracle_ceiling_dar.py exactly (present or not,
per-class F1 with 0 when a class has no support/prediction, mean over all N).

Output: results/critics_repro/oracle_corrected_repro.json
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
DIAG = ROOT / 'results/inference_repro/weekly_retrain_diagonal'
OUT = ROOT / 'results/critics_repro/oracle_corrected_repro.json'

N = 180
FQ_WEEKS = list(range(41, 53))     # paper final-quarter window = weeks 41-52
YEAR_WEEKS = list(range(17, 53))   # whole-year window = weeks 17-52
STATIC_FQ = 0.625
MEDIC_NARROW_FQ = 0.773
MEDIC_WIDE_FQ = 0.783


def macro_f1(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def week_f1(w):
    npz = DIAG / f'WEEK-2022-{w:02d}.npz'
    if not npz.exists():
        return None
    d = np.load(npz)
    return macro_f1(d['true_labels'], d['pred_labels'])


def main():
    per_week = {}
    for w in range(17, 53):
        f1 = week_f1(w)
        if f1 is not None:
            per_week[w] = f1
        print(f'  week {w:02d}: '
              f'{("%.4f" % f1) if f1 is not None else "MISSING"}', flush=True)

    def mean_over(weeks):
        vals = [per_week[w] for w in weeks if w in per_week]
        return float(np.mean(vals)) if vals else None

    oracle_fq = mean_over(FQ_WEEKS)
    oracle_year = mean_over(YEAR_WEEKS)

    def gap(medic_fq):
        if oracle_fq is None or oracle_fq <= STATIC_FQ:
            return None
        return (medic_fq - STATIC_FQ) / (oracle_fq - STATIC_FQ)

    out = {
        'description': 'Corrected weekly-retrain oracle ceiling after 44-52 '
                       'retrain to 100 epochs + diagonal re-inference.',
        'macro_f1_convention': 'per-class F1 over 180 classes (0 if no support), '
                               'mean; matches oracle_ceiling_dar.py',
        'fq_window_weeks': [FQ_WEEKS[0], FQ_WEEKS[-1]],
        'year_window_weeks': [YEAR_WEEKS[0], YEAR_WEEKS[-1]],
        'static_baseline_fq': STATIC_FQ,
        'per_week_diagonal_macro_f1': {str(w): per_week[w]
                                       for w in sorted(per_week)},
        'oracle_fq_macro_f1': oracle_fq,
        'oracle_year_macro_f1': oracle_year,
        'medic_narrow_fq': MEDIC_NARROW_FQ,
        'medic_wide_fq': MEDIC_WIDE_FQ,
        'gap_closed_narrow': gap(MEDIC_NARROW_FQ),
        'gap_closed_wide': gap(MEDIC_WIDE_FQ),
        'weeks_present': sorted(per_week),
        'weeks_missing_fq': [w for w in FQ_WEEKS if w not in per_week],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent=2)
    print('\n=== corrected oracle ===', flush=True)
    print(f'  oracle FQ (41-52)   = {oracle_fq}', flush=True)
    print(f'  oracle year (17-52) = {oracle_year}', flush=True)
    print(f'  gap-closed narrow   = {out["gap_closed_narrow"]}', flush=True)
    print(f'  gap-closed wide     = {out["gap_closed_wide"]}', flush=True)
    print(f'  wrote {OUT}', flush=True)


if __name__ == '__main__':
    main()
