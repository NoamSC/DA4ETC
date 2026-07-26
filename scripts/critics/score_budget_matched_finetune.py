#!/usr/bin/env python
"""Score budget-matched full-net fine-tune npz using the EXACT p2()/frozen_curve
convention of scripts/analysis/medic_fullrlls_maintenance.py.

p2 = per-class F1 over 180 classes then mean, computed on the W16 vanilla
embedding subsample (embedding_indices) of each week. Final quarter = weeks>=41.

Writes results/critics/budget_matched_retrain_w16.json.
"""
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
VAN_DIR = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
N = 180
FQ_START = 41

# anchors (W16 FQ all-180 macro-F1)
DEPLOYED = 0.573
MEDIC_WIDE = 0.727
MEDIC_NARROW = 0.718
ORACLE = 0.806


def p2(true, pred):
    f1 = np.zeros(N)
    for cc in range(N):
        tm, pm = true == cc, pred == cc
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[cc] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def frozen_curve(dirname, weeks):
    out = {}
    for w in weeks:
        p = Path(dirname) / f'WEEK-2022-{w:02d}.npz'
        vp = VAN_DIR / f'WEEK-2022-{w:02d}.npz'
        if not p.exists() or not vp.exists():
            continue
        v = np.load(vp); sub = v['embedding_indices']; t_v = v['true_labels']
        d = np.load(p); t, pr = d['true_labels'], d['pred_labels']
        if len(t) == len(t_v) and np.array_equal(t, t_v):
            t, pr = t[sub], pr[sub]
        out[w] = p2(t, pr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(ROOT / 'results/critics/budget_matched_finetune'))
    ap.add_argument('--weeks', default='17-52')
    ap.add_argument('--out', default=str(ROOT / 'results/critics/budget_matched_retrain_w16.json'))
    args = ap.parse_args()

    a, b = args.weeks.split('-'); weeks = list(range(int(a), int(b) + 1))
    curve = frozen_curve(args.dir, weeks)
    per_week = {int(w): round(curve[w], 4) for w in sorted(curve)}
    fq_weeks = [w for w in curve if w >= FQ_START]
    fq = float(np.mean([curve[w] for w in fq_weeks])) if fq_weeks else None
    whole = float(np.mean([curve[w] for w in curve])) if curve else None

    res = {
        'method': 'budget_matched_full_net_finetune',
        'regime': 'W16',
        'metric': 'all-180 macro-F1 (p2, vanilla subsample)',
        'per_week': per_week,
        'final_quarter_start': FQ_START,
        'final_quarter_weeks': sorted(fq_weeks),
        'final_quarter_macro_f1': None if fq is None else round(fq, 4),
        'whole_macro_f1': None if whole is None else round(whole, 4),
        'n_weeks_scored': len(curve),
        'anchors': {
            'deployed': DEPLOYED, 'medic_wide': MEDIC_WIDE,
            'medic_narrow': MEDIC_NARROW, 'retrain_oracle': ORACLE,
        },
        'comparison': None if fq is None else {
            'vs_deployed': round(fq - DEPLOYED, 4),
            'vs_medic_wide': round(fq - MEDIC_WIDE, 4),
            'vs_oracle': round(fq - ORACLE, 4),
            'beats_medic_wide': bool(fq > MEDIC_WIDE),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == '__main__':
    main()
