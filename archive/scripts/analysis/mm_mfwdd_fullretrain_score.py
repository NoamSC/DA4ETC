#!/usr/bin/env python
"""REAL MULTIMODAL MFWDD full-retrain row for tab:maint (replaces the fake,
w42-aging-interpolated Row 2 in compute_empty_maint_cells.py).

Detector fires at weeks [17, 19, 24, 27, 29] (17 = deploy). Held forward with the
REAL per-week full-retrain models (exps/cesnet_multimodal_each_week_train_v01):
  model@17 -> 17,18 ; model@19 -> 19..23 ; model@24 -> 24..26 ;
  model@27 -> 27,28 ; model@29 -> 29..52.
The fire week itself uses the weekly-retrain diagonal npz; forward-held weeks use
the mm_mfwdd_chain_m{M} npzs produced by run_mm_mfwdd_chain.py.

Scoring mirrors compute_empty_maint_cells.py EXACTLY (protocol parity with the
FS-Net column and the rest of tab:maint):
  - P2 = all-180 macro-F1 on the 10% embedding subsample; predictions aligned to
    the vanilla npz embedding_indices (VAN_DIR week_16_vanilla_bs64).
  - whole = mean over weeks 17-52 ; FQ = mean over weeks 41-52.
  - MM anchors: static FQ=0.573, weekly-retrain FQ=0.806 ; gap = (fq-static)/(retrain-static).
  - per-week resample bootstrap std (B=1000) over pooled per-week (true,pred) rows.

OUT: results/critics_repro/multimodal_mfwdd_fullretrain_row.json
"""
import sys
import json
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import compute_empty_maint_cells as ce   # p2, sub_info, VAN_DIR conventions

N = ce.N
WEEKS = ce.WEEKS                # 17..52
FQ_WEEKS = [w for w in WEEKS if w >= 41]
MM_STATIC_FQ = ce.MM_STATIC_FQ  # 0.573
MM_RETRAIN_FQ = ce.MM_RETRAIN_FQ  # 0.806

DIAG = ROOT / 'results/inference/weekly_retrain_diagonal'
FIRES = [17, 19, 24, 27, 29]


def chain_dir(m):
    return ROOT / f'results/inference/mm_mfwdd_chain_m{m}'


def npz_for(w):
    """Held-forward model for week w: fire week itself -> diagonal, else chain."""
    m = max(f for f in FIRES if f <= w)
    if w == m:
        return DIAG / f'WEEK-2022-{w:02d}.npz'
    return chain_dir(m) / f'WEEK-2022-{w:02d}.npz'


def week_true_pred(w):
    """(true_sub, pred_sub) on the 10% embedding subsample, aligned to vanilla npz.
    Mirrors ce.week_true_pred / ce.curve_dir alignment."""
    p = npz_for(w)
    if not p.exists():
        return None
    d = np.load(p)
    t_v, sub = ce.sub_info(w)          # vanilla true_labels + embedding_indices
    t, pr = d['true_labels'], d['pred_labels']
    if len(t) == len(t_v) and np.array_equal(t, t_v):
        return t[sub], pr[sub]
    if len(t) == len(sub):
        return t, pr
    return t, pr


def main():
    per = {}
    week_arrays = {}
    for w in WEEKS:
        tp = week_true_pred(w)
        if tp is None:
            continue
        per[w] = ce.p2(tp[0], tp[1])
        week_arrays[w] = tp
    miss = [w for w in WEEKS if w not in per]

    ws = [w for w in WEEKS if w in per]
    fw = [w for w in FQ_WEEKS if w in per]
    whole = float(np.mean([per[w] for w in ws]))
    fq = float(np.mean([per[w] for w in fw]))

    whole_std = ce.bootstrap_curve(week_arrays, ws, B=1000, seed=0)
    fq_std = ce.bootstrap_curve(week_arrays, fw, B=1000, seed=1)

    gap = ce.gap_closed(fq, MM_STATIC_FQ, MM_RETRAIN_FQ)
    # gap vs weekly retrain: 1 - gap-to-close-remaining is implicit; report both anchors.

    out = dict(
        backbone='multimodal',
        detector='MFWDD full-retrain held-forward (REAL per-week models)',
        fire_weeks=FIRES,
        anchors=dict(static_fq=MM_STATIC_FQ, retrain_fq=MM_RETRAIN_FQ),
        whole=whole, whole_std=whole_std,
        fq=fq, fq_std=fq_std,
        gap_closed_fq=gap,
        n_present=len(ws), missing=miss,
        per_week={str(w): per[w] for w in ws},
        note=('P2 all-180 macro-F1 on 10% embedding subsample; whole=17-52, FQ=41-52; '
              'MM anchors static 0.573 / retrain 0.806; fire week -> diagonal npz, '
              'forward-held weeks -> mm_mfwdd_chain_m{M} real retrained models.'),
    )
    outp = ROOT / 'results/critics_repro/multimodal_mfwdd_fullretrain_row.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)
    print(f"present {len(ws)}/{len(WEEKS)}  missing {miss}")
    print(f"MM MFWDD full-retrain (REAL): whole {whole:.3f}+-{whole_std:.3f}  "
          f"FQ {fq:.3f}+-{fq_std:.3f}  gap {gap*100:+.0f}%")
    print(f"WROTE {outp}")


if __name__ == '__main__':
    main()
