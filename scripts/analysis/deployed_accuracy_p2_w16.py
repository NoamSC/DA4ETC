#!/usr/bin/env python
"""DEPLOYED (do-nothing / frozen, NO repair) per-week micro-ACCURACY and macro-F1
on the EXACT deployed P2 eval used by medic_fullrlls_maintenance.py (W16 source).

The deployed arm there is frozen_curve(van_dir, weeks, van_dir): for each week load
the vanilla cached npz, take the 10% seed=42 subsample rows (embedding_indices),
and score the RAW frozen pred_labels vs true_labels. macro-F1 = p2(); we ALSO
compute accuracy = mean(pred==true) on the identical subsample.

VERIFY: deployed macro-F1 whole/FQ must reproduce the maintenance artifact's
summary['deployed'] (~0.6449 / ~0.5727) within 2e-3.

OUT: results/critics/deployed_accuracy_p2_w16.json
"""
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts/analysis'))

VAN_DIR = 'results/inference_auditfix/week_16_vanilla_bs64'
REF = 16
FQ = 41
N = 180
WEEKS = list(range(17, 53))

ANCHOR_WHOLE = 0.6448615467961678
ANCHOR_FQ = 0.5726963249951792
TOL = 2e-3


def p2(true, pred):
    f1 = np.zeros(N)
    for cc in range(N):
        tm, pm = true == cc, pred == cc
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[cc] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def main():
    macro, acc, nev = {}, {}, {}
    for w in WEEKS:
        vp = ROOT / VAN_DIR / f'WEEK-2022-{w:02d}.npz'
        if not vp.exists():
            continue
        v = np.load(vp)
        sub = v['embedding_indices']
        t = v['true_labels'][sub]
        pr = v['pred_labels'][sub]
        macro[w] = p2(t, pr)
        acc[w] = float(np.mean(pr == t))
        nev[w] = int(len(t))

    def wmean(d):
        return float(np.mean([d[w] for w in WEEKS if w in d]))

    def fqmean(d):
        return float(np.mean([d[w] for w in WEEKS if w >= FQ and w in d]))

    mf1_whole, mf1_fq = wmean(macro), fqmean(macro)
    acc_whole, acc_fq = wmean(acc), fqmean(acc)

    match_whole = abs(mf1_whole - ANCHOR_WHOLE) <= TOL
    match_fq = abs(mf1_fq - ANCHOR_FQ) <= TOL
    matched = bool(match_whole and match_fq)

    out = dict(
        tag='w16', reference_week=REF, arm='deployed_frozen_no_repair',
        weeks=WEEKS, fq_start=FQ,
        protocol='deployed arm of medic_fullrlls_maintenance W16 (frozen argmax '
                 'pred_labels on the 10% seed=42 embedding_indices subsample; '
                 'identical P2 eval set as MEDIC-narrow, no eval-mask exclusion '
                 'since nothing is bought)',
        per_week_macro_f1={str(w): macro[w] for w in WEEKS if w in macro},
        per_week_accuracy={str(w): acc[w] for w in WEEKS if w in acc},
        per_week_n_eval={str(w): nev[w] for w in WEEKS if w in nev},
        macro_f1_anchor=dict(whole=ANCHOR_WHOLE, final_quarter=ANCHOR_FQ, tol=TOL,
                             matched=matched),
        summary=dict(
            accuracy=dict(whole=acc_whole, final_quarter=acc_fq),
            macro_f1=dict(whole=mf1_whole, final_quarter=mf1_fq),
        ),
    )
    outp = ROOT / 'results/critics/deployed_accuracy_p2_w16.json'
    json.dump(out, open(outp, 'w'), indent=2)

    print('==== DEPLOYED (frozen, no repair) W16 ====')
    print(f'  accuracy  whole {acc_whole:.4f}  FQ {acc_fq:.4f}')
    print(f'  macro-F1  whole {mf1_whole:.4f}  FQ {mf1_fq:.4f}')
    print(f'  anchor    whole {ANCHOR_WHOLE:.4f}  FQ {ANCHOR_FQ:.4f}')
    print(f'  MATCHED (tol {TOL}): {matched}  (whole {match_whole}, FQ {match_fq})')
    print(f'[json] -> {outp}')


if __name__ == '__main__':
    main()
