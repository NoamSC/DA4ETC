#!/usr/bin/env python
"""Label-free detection threshold for the lab-labels study, on the NEW backbone.

Same recipe as scripts/analysis/labelfree_tau_cesnet.py (reference-week self-null of
the corrected entropy residual, tau = mean + z*std, source-side only), but pointed at
the new multimodal backbone's week-16 inference. Also recomputes the old-backbone
value (expected 0.018398 for R_rlls) as a reproduction check.

OUT: results/critics_repro/lab_labels/labelfree_tau_w16_repro.json
RUN (CPU): python scripts/analysis/lab_labels_tau.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

import numpy as np                                   # noqa: E402
from precision_isolation_ablation import (           # noqa: E402
    load_week, entropy_rows, build_reference, estimate_label_dist)
from isolation_estimator_variants import (           # noqa: E402
    build_estimators, corrected_residual)

INF = {'new_backbone': 'results/inference/cesnet_mm_repro_w16_vanilla',
       'old_backbone': 'results/inference_auditfix/week_16_vanilla_bs64'}
Z = 2.0
SEED = 42


def self_null(inf_dir):
    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(
        ROOT / inf_dir / 'WEEK-2022-16.npz')
    nc = ref_soft.shape[1]
    ref = build_reference(ref_true, ref_pred, ref_soft, ref_emb, ref_eidx, nc)
    H = entropy_rows(ref_soft)
    p_bbse, _ = estimate_label_dist(ref_pred, nc, ref['C_T_pinv'])
    fb = corrected_residual(ref_pred, H, p_bbse, ref, nc)
    fb = fb[np.isfinite(fb)]
    est = build_estimators(ref_soft, ref_true, nc, SEED)
    fr = corrected_residual(ref_pred, H, est['rlls'](ref_pred, ref_soft), ref, nc)
    fr = fr[np.isfinite(fr)]
    return dict(
        inf_dir=inf_dir,
        bbse_null=dict(mean=float(fb.mean()), std=float(fb.std()), n=int(fb.size),
                       tau_labelfree=float(fb.mean() + Z * fb.std())),
        rlls_null=dict(mean=float(fr.mean()), std=float(fr.std()), n=int(fr.size),
                       tau_labelfree=float(fr.mean() + Z * fr.std())))


def main():
    out = {'z': Z, 'seed': SEED, 'reference_week': 16,
           'note': 'reference-week self-null; tau = mean + z*std; no forward-week labels'}
    for k, d in INF.items():
        out[k] = self_null(d)
        print(k, 'R_rlls tau =', round(out[k]['rlls_null']['tau_labelfree'], 6),
              '| R_corr tau =', round(out[k]['bbse_null']['tau_labelfree'], 6), flush=True)
    op = ROOT / 'results/critics_repro/lab_labels/labelfree_tau_w16_repro.json'
    op.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(op, 'w'), indent=2)
    print('wrote', op)


if __name__ == '__main__':
    main()
