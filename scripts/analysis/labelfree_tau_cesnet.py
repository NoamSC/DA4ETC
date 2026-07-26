#!/usr/bin/env python
"""EXPERIMENT B helper: LABEL-FREE detection threshold (tau) on CESNET.

The MEDIC-narrow detector flags class c on forward week w when its RLLS-corrected
entropy residual R_rlls[w,c] exceeds a threshold. In the shipped pipeline that
threshold (thr_rlls) is calibrated to fire the same TOTAL count as the BBSE panel
whose operating point THR (=0.21595 for W16) was itself picked with hindsight on
the forward AUROC sweep.

On WF / the backbone-maintenance scripts we instead calibrate tau LABEL-FREE as
the REFERENCE-WEEK self-null:  tau = mean + 2*std  of the SAME residual statistic
computed on the reference week's own predictions (a null, since the reference
week is by construction un-drifted). This uses ONLY source-side / reference-week
information -- no forward-week labels. See attn_backbone_maintenance.py L234-236
and wf_flat_vs_targeted.py L275 for the identical recipe on other backbones.

This script computes that null for CESNET on the reference-week inference file,
for BOTH the RLLS residual (the statistic MEDIC-narrow actually thresholds) and
the BBSE residual (R_corr, the statistic the hindsight THR is nominally on), and
prints/dumps tau = mean + 2*std for each.

RUN (CPU-only):
  python scripts/analysis/labelfree_tau_cesnet.py --tag w16
OUT: results/critics/labelfree_tau_{tag}.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

from precision_isolation_ablation import (           # noqa: E402
    load_week, entropy_rows, build_reference, estimate_label_dist)
from isolation_estimator_variants import (           # noqa: E402
    build_estimators, corrected_residual)

REG = {
    'w16': dict(inf='results/inference_auditfix/week_16_vanilla_bs64', ref=16,
                out='figs/isolation_w16'),
    'w1':  dict(inf='results/inference_auditfix/week_1_vanilla_bs64', ref=1,
                out='figs/isolation'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', choices=['w16', 'w1'], default='w16')
    ap.add_argument('--z', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    cfg = REG[args.tag]

    ref_file = ROOT / cfg['inf'] / f"WEEK-2022-{cfg['ref']:02d}.npz"
    print(f'[ref] {ref_file}', flush=True)
    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(ref_file)
    nc = ref_soft.shape[1]

    print('[build_reference] ...', flush=True)
    ref = build_reference(ref_true, ref_pred, ref_soft, ref_emb, ref_eidx, nc)

    # ---- BBSE (R_corr) reference-week self-null -------------------------------
    H = entropy_rows(ref_soft)
    p_bbse, _ = estimate_label_dist(ref_pred, nc, ref['C_T_pinv'])
    r_bbse = corrected_residual(ref_pred, H, p_bbse, ref, nc)
    fb = r_bbse[np.isfinite(r_bbse)]
    tau_bbse = float(fb.mean() + args.z * fb.std())

    # ---- RLLS (R_rlls) reference-week self-null ------------------------------
    print('[estimators] fitting RLLS adapter on reference week ...', flush=True)
    estimators = build_estimators(ref_soft, ref_true, nc, args.seed)
    p_rlls = estimators['rlls'](ref_pred, ref_soft)
    r_rlls = corrected_residual(ref_pred, H, p_rlls, ref, nc)
    fr = r_rlls[np.isfinite(r_rlls)]
    tau_rlls = float(fr.mean() + args.z * fr.std())

    out = dict(
        tag=args.tag, reference_week=int(cfg['ref']), z=args.z,
        n_classes=int(nc),
        bbse_null=dict(mean=float(fb.mean()), std=float(fb.std()),
                       n_scorable=int(fb.size),
                       tau_labelfree=tau_bbse),
        rlls_null=dict(mean=float(fr.mean()), std=float(fr.std()),
                       n_scorable=int(fr.size),
                       tau_labelfree=tau_rlls),
        note=('reference-week self-null of the corrected entropy residual; '
              'tau = mean + z*std; source-side only (no forward-week labels). '
              'rlls_null.tau_labelfree is the label-free threshold to substitute '
              'for the MEDIC-narrow hindsight thr_rlls.'))
    outp = ROOT / f'results/critics/labelfree_tau_{args.tag}.json'
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, 'w'), indent=2)

    print(f'\n[BBSE null]  mean={fb.mean():.5f} std={fb.std():.5f} '
          f'-> tau_lf={tau_bbse:.5f}  (hindsight THR=0.21595 for w16)')
    print(f'[RLLS null]  mean={fr.mean():.5f} std={fr.std():.5f} '
          f'-> tau_lf={tau_rlls:.5f}')
    print(f'[json] -> {outp}')


if __name__ == '__main__':
    main()
