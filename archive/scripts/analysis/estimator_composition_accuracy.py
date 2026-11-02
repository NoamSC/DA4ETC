#!/usr/bin/env python
"""
Composition-estimation accuracy: BBSE vs RLLS vs the TRUE current-week prior.

For each forward week (17-52) w.r.t. the Week-16 source (Multimodal_CESNET,
cesnet_mm_repro_w16_vanilla), estimate the current-week class marginal P(Y)
with BBSE (hard-prediction, truncated pinv -- the paper's estimator) and with
RLLS (abstention RLLSImbalanceAdapter, same fit protocol as
isolation_estimator_variants.py), then compare each to the empirical (true)
label distribution of the week.  Reports mean total-variation and L1 error and
the BBSE-vs-RLLS improvement.

Multimodal only (never FS-Net).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'scripts/analysis')

from precision_isolation_ablation import (
    load_week, build_reference, estimate_label_dist)

INFERENCE_DIR = 'results/inference/cesnet_mm_repro_w16_vanilla'
REF_WEEK = 16
FORWARD_LO, FORWARD_HI = 17, 52
SEED = 42
N_VALID_FIT = 100_000
SOFT_CLIP = 1e-7
OUT = 'results/critics_repro/estimator_composition_accuracy_repro.json'


def build_rlls_fn(ref_soft, ref_true, num_classes, seed):
    """RLLS estimator matching isolation_estimator_variants.build_estimators."""
    from abstention.label_shift import RLLSImbalanceAdapter
    rng = np.random.default_rng(seed)
    n = min(N_VALID_FIT, len(ref_true))
    sub = rng.choice(len(ref_true), size=n, replace=False)
    v_soft = np.clip(ref_soft[sub].astype(np.float64), SOFT_CLIP, 1.0)
    v_soft /= v_soft.sum(axis=1, keepdims=True)
    v_1hot = np.eye(num_classes, dtype=np.float64)[ref_true[sub]]
    p_src = v_1hot.mean(axis=0)
    adapter = RLLSImbalanceAdapter()

    def fn(soft):
        t = np.clip(soft.astype(np.float64), SOFT_CLIP, 1.0)
        t /= t.sum(axis=1, keepdims=True)
        f = adapter(valid_labels=v_1hot,
                    tofit_initial_posterior_probs=t,
                    valid_posterior_probs=v_soft)
        w = np.array(f.multipliers, dtype=np.float64).ravel()
        p = np.clip(w * p_src, 0, None)
        s = p.sum()
        if not np.isfinite(s) or s <= 0:
            return np.full(num_classes, 1.0 / num_classes)
        return p / s
    return fn


def tv(a, b):
    return 0.5 * float(np.abs(a - b).sum())


def l1(a, b):
    return float(np.abs(a - b).sum())


def main():
    inf = Path(INFERENCE_DIR)
    files = sorted(inf.glob('WEEK-2022-*.npz'),
                   key=lambda p: int(re.search(r'(\d+)$', p.stem).group(1)))
    wn_of = lambda p: int(re.search(r'(\d+)$', p.stem).group(1))
    file_of = {wn_of(p): p for p in files}

    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(file_of[REF_WEEK])
    num_classes = ref_soft.shape[1]
    print(f"Reference week {REF_WEEK}: {len(ref_true)} rows, {num_classes} classes")
    ref = build_reference(ref_true, ref_pred, ref_soft, ref_emb, ref_eidx,
                          num_classes)
    C_T_pinv = ref['C_T_pinv']
    print("Fitting RLLS adapter on reference subsample ...")
    rlls_fn = build_rlls_fn(ref_soft, ref_true, num_classes, SEED)

    weeks = [w for w in range(FORWARD_LO, FORWARD_HI + 1) if w in file_of]
    per_week = []
    tv_bbse, tv_rlls, l1_bbse, l1_rlls = [], [], [], []
    for w in weeks:
        true, pred, soft, _, _ = load_week(file_of[w])
        p_true = np.bincount(true, minlength=num_classes).astype(float)
        p_true /= p_true.sum()
        p_bbse, _ = estimate_label_dist(pred, num_classes, C_T_pinv)
        p_rlls = rlls_fn(soft)
        row = dict(week=w,
                   tv_bbse=tv(p_bbse, p_true), tv_rlls=tv(p_rlls, p_true),
                   l1_bbse=l1(p_bbse, p_true), l1_rlls=l1(p_rlls, p_true))
        per_week.append(row)
        tv_bbse.append(row['tv_bbse']); tv_rlls.append(row['tv_rlls'])
        l1_bbse.append(row['l1_bbse']); l1_rlls.append(row['l1_rlls'])
        print(f"  week {w:2d}: TV bbse={row['tv_bbse']:.4f} rlls={row['tv_rlls']:.4f}"
              f" | L1 bbse={row['l1_bbse']:.4f} rlls={row['l1_rlls']:.4f}")

    tv_bbse = np.array(tv_bbse); tv_rlls = np.array(tv_rlls)
    l1_bbse = np.array(l1_bbse); l1_rlls = np.array(l1_rlls)
    mtv_b, mtv_r = tv_bbse.mean(), tv_rlls.mean()
    ml1_b, ml1_r = l1_bbse.mean(), l1_rlls.mean()

    summary = dict(
        config=dict(inference_dir=INFERENCE_DIR, reference_week=REF_WEEK,
                    forward_weeks=[FORWARD_LO, FORWARD_HI], n_weeks=len(weeks),
                    num_classes=num_classes, seed=SEED, backbone='Multimodal_CESNET',
                    metric='error to true empirical current-week prior'),
        mean_tv=dict(bbse=float(mtv_b), rlls=float(mtv_r)),
        mean_l1=dict(bbse=float(ml1_b), rlls=float(ml1_r)),
        bbse_better_weeks=dict(
            tv=int((tv_bbse < tv_rlls).sum()),
            l1=int((l1_bbse < l1_rlls).sum()), total=len(weeks)),
        improvement=dict(
            tv_abs_reduction=float(mtv_r - mtv_b),
            tv_rel_reduction=float((mtv_r - mtv_b) / mtv_r),
            l1_abs_reduction=float(ml1_r - ml1_b),
            l1_rel_reduction=float((ml1_r - ml1_b) / ml1_r)),
        per_week=per_week)

    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY (weeks {}-{}, {} weeks) ===".format(
        FORWARD_LO, FORWARD_HI, len(weeks)))
    print(f"mean TV : bbse={mtv_b:.4f}  rlls={mtv_r:.4f}  "
          f"abs red={mtv_r-mtv_b:.4f}  rel red={(mtv_r-mtv_b)/mtv_r*100:.1f}%")
    print(f"mean L1 : bbse={ml1_b:.4f}  rlls={ml1_r:.4f}  "
          f"abs red={ml1_r-ml1_b:.4f}  rel red={(ml1_r-ml1_b)/ml1_r*100:.1f}%")
    print(f"BBSE better (TV): {(tv_bbse<tv_rlls).sum()}/{len(weeks)} weeks")
    print(f"Wrote {OUT}")


if __name__ == '__main__':
    main()
