#!/usr/bin/env python
"""
Natural-drift detection AUROC on the NEW multimodal CESNET backbone
(clip+mask + cosine LR, week-16 source), for the five detectors quoted in
the paper Results (Sec. V-C):

    entropy            : raw Shannon prediction entropy      (region residual)
    msp                : best open-set score = -max softmax probability (MSP)
    corrected_residual : our BBSE-corrected entropy residual (RLLS/BBSE family)
    transcend          : Transcend-style conformal credibility (NCM = -max sm)
    atc                : ATC average-threshold-confidence (label-free acc est.)

Protocol is the canonical per-application-week region-residual + AUROC grid used
by scripts/analysis/{precision_isolation_ablation, osr_extra_logit,
gap_scan_baselines}.py (producers of results/critics/osr_conformal.json +
atc_monitoring.json, and the paper's BBSE-residual 0.878 number). The corrected /
naive entropy residuals are computed with the VERBATIM canonical machinery
(build_reference + score_arrays), so only the backbone (inference dir) changes.

Ground truth per (week, class): degraded iff true per-class F1 dropped
>DELTA_DEG(0.15) below the ref-week F1; healthy iff drop<=EPS_HEALTHY(0.05);
present iff Ntrue>=N_MIN(30) and f1_ref finite & >0. Ref week 16, forward 17-52.
AUROC (degraded vs healthy) over all valid (week,class) cells, per detector.

Inputs: results/inference/cesnet_mm_repro_w16_vanilla/WEEK-2022-{16..52}.npz
Output: results/critics_repro/natural_drift_auroc_repro.json
CPU-only. Run from repo root.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

from scripts.analysis.precision_isolation_ablation import (  # noqa: E402
    DELTA_DEG, EPS_HEALTHY, N_MIN, N_MIN_EMB, N_MIN_REGION,
    build_reference, estimate_label_dist, load_week, per_class_f1, entropy_rows,
)

REF_WEEK = 16
INF_DIR = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'
OUT = ROOT / 'results/critics_repro/natural_drift_auroc_repro.json'


def region_means(scores, pred, num_classes):
    out = np.full(num_classes, np.nan)
    for c in range(num_classes):
        m = pred == c
        if int(m.sum()) >= N_MIN_EMB:
            out[c] = float(scores[m].mean())
    return out


def conf_pvalues(test_ncm, test_pred, cal_sorted, num_classes):
    """Transcend region-conditional credibility; OOD score = 1 - p."""
    p = np.full(test_ncm.shape[0], np.nan)
    for c in range(num_classes):
        m = test_pred == c
        if not m.any() or c not in cal_sorted:
            continue
        cal = cal_sorted[c]
        ge = cal.size - np.searchsorted(cal, test_ncm[m], side='left')
        p[m] = (1.0 + ge) / (1.0 + cal.size)
    return p


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(INF_DIR.glob('WEEK-2022-*.npz'),
                   key=lambda p: int(re.search(r'(\d+)$', p.stem).group(1)))
    wn_of = lambda p: int(re.search(r'(\d+)$', p.stem).group(1))
    ref_file = next(p for p in files if wn_of(p) == REF_WEEK)
    fwd = [p for p in files if wn_of(p) > REF_WEEK]
    print(f"ref week {REF_WEEK}; forward weeks {wn_of(fwd[0])}-{wn_of(fwd[-1])} "
          f"({len(fwd)} weeks)")

    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(ref_file)
    K = ref_soft.shape[1]

    # canonical reference stats (confusion matrix, per-cell/region entropy, etc.)
    ref = build_reference(ref_true, ref_pred, ref_soft, ref_emb, ref_eidx, K)
    f1_ref = ref['f1_ref']
    C = ref['C']                    # C[k,c] = P(pred=c | true=k)
    C_T_pinv = ref['C_T_pinv']
    ref_region_H = ref['ref_region_H']
    cell_H = ref['cell_H']          # [k, c] ref per-cell entropy

    def entropy_residuals(pred, soft):
        """VERBATIM naive + BBSE-corrected per-region entropy residuals from
        precision_isolation_ablation.score_arrays (MFWDD path omitted)."""
        H = entropy_rows(soft)
        p_bbse, _ = estimate_label_dist(pred, K, C_T_pinv)
        r_naive = np.full(K, np.nan)
        r_corr = np.full(K, np.nan)
        for c in range(K):
            rmask = pred == c
            n = rmask.sum()
            if n < N_MIN_REGION or np.isnan(ref_region_H[c]):
                continue
            obs = H[rmask].mean()
            r_naive[c] = obs - ref_region_H[c]
            mass = p_bbse * C[:, c]
            valid = (mass > 0) & ~np.isnan(cell_H[:, c])
            if valid.sum() > 0 and mass[valid].sum() > 0:
                w = mass[valid] / mass[valid].sum()
                r_corr[c] = obs - float(np.dot(w, cell_H[valid, c]))
            else:
                r_corr[c] = obs - ref_region_H[c]
        return r_naive, r_corr

    # ── extra softmax-space detectors: entropy / msp / transcend / atc ──────
    ref_reg_entropy = region_means(entropy_rows(ref_soft), ref_pred, K)
    ref_reg_msp = region_means(-ref_soft.max(axis=1), ref_pred, K)
    # Transcend calibration NCM pools (region-conditional, NCM = -max softmax)
    ncm_ref = -ref_soft.max(axis=1)
    cal_sorted = {}
    for c in range(K):
        m = (ref_pred == c)
        if int(m.sum()) >= N_MIN_EMB:
            cal_sorted[c] = np.sort(ncm_ref[m])
    p_ref = conf_pvalues(ncm_ref, ref_pred, cal_sorted, K)
    ref_reg_transcend = region_means(1.0 - p_ref, ref_pred, K)
    # ATC (MC): threshold s.t. coverage == ref accuracy; per-region coverage drop
    conf_mc_ref = ref_soft.max(axis=1)
    ref_acc = float((ref_pred == ref_true).mean())
    t_mc = float(np.quantile(conf_mc_ref, 1.0 - ref_acc))
    ref_reg_atc = region_means((conf_mc_ref > t_mc).astype(float), ref_pred, K)

    week_nums, F1_true, Ntrue = [], [], []
    S = {k: [] for k in ['corrected_residual', 'naive_residual',
                         'entropy', 'msp', 'transcend', 'atc']}

    for pth in fwd:
        true, pred, soft, emb, eidx = load_week(pth)
        wn = wn_of(pth)
        F1_true.append(per_class_f1(true, pred, K))
        Ntrue.append(np.bincount(true, minlength=K))

        # canonical corrected (BBSE) + naive entropy residuals per region
        r_naive, r_corr = entropy_residuals(pred, soft)
        S['corrected_residual'].append(r_corr)
        S['naive_residual'].append(r_naive)

        # softmax-space detectors as region residuals vs ref
        S['entropy'].append(region_means(entropy_rows(soft), pred, K)
                            - ref_reg_entropy)
        S['msp'].append(region_means(-soft.max(axis=1), pred, K) - ref_reg_msp)
        ncm = -soft.max(axis=1)
        pval = conf_pvalues(ncm, pred, cal_sorted, K)
        S['transcend'].append(region_means(1.0 - pval, pred, K)
                              - ref_reg_transcend)
        # ATC: DROP in per-region estimated accuracy (higher = worse)
        S['atc'].append(ref_reg_atc
                        - region_means((soft.max(axis=1) > t_mc).astype(float),
                                       pred, K))
        week_nums.append(wn)
        print(f"  wk {wn:2d} scored")

    week_nums = np.array(week_nums)
    F1_true = np.stack(F1_true)
    Ntrue = np.stack(Ntrue)
    S = {k: np.stack(v) for k, v in S.items()}

    # ── ground truth ─────────────────────────────────────────────────────────
    drop = f1_ref[None, :] - F1_true
    present = (Ntrue >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0)
    gt_deg = present & (drop > DELTA_DEG)
    gt_heal = present & (drop <= EPS_HEALTHY)
    eval_mask = gt_deg | gt_heal
    print(f"\nground truth: {int(gt_deg.sum())} degraded, {int(gt_heal.sum())} "
          f"healthy (week,class) cells")

    out = {
        'backbone': 'cesnet_mm_repro_w16_vanilla (new multimodal, clip+mask, cosine LR)',
        'inference_dir': str(INF_DIR),
        'ref_week': REF_WEEK,
        'forward_weeks': [int(w) for w in week_nums],
        'num_classes': K,
        'degraded_definition': (
            f"per (week,class): degraded iff ref-week per-class F1 - week F1 > "
            f"{DELTA_DEG}; healthy iff drop <= {EPS_HEALTHY}; present iff "
            f"Ntrue>={N_MIN} and f1_ref finite & >0. Scored at application-week "
            f"(predicted-region residual) level, ref week {REF_WEEK}, fwd 17-52."),
        'n_degraded': int(gt_deg.sum()),
        'n_healthy': int(gt_heal.sum()),
        'protocol_gating_N_MIN_EMB': N_MIN_EMB,
        'auroc': {},
    }
    order = ['entropy', 'msp', 'corrected_residual', 'transcend', 'atc',
             'naive_residual']
    print("\n=== NEW-BACKBONE natural-drift AUROC (36 weeks, ref 16) ===")
    for key in order:
        sc = S[key]
        m = eval_mask & np.isfinite(sc)
        y = gt_deg[m].astype(int)
        au = float('nan') if y.sum() in (0, m.sum()) else \
            float(roc_auc_score(y, sc[m]))
        out['auroc'][key] = {'auroc': au, 'n_eval': int(m.sum()),
                             'n_pos': int(y.sum())}
        print(f"  {key:20s} AUROC={au:.4f}  (n={int(m.sum())}, pos={int(y.sum())})")

    json.dump(out, open(OUT, 'w'), indent=2)
    print(f"\nwrote {OUT}")


if __name__ == '__main__':
    main()
