#!/usr/bin/env python
"""
OpenMax (EVT) per-application degradation detector -- FAIL-FAST relevance test.
==============================================================================

Question: is an OpenMax / Extreme-Value-Theory "unknown" score a relevant
degradation detector for this frozen-source setting, compared to MEDIC's
BBSE-corrected entropy residual ("ours")?

OpenMax (Bendale & Boult, CVPR'16) in this per-application form:
  * Reference week: for each application c, the mean activation vector
    MAV_c = mean embedding over correctly classified reference flows of c.
    Fit a Weibull to the TAIL (largest `tailsize` distances) of ||x - MAV_c||
    over those reference flows.
  * Any later week, predicted-region R_c(t) = { x : argmax p(x) = c }: each flow
    gets an OpenMax "unknown" probability  w(x) = Weibull_c.cdf(||x - MAV_c||)
    in [0,1] (how far into the reference tail it sits). Per-application score =
    mean_x in R_c w(x), expressed as a RESIDUAL vs the reference-week per-region
    mean, so higher = more degraded, directly comparable to the entropy residual.

Identical protocol to scripts/analysis/ood_baseline_detector.py: same reference
week, same forward eval weeks, same per-application ground truth
(true F1 drop vs reference > DELTA_DEG), same AUROC + FAR@95, same
embedding subsample. The "ours" numbers are recomputed with the verbatim shared
machinery so the comparison is apples-to-apples.

Weibull: scipy.stats.weibull_min (2-param, floc=0) fit to the tail. The canonical
libmr is not required and is not assumed installed; scipy's MLE Weibull tail fit
is the standard EVT substitute and is noted as such in the output.

Outputs
  results/ood_baseline/openmax_metrics<suffix>.json
  results/ood_baseline/openmax_scores_cache<suffix>.npz
  figs/fig_openmax_failfast<suffix>.png
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import weibull_min
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

sys.path.insert(0, '.')
from scripts.analysis.precision_isolation_ablation import (  # noqa: E402
    DELTA_DEG, EPS_HEALTHY, N_MIN, N_MIN_EMB,
    load_class_names, load_feature_importance, load_week,
    per_class_f1, build_reference, score_arrays,
)


def fit_openmax_reference(ref_emb, ref_pred_emb, ref_true_emb, num_classes, tailsize):
    """MAV per application + Weibull tail fit over correctly classified reference
    flows. Returns dict c -> (MAV, weibull params c,loc,scale, ref_mean_w)."""
    models = {}
    for c in range(num_classes):
        m = (ref_pred_emb == c) & (ref_true_emb == c)      # correctly classified
        if int(m.sum()) < N_MIN_EMB:
            continue
        X = ref_emb[m]
        mav = X.mean(axis=0)
        d = np.linalg.norm(X - mav, axis=1)
        ts = int(min(tailsize, max(5, len(d) // 2)))
        tail = np.sort(d)[-ts:]
        try:
            shape, loc, scale = weibull_min.fit(tail, floc=0.0)
            if not np.isfinite(shape) or scale <= 0:
                continue
        except Exception:
            continue
        ref_mean_w = float(weibull_min.cdf(d, shape, loc=loc, scale=scale).mean())
        models[c] = (mav, shape, loc, scale, ref_mean_w)
    return models


def openmax_scores_per_class(pred_emb, emb, num_classes, models):
    """Per-application OpenMax unknown-score RESIDUAL over predicted regions.
    score(c) = mean_x in R_c Weibull_c.cdf(||x-MAV_c||)  -  ref_mean_w(c).
    Higher = more degraded. NaN where region too small or no reference model."""
    s = np.full(num_classes, np.nan)
    for c in range(num_classes):
        if c not in models:
            continue
        m = pred_emb == c
        if int(m.sum()) < N_MIN_EMB:
            continue
        mav, shape, loc, scale, ref_mean_w = models[c]
        d = np.linalg.norm(emb[m] - mav, axis=1)
        w = weibull_min.cdf(d, shape, loc=loc, scale=scale)
        s[c] = float(w.mean()) - ref_mean_w
    return s


def far_at_tpr(y, sc, t):
    fpr, tpr, _ = roc_curve(y, sc)
    idx = np.searchsorted(tpr, t)
    return float(fpr[min(idx, len(fpr) - 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inference_dir',
                    default='results/inference_auditfix/week_16_vanilla_bs64')
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--checkpoint',
                    default='exps/cesnet_multimodal_each_week_train_v01/week_16/weights/best_model.pth')
    ap.add_argument('--reference_week', type=int, default=16)
    ap.add_argument('--tailsize', type=int, default=20)
    ap.add_argument('--far_tpr', type=float, default=0.95)
    ap.add_argument('--output_dir', default='results/ood_baseline')
    ap.add_argument('--fig_dir', default='figs')
    ap.add_argument('--suffix', default='_w16fwd')
    ap.add_argument('--recompute', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f'openmax_scores_cache{args.suffix}.npz'

    class_names = load_class_names(args.dataset_root)
    files = sorted(Path(args.inference_dir).glob('WEEK-2022-*.npz'),
                   key=lambda p: int(re.search(r'(\d+)$', p.stem).group(1)))
    wn_of = lambda p: int(re.search(r'(\d+)$', p.stem).group(1))
    ref_file = next(p for p in files if wn_of(p) == args.reference_week)
    print(f"Reference week: {args.reference_week} ({ref_file.name})")

    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(ref_file)
    num_classes = ref_soft.shape[1]; emb_dim = ref_emb.shape[1]
    feat_imp = load_feature_importance(args.checkpoint, num_classes, emb_dim)
    print("Building reference (entropy residual = ours) ...")
    ref = build_reference(ref_true, ref_pred, ref_soft, ref_emb, ref_eidx, num_classes)
    f1_ref = ref['f1_ref']

    # OpenMax reference models
    ref_pred_emb = ref_pred[ref_eidx]; ref_true_emb = ref_true[ref_eidx]
    print(f"Fitting OpenMax MAV + Weibull tail (tailsize={args.tailsize}) ...")
    models = fit_openmax_reference(ref_emb, ref_pred_emb, ref_true_emb,
                                   num_classes, args.tailsize)
    print(f"  OpenMax models fit for {len(models)} applications")

    test_files = [p for p in files if wn_of(p) > args.reference_week]
    print(f"Forward-only: {len(test_files)} weeks")

    if cache_path.exists() and not args.recompute:
        z = np.load(cache_path)
        week_nums, R_corr, S_openmax = z['week_nums'], z['R_corr'], z['S_openmax']
        F1_true, Ntrue = z['F1_true'], z['Ntrue']; f1_ref = z['f1_ref']
    else:
        week_nums, R_corr, S_openmax, F1_true, Ntrue = [], [], [], [], []
        for p in test_files:
            wn = wn_of(p)
            true, pred, soft, emb, eidx = load_week(p)
            pred_emb = pred[eidx]
            _, rc, _, _ = score_arrays(pred, soft, emb, pred_emb, ref, feat_imp, num_classes)
            so = openmax_scores_per_class(pred_emb, emb, num_classes, models)
            week_nums.append(wn); R_corr.append(rc); S_openmax.append(so)
            F1_true.append(per_class_f1(true, pred, num_classes))
            Ntrue.append(np.bincount(true, minlength=num_classes))
            print(f"  week {wn:2d}: ours {np.isfinite(rc).sum():3d}  "
                  f"openmax {np.isfinite(so).sum():3d} applications")
        week_nums = np.array(week_nums)
        R_corr = np.array(R_corr); S_openmax = np.array(S_openmax)
        F1_true = np.array(F1_true); Ntrue = np.array(Ntrue)
        np.savez_compressed(cache_path, week_nums=week_nums, R_corr=R_corr,
                            S_openmax=S_openmax, F1_true=F1_true, Ntrue=Ntrue,
                            f1_ref=f1_ref)
        print(f"Saved -> {cache_path}")

    # ground truth (identical to the isolation ablation)
    drop = f1_ref[None, :] - F1_true
    present = (Ntrue >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0)
    gt_deg = present & (drop > DELTA_DEG)
    gt_healthy = present & (drop <= EPS_HEALTHY)
    eval_mask = gt_deg | gt_healthy
    print(f"\nGround truth: {int(gt_deg.sum())} degraded, {int(gt_healthy.sum())} healthy "
          f"application-weeks over {len(week_nums)} weeks")

    DETS = [('ours (BBSE residual)', R_corr, '#2c7bb6'),
            ('openmax (EVT)', S_openmax, '#d7191c')]
    detection = {}
    print(f"\n{'detector':24s}  AUROC   AUPRC   FAR@{args.far_tpr:.0%}   n_eval")
    for key, S, _ in DETS:
        m = eval_mask & np.isfinite(S)
        y = gt_deg[m].astype(int); s = S[m]
        if y.sum() == 0 or (~y.astype(bool)).sum() == 0:
            detection[key] = dict(auroc=float('nan')); continue
        au = float(roc_auc_score(y, s)); apr = float(average_precision_score(y, s))
        far = far_at_tpr(y, s, args.far_tpr)
        detection[key] = dict(auroc=au, auprc=apr, far95=far,
                              n_eval=int(m.sum()), n_pos=int(y.sum()))
        print(f"{key:24s}  {au:.3f}   {apr:.3f}   {far:.3f}      {int(m.sum())}")

    # verdict
    ours = detection['ours (BBSE residual)']['auroc']
    om = detection['openmax (EVT)']['auroc']
    relevant = np.isfinite(om) and om >= 0.80 and om >= ours - 0.05
    verdict = ('RELEVANT (competitive with ours) -> worth a maintenance run'
               if relevant else
               'NOT competitive with ours as a detector')
    print(f"\nVERDICT: OpenMax AUROC {om:.3f} vs ours {ours:.3f} -> {verdict}")

    json.dump(dict(config=vars(args), detection=detection,
                   n_openmax_models=len(models),
                   verdict=verdict, relevant=bool(relevant),
                   note='Weibull via scipy.stats.weibull_min (libmr not required); '
                        'per-application MAV over correctly classified reference flows; '
                        'score = mean region Weibull-CDF residual vs reference.'),
              open(out_dir / f'openmax_metrics{args.suffix}.json', 'w'), indent=1)

    # figure: AUROC bars + score-vs-drop scatter
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ks = [k for k in detection if np.isfinite(detection[k].get('auroc', np.nan))]
    a1.bar(range(len(ks)), [detection[k]['auroc'] for k in ks],
           color=['#2c7bb6', '#d7191c'][:len(ks)])
    a1.axhline(0.5, ls='--', color='gray', lw=0.8)
    a1.set_xticks(range(len(ks))); a1.set_xticklabels(ks, rotation=12, fontsize=9)
    a1.set_ylabel('AUROC (degraded vs healthy application-weeks)')
    a1.set_ylim(0.4, 1.0); a1.set_title('(a) Detection AUROC')
    for i, k in enumerate(ks):
        a1.text(i, detection[k]['auroc'] + 0.01, f"{detection[k]['auroc']:.3f}",
                ha='center', fontsize=9, fontweight='bold')
    m = eval_mask & np.isfinite(S_openmax)
    a2.scatter(drop[m], S_openmax[m], s=8, alpha=0.4, color='#d7191c')
    a2.axvline(DELTA_DEG, ls='--', color='k', lw=0.8, label=f'deg threshold {DELTA_DEG}')
    a2.set_xlabel('True F1 drop vs reference'); a2.set_ylabel('OpenMax unknown residual')
    a2.set_title('(b) OpenMax score vs actual degradation'); a2.legend(fontsize=8)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(fig_dir / f'fig_openmax_failfast{args.suffix}.{ext}', dpi=200)
    print(f"Figure -> {fig_dir}/fig_openmax_failfast{args.suffix}.png")


if __name__ == '__main__':
    main()
