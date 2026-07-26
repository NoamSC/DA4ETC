#!/usr/bin/env python
"""OpenMax fail-fast, FAST path: reuse the existing OOD cache (which already holds
the expensive per-week 'ours'/energy/msp scores + ground-truth arrays) and only
add the cheap OpenMax (EVT) per-application score. Apples-to-apples AUROC/FAR@95
against ours / energy / msp on the identical degraded-vs-healthy ground truth.
"""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

sys.path.insert(0, '.')
from scripts.analysis.precision_isolation_ablation import (
    DELTA_DEG, EPS_HEALTHY, N_MIN, load_week)
from scripts.analysis.openmax_detector import (
    fit_openmax_reference, openmax_scores_per_class)

INF = Path('results/inference_auditfix/week_16_vanilla_bs64')
CACHE = Path('results/ood_baseline/ood_scores_cache_w16fwd.npz')
OUT = Path('results/ood_baseline'); FIG = Path('figs')
REF_WEEK = 16; TAILSIZE = 20; FAR_TPR = 0.95
wn_of = lambda p: int(re.search(r'(\d+)$', p.stem).group(1))


def far_at_tpr(y, sc, t):
    fpr, tpr, _ = roc_curve(y, sc); idx = np.searchsorted(tpr, t)
    return float(fpr[min(idx, len(fpr) - 1)])


def main():
    z = np.load(CACHE)
    week_nums = z['week_nums']; R_corr = z['R_corr']
    S_energy, S_msp = z['S_energy'], z['S_msp']
    F1_true, Ntrue, f1_ref = z['F1_true'], z['Ntrue'], z['f1_ref']
    num_classes = R_corr.shape[1]

    files = sorted(INF.glob('WEEK-2022-*.npz'), key=wn_of)
    ref_true, ref_pred, ref_soft, ref_emb, ref_eidx = load_week(next(p for p in files if wn_of(p) == REF_WEEK))
    models = fit_openmax_reference(ref_emb, ref_pred[ref_eidx], ref_true[ref_eidx], num_classes, TAILSIZE)
    print(f'OpenMax models: {len(models)} applications (tailsize={TAILSIZE})')

    wk2file = {wn_of(p): p for p in files}
    S_openmax = np.full_like(R_corr, np.nan)
    for i, wn in enumerate(week_nums):
        true, pred, soft, emb, eidx = load_week(wk2file[int(wn)])
        S_openmax[i] = openmax_scores_per_class(pred[eidx], emb, num_classes, models)
    print('OpenMax scores computed for all weeks')

    drop = f1_ref[None, :] - F1_true
    present = (Ntrue >= N_MIN) & np.isfinite(f1_ref)[None, :] & (f1_ref[None, :] > 0)
    gt_deg = present & (drop > DELTA_DEG)
    gt_healthy = present & (drop <= EPS_HEALTHY)
    eval_mask = gt_deg | gt_healthy
    print(f'Ground truth: {int(gt_deg.sum())} degraded, {int(gt_healthy.sum())} healthy application-weeks')

    DETS = [('ours (BBSE residual)', R_corr), ('openmax (EVT)', S_openmax),
            ('energy', S_energy), ('msp', S_msp)]
    det = {}
    print(f"\n{'detector':24s}  AUROC   AUPRC   FAR@{FAR_TPR:.0%}   n")
    for key, S in DETS:
        m = eval_mask & np.isfinite(S)
        y = gt_deg[m].astype(int); s = S[m]
        if y.sum() == 0 or (~y.astype(bool)).sum() == 0:
            det[key] = dict(auroc=float('nan')); print(f'{key:24s}  n/a'); continue
        au = float(roc_auc_score(y, s)); apr = float(average_precision_score(y, s))
        far = far_at_tpr(y, s, FAR_TPR)
        det[key] = dict(auroc=au, auprc=apr, far95=far, n_eval=int(m.sum()), n_pos=int(y.sum()))
        print(f'{key:24s}  {au:.3f}   {apr:.3f}   {far:.3f}     {int(m.sum())}')

    ours = det['ours (BBSE residual)']['auroc']; om = det['openmax (EVT)']['auroc']
    relevant = np.isfinite(om) and om >= 0.80 and om >= ours - 0.05
    verdict = ('RELEVANT (competitive with ours)' if relevant else 'NOT competitive with ours')
    print(f'\nVERDICT: OpenMax AUROC {om:.3f} vs ours {ours:.3f} -> {verdict}')

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'openmax_scores_cache_w16fwd.npz', week_nums=week_nums,
                        S_openmax=S_openmax, gt_deg=gt_deg, gt_healthy=gt_healthy, drop=drop)
    json.dump(dict(detection=det, n_models=len(models), tailsize=TAILSIZE,
                   verdict=verdict, relevant=bool(relevant),
                   note='Weibull via scipy weibull_min tail fit (libmr not required); '
                        'ours/energy/msp read from ood cache; identical ground truth.'),
              open(OUT / 'openmax_metrics_w16fwd.json', 'w'), indent=1)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ks = [k for k in det if np.isfinite(det[k].get('auroc', np.nan))]
    cols = {'ours (BBSE residual)': '#2c7bb6', 'openmax (EVT)': '#d7191c', 'energy': '#fdae61', 'msp': '#abd9e9'}
    a1.bar(range(len(ks)), [det[k]['auroc'] for k in ks], color=[cols[k] for k in ks])
    a1.axhline(0.5, ls='--', color='gray', lw=0.8)
    a1.set_xticks(range(len(ks))); a1.set_xticklabels([k.split()[0] for k in ks], fontsize=9)
    a1.set_ylabel('AUROC (degraded vs healthy)'); a1.set_ylim(0.4, 1.0); a1.set_title('(a) Detection AUROC')
    for i, k in enumerate(ks):
        a1.text(i, det[k]['auroc'] + 0.008, f"{det[k]['auroc']:.3f}", ha='center', fontsize=9, fontweight='bold')
    m = eval_mask & np.isfinite(S_openmax)
    a2.scatter(drop[m], S_openmax[m], s=8, alpha=0.35, color='#d7191c')
    a2.axvline(DELTA_DEG, ls='--', color='k', lw=0.8)
    a2.set_xlabel('True F1 drop vs reference'); a2.set_ylabel('OpenMax unknown residual')
    a2.set_title('(b) OpenMax score vs actual degradation')
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'fig_openmax_failfast_w16fwd.{ext}', dpi=200)
    print(f'Figure -> {FIG}/fig_openmax_failfast_w16fwd.png')


if __name__ == '__main__':
    main()
