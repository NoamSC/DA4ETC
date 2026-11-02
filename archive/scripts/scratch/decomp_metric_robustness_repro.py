#!/usr/bin/env python
"""TEST (reviewer critique #10): is Fig.4's feature-vs-label decomposition an
artifact of macro-F1? Macro-F1 weights every application equally, so a pure
prior shift barely moves it almost by construction. We re-run the SAME
decomposition under two volume-sensitive metrics and check whether the
label-only curve still stays flat.

Curves (identical construction to archive/plot_paper_figures.py):
  real         = metric(true, pred) on the week            (both shifts)
  feature-only = metric of the confusion matrix reweighted row-wise by
                 p_train/p_test (removes label shift, keeps feature shift)
  label-only   = metric of the reference-week normalized confusion C_base_norm
                 scaled by the current true prior p_t (removes feature shift)

Metrics, all read off a confusion matrix CM[true, pred]:
  macro_f1  = mean_c F1_c  over classes with support         (the paper's metric)
  accuracy  = trace(CM)/sum(CM)                              (micro; volume-sensitive)
  weighted_f1 = sum_c support_c * F1_c / sum_c support_c     (volume-weighted)

Source: results/inference/cesnet_mm_repro_w16_vanilla (reproduces the fig:decomp
cache exactly: wk16 0.806, wk17 0.792, wk30 0.660, wk52 0.522). REF week 16.
OUT: results/critics_repro/decomp_metric_robustness_repro.json (+ fig).
RUN (CPU): python scripts/analysis/decomp_metric_robustness.py
"""
import json, glob
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'
REF = 16
NC = 180


def load(w):
    z = np.load(INF / f'WEEK-2022-{w:02d}.npz')
    return z['true_labels'], z['pred_labels']


# ── metrics on a confusion matrix CM[true, pred] (counts, possibly fractional) ──
def _prf(CM):
    tp = np.diag(CM).astype(float)
    support = CM.sum(1)                         # true count per class
    pred_tot = CM.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        rec = np.where(support > 0, tp / support, np.nan)
        prec = np.where(pred_tot > 0, tp / pred_tot, np.nan)
        f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
    return f1, support


def macro_f1(CM):
    f1, sup = _prf(CM)
    m = sup > 0
    return float(np.mean(f1[m])) if m.any() else 0.0


def weighted_f1(CM):
    f1, sup = _prf(CM)
    s = sup.sum()
    return float(np.sum(sup * f1) / s) if s > 0 else 0.0


def accuracy(CM):
    s = CM.sum()
    return float(np.trace(CM) / s) if s > 0 else 0.0


METRICS = {'macro_f1': macro_f1, 'weighted_f1': weighted_f1, 'accuracy': accuracy}


def main():
    weeks = sorted(int(p.stem.split('-')[-1]) for p in INF.glob('WEEK-2022-*.npz'))
    # reference week: C_base_norm[i,j] = P(pred=j | true=i), p_train
    rt, rp = load(REF)
    cm_ref = confusion_matrix(rt, rp, labels=list(range(NC))).astype(float)
    rs = cm_ref.sum(1, keepdims=True); rs[rs == 0] = 1
    C_base_norm = cm_ref / rs
    p_train = np.bincount(rt, minlength=NC).astype(float); p_train /= p_train.sum()

    fwd = [w for w in weeks if w > REF]
    out = {m: {'real': [], 'feature_only': [], 'label_only': []} for m in METRICS}
    for w in fwd:
        t, p = load(w)
        cm = confusion_matrix(t, p, labels=list(range(NC))).astype(float)
        p_t = np.bincount(t, minlength=NC).astype(float); p_t /= p_t.sum()
        # feature-only: reweight rows to training prior (kills label shift)
        wgt = np.where(p_t > 0, p_train / np.where(p_t > 0, p_t, 1.0), 0.0)
        cm_feat = cm * wgt[:, None]
        # label-only: frozen reference behaviour, current mixture
        cm_lab = C_base_norm * p_t[:, None]
        for m, fn in METRICS.items():
            out[m]['real'].append(fn(cm))
            out[m]['feature_only'].append(fn(cm_feat))
            out[m]['label_only'].append(fn(cm_lab))

    # baselines: metric at the reference week itself (real), and label-only at p_train
    base = {}
    cm_ref_counts = cm_ref
    for m, fn in METRICS.items():
        base[m] = dict(ref_real=fn(cm_ref_counts),
                       label_only_at_ref=fn(C_base_norm * p_train[:, None]))

    # summary: how much does each curve move over the year? (drop = ref - final-quarter mean)
    def fqmean(a): return float(np.mean(a[-12:]))
    summary = {}
    for m in METRICS:
        r = np.array(out[m]['real']); f = np.array(out[m]['feature_only']); l = np.array(out[m]['label_only'])
        b = base[m]['label_only_at_ref']
        summary[m] = dict(
            ref=base[m]['ref_real'],
            real_fq=fqmean(r), feature_fq=fqmean(f), label_fq=fqmean(l),
            real_drop=base[m]['ref_real'] - fqmean(r),
            feature_drop=base[m]['ref_real'] - fqmean(f),
            label_drop_from_ref=b - fqmean(l),
            label_range=float(np.max(l) - np.min(l)),
            label_min=float(np.min(l)), label_max=float(np.max(l)),
            label_baseline=b)

    res = dict(ref_week=REF, forward_weeks=fwd, baselines=base,
               curves=out, summary=summary,
               note='label_drop_from_ref = ref-week label-only metric minus its FQ mean; '
                    'a large value under accuracy/weighted_f1 but ~0 under macro_f1 would '
                    'confirm the critique. A small value under ALL metrics defends the fig.')
    (ROOT / 'results/critics').mkdir(exist_ok=True, parents=True)
    json.dump(res, open(ROOT / 'results/critics_repro/decomp_metric_robustness_repro.json', 'w'), indent=2)

    print(f'{"metric":>12} | {"ref":>6} {"real_FQ":>8} {"feat_FQ":>8} {"lab_FQ":>8} | '
          f'{"real_drop":>9} {"feat_drop":>9} {"lab_move":>8} {"lab_range":>9}')
    for m in METRICS:
        s = summary[m]
        print(f'{m:>12} | {s["ref"]:>6.3f} {s["real_fq"]:>8.3f} {s["feature_fq"]:>8.3f} '
              f'{s["label_fq"]:>8.3f} | {s["real_drop"]:>+9.3f} {s["feature_drop"]:>+9.3f} '
              f'{s["label_drop_from_ref"]:>+8.3f} {s["label_range"]:>9.3f}')

    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharex=True)
        for ax, m in zip(axes, METRICS):
            ax.axhline(base[m]['ref_real'], ls=':', color='0.5', lw=1.4, label='reference')
            ax.plot(fwd, out[m]['real'], '-o', color='#e74c3c', ms=3, label='real (both)')
            ax.plot(fwd, out[m]['feature_only'], '--s', color='#2980b9', ms=3, label='feature-only')
            ax.plot(fwd, out[m]['label_only'], '-.^', color='#27ae60', ms=3, label='label-only')
            ax.set_title(m); ax.set_xlabel('week'); ax.grid(alpha=0.3)
        axes[0].set_ylabel('metric'); axes[0].legend(fontsize=8)
        plt.tight_layout()
        (ROOT / 'figs/critics').mkdir(exist_ok=True, parents=True)
        fig.savefig(ROOT / 'figs_repro/fig_decomp_metric_robustness.png', dpi=170)
        print('[fig] -> figs_repro/fig_decomp_metric_robustness.png')
    except Exception as e:
        print('[fig] skipped', e)
    print('[json] -> results/critics_repro/decomp_metric_robustness_repro.json')


if __name__ == '__main__':
    main()
