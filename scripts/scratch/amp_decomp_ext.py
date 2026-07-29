#!/usr/bin/env python
"""EXTEND amp_decomp: label-only Macro-F1 under amplified label shift.

Reproduces the reference-week (16) label-only Macro-F1 curve and extends the
amplification factor A to {100, 1000, 10000} on top of the prior {1,2,5,10}.

p_amp = normalize(clip(p_ref + A*(p_t - p_ref), 0, None)) for each fwd week t.
Label-only F1 = synthetic_macro_f1(C_base_norm, p_amp).
Summary per A = MEDIAN across weeks 17-52 (plus min/max, mean L1 shift).
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
INF = ROOT / 'results/inference/cesnet_mm_repro_w16_vanilla'
CACHE = INF / 'metrics_cache_ref16_grid9.npz'
OUT = Path('/home/anatbr/students/noamshakedc/env/claude/config/jobs/8696e68c/tmp/amp_decomp_result_ext.json')
REF = 16
NC = 180
REF_F1 = 0.9327  # cache baseline (label-only at reference prior)


def load(w):
    z = np.load(INF / f'WEEK-2022-{w:02d}.npz')
    return z['true_labels'], z['pred_labels']


def synthetic_macro_f1(C_base_norm, p_t, num_classes):
    cm_syn = C_base_norm * p_t[:, np.newaxis]
    f1s = []
    for c in range(num_classes):
        if p_t[c] == 0:
            continue
        tp = cm_syn[c, c]
        fp = cm_syn[:, c].sum() - tp
        fn = cm_syn[c, :].sum() - tp
        d = 2 * tp + fp + fn
        if d > 0:
            f1s.append(2 * tp / d)
    return float(np.mean(f1s)) if f1s else 0.0


def main():
    # reference confusion matrix -> C_base_norm and p_ref
    rt, rp = load(REF)
    cm_ref = confusion_matrix(rt, rp, labels=list(range(NC))).astype(float)
    rs = cm_ref.sum(1, keepdims=True); rs[rs == 0] = 1
    C_base_norm = cm_ref / rs
    p_ref = np.bincount(rt, minlength=NC).astype(float); p_ref /= p_ref.sum()

    baseline_f1 = synthetic_macro_f1(C_base_norm, p_ref, NC)

    # cross-check vs cache baseline
    dc = np.load(CACHE)
    cache_baseline = float(dc['baseline_f1'])

    weeks = sorted(int(p.stem.split('-')[-1]) for p in INF.glob('WEEK-2022-*.npz'))
    fwd = [w for w in weeks if w > REF]

    # observed priors per fwd week
    p_ts = []
    for w in fwd:
        t, _ = load(w)
        p_t = np.bincount(t, minlength=NC).astype(float); p_t /= p_t.sum()
        p_ts.append(p_t)
    p_ts = np.array(p_ts)  # (nweeks, NC)

    # sanity: A=1 reproduces the cache label-only curve
    cache_lab = dc['synthetic_f1s'][dc['week_nums'] > REF]
    a1 = np.array([synthetic_macro_f1(C_base_norm, p_ts[i], NC) for i in range(len(fwd))])
    max_diff_vs_cache = float(np.max(np.abs(a1 - cache_lab)))

    As = [1, 2, 5, 10, 100, 1000, 10000]
    results = {}
    for A in As:
        f1s = []
        l1s = []
        for i in range(len(fwd)):
            p_t = p_ts[i]
            p_amp = np.clip(p_ref + A * (p_t - p_ref), 0, None)
            s = p_amp.sum()
            p_amp = p_amp / s if s > 0 else p_amp
            f1s.append(synthetic_macro_f1(C_base_norm, p_amp, NC))
            l1s.append(float(np.sum(np.abs(p_amp - p_ref))))  # L1 mixture shift vs reference prior
        f1s = np.array(f1s); l1s = np.array(l1s)
        med = float(np.median(f1s))
        results[str(A)] = dict(
            median_f1=med,
            median_drop_vs_ref=REF_F1 - med,
            min_f1=float(np.min(f1s)),
            max_f1=float(np.max(f1s)),
            mean_f1=float(np.mean(f1s)),
            mean_l1_shift=float(np.mean(l1s)),
            max_l1_shift=float(np.max(l1s)),
        )

    res = dict(
        ref_week=REF, num_classes=NC, forward_weeks=fwd,
        ref_f1_used=REF_F1,
        reproduced_baseline_f1=baseline_f1,
        cache_baseline_f1=cache_baseline,
        reproduction_max_diff_vs_cache=max_diff_vs_cache,
        summary_stat='median across weeks 17-52',
        amplification=results,
        real_degradation_range=[0.19, 0.40],
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=2)

    print(f'reproduced baseline {baseline_f1:.6f} vs cache {cache_baseline:.6f} '
          f'(A=1 max diff vs cache curve {max_diff_vs_cache:.8f})')
    print(f'{"A":>7} | {"meanL1":>8} | {"medF1":>8} | {"medDrop":>8} | {"min":>7} {"max":>7}')
    for A in As:
        r = results[str(A)]
        print(f'{A:>7} | {r["mean_l1_shift"]:>8.4f} | {r["median_f1"]:>8.4f} | '
              f'{r["median_drop_vs_ref"]:>+8.4f} | {r["min_f1"]:>7.4f} {r["max_f1"]:>7.4f}')
    print('[json] ->', OUT)


if __name__ == '__main__':
    main()
