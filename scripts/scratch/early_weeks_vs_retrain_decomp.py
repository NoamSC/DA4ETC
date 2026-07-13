#!/usr/bin/env python
"""Decompose the early-weeks 'methods beat the weekly-retrain diagonal' anomaly.

For weeks 17/20/24, on the exact P2 subsample (embedding_indices of the
vanilla week_16 npz), compute per-application F1 (all-180 convention) for:
  - diagonal (results/inference/weekly_retrain_diagonal)
  - untouched W16 (results/inference_auditfix/week_16_vanilla_bs64)
  - UniAlign (results/inference/baseline_unialign_w16)
  - OWAD (results/inference/baseline_owad_w16, own-holdout convention)
Then decompose gaps by application-rarity buckets (train.parquet APP counts)
and by diagonal-zero classes, and recompute macro-F1 under the
present-applications-only convention.

CPU-only, runs on cached npz + parquet APP column. Prints a report.
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import numpy as np
import pyarrow.parquet as pq
from data_utils.cesnet_labels import load_label_mapping

ROOT = _Path('/home/anatbr/students/noamshakedc/da4etc')
DS = _Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
VAN = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
N = 180
WEEKS = [17, 20, 24]

mapping, num_classes = load_label_mapping(DS)
assert num_classes == N
inv = {v: k for k, v in mapping.items()}


def per_class_f1(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return f1


def load_curve(dirname, w, holdout_key=None):
    """Replicate fig_maintenance_p2.curve_dir alignment for one week.
    Returns (true, pred) on the P2 subsample (holdout excluded if given)."""
    v = np.load(VAN / f'WEEK-2022-{w:02d}.npz')
    t_v, sub = v['true_labels'], v['embedding_indices']
    p = ROOT / dirname / f'WEEK-2022-{w:02d}.npz'
    d = np.load(p)
    t, pr = d['true_labels'], d['pred_labels']
    keep = None
    if holdout_key and holdout_key in d.files:
        keep = ~d[holdout_key].astype(bool)
    if len(t) == len(t_v) and np.array_equal(t, t_v):
        t, pr = t[sub], pr[sub]
        if keep is not None:
            keep = keep[sub] if len(keep) == len(t_v) else keep
            t, pr = t[keep], pr[keep]
    elif len(t) == len(sub):
        if keep is not None:
            t, pr = t[keep], pr[keep]
    else:
        raise RuntimeError(f'{dirname} wk{w}: rows unaligned n={len(t)}')
    return t, pr


def train_counts(w):
    tab = pq.read_table(DS / f'WEEK-2022-{w:02d}/train.parquet', columns=['APP'])
    apps = tab.column('APP').to_pylist()
    cnt = np.zeros(N, dtype=np.int64)
    from collections import Counter
    for a, n in Counter(apps).items():
        if a in mapping:
            cnt[mapping[a]] += n
    return cnt


print('loading train counts (weeks 16,17,20,24)...', flush=True)
cnt = {w: train_counts(w) for w in [16] + WEEKS}

report = {}
for w in WEEKS:
    t_d, p_d = load_curve('results/inference/weekly_retrain_diagonal', w)
    t_u, p_u = load_curve('results/inference_auditfix/week_16_vanilla_bs64', w)
    t_a, p_a = load_curve('results/inference/baseline_unialign_w16', w)
    t_o, p_o = load_curve('results/inference/baseline_owad_w16', w, 'labeled_mask')
    assert np.array_equal(t_d, t_u) and np.array_equal(t_d, t_a)

    f1 = {'diag': per_class_f1(t_d, p_d),
          'untouched': per_class_f1(t_u, p_u),
          'unialign': per_class_f1(t_a, p_a),
          'owad': per_class_f1(t_o, p_o)}
    present = np.isin(np.arange(N), np.unique(t_d))
    n_present = int(present.sum())

    row = {'n_flows': int(len(t_d)), 'n_present_apps': n_present,
           'owad_n_flows': int(len(t_o))}
    for k, v in f1.items():
        row[f'macro180_{k}'] = float(v.mean())
        row[f'macroPresent_{k}'] = float(v[present].mean())
    # OWAD present-mask must use its own true labels
    pres_o = np.isin(np.arange(N), np.unique(t_o))
    row['macroPresent_owad'] = float(f1['owad'][pres_o].mean())

    # decompose diag vs each competitor (competitor - diag), all-180
    for comp in ['untouched', 'unialign', 'owad']:
        delta = f1[comp] - f1['diag']            # per-class contribution * 1/N
        gap = float(delta.mean())
        zero_diag = (f1['diag'] == 0) & (f1[comp] > 0)
        zero_comp = (f1[comp] == 0) & (f1['diag'] > 0)
        # rarity buckets by this week's diag training count
        c = cnt[w]
        buckets = {'0 train flows': c == 0,
                   '1-999': (c > 0) & (c < 1000),
                   '1k-10k': (c >= 1000) & (c < 10000),
                   '>=10k': c >= 10000}
        bk = {name: {'n_apps': int(m.sum()),
                     'gap_contrib': float(delta[m].sum() / N),
                     'mean_delta': float(delta[m].mean()) if m.sum() else 0.0}
              for name, m in buckets.items()}
        top = np.argsort(-np.abs(delta))[:8]
        row[f'vs_{comp}'] = {
            'gap_macro180': gap,
            'n_classes_comp_wins': int((delta > 0.01).sum()),
            'n_classes_diag_wins': int((delta < -0.01).sum()),
            'diag_zero_comp_nonzero': {
                'n_apps': int(zero_diag.sum()),
                'gap_contrib': float(delta[zero_diag].sum() / N)},
            'comp_zero_diag_nonzero': {
                'n_apps': int(zero_comp.sum()),
                'gap_contrib': float(delta[zero_comp].sum() / N)},
            'by_train_count_bucket': bk,
            'top_apps': [
                {'app': inv[int(i)], 'delta': float(delta[i]),
                 'f1_diag': float(f1['diag'][i]), f'f1_{comp}': float(f1[comp][i]),
                 'train_flows_wk': int(cnt[w][i]), 'train_flows_w16': int(cnt[16][i])}
                for i in top]}
    report[w] = row
    print(f'week {w}: macro180 diag={row["macro180_diag"]:.4f} unt={row["macro180_untouched"]:.4f} '
          f'uni={row["macro180_unialign"]:.4f} owad={row["macro180_owad"]:.4f} | '
          f'present({n_present}) diag={row["macroPresent_diag"]:.4f} '
          f'unt={row["macroPresent_untouched"]:.4f} uni={row["macroPresent_unialign"]:.4f}',
          flush=True)

out = ROOT / 'results/critics/early_weeks_vs_retrain_decomp.json'
json.dump(report, open(out, 'w'), indent=1)
print('wrote', out)
