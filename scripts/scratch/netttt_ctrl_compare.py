#!/usr/bin/env python
"""Compare critic control runs (stricter threshold / fewer epochs) against the
main self-training run and the untouched model on weeks 20/30/45/50."""
from pathlib import Path
import numpy as np

ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
VAN = ROOT / 'results/inference_auditfix/week_16_vanilla_bs64'
DIRS = {
    'st_0.997_ep3': ROOT / 'results/inference/baseline_netttt_st_w16',
    'st_0.9999_ep3': ROOT / 'results/inference/critic_netttt_ctrl_t9999',
    'st_0.997_ep1': ROOT / 'results/inference/critic_netttt_ctrl_ep1',
}
N = 180
WEEKS = [20, 30, 45, 50]


def p2(true, pred):
    f1 = np.zeros(N)
    for c in range(N):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


print(f"{'week':>4s} {'metric':>6s} {'untouched':>10s}" + ''.join(f' {k:>14s}' for k in DIRS))
means = {k: {'p2': [], 'acc': []} for k in list(DIRS) + ['van']}
for w in WEEKS:
    v = np.load(VAN / f'WEEK-2022-{w:02d}.npz')
    tv, prv, sub = v['true_labels'], v['pred_labels'], v['embedding_indices']
    row_p2 = {'van': p2(tv[sub], prv[sub])}
    row_ac = {'van': float((prv == tv).mean())}
    for k, d in DIRS.items():
        f = d / f'WEEK-2022-{w:02d}.npz'
        if not f.exists():
            row_p2[k] = row_ac[k] = float('nan'); continue
        z = np.load(f)
        assert np.array_equal(z['true_labels'], tv), f'{k} wk{w} unaligned'
        row_p2[k] = p2(tv[sub], z['pred_labels'][sub])
        row_ac[k] = float((z['pred_labels'] == tv).mean())
    for k in means:
        means[k]['p2'].append(row_p2['van' if k == 'van' else k])
        means[k]['acc'].append(row_ac['van' if k == 'van' else k])
    print(f"{w:4d} {'P2':>6s} {row_p2['van']:10.4f}" + ''.join(f" {row_p2[k]:14.4f}" for k in DIRS))
    print(f"{'':4s} {'acc':>6s} {row_ac['van']:10.4f}" + ''.join(f" {row_ac[k]:14.4f}" for k in DIRS))
print('\nmeans over', WEEKS)
for k in ['van'] + list(DIRS):
    print(f"{k:>14s}  P2 {np.nanmean(means[k]['p2']):.4f}  acc {np.nanmean(means[k]['acc']):.4f}")
