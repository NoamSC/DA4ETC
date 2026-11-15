#!/usr/bin/env python
"""P28: lambda-0 control for the CESNET-TLS-Year22 DANN result (NUMBERS A5b/A5d; night task N35).

DANN (exps/repro/dann_fwd_w16, last epoch) vs the same training with the adversarial loss off (lambda_dann 0; target batches
still share the BatchNorm forward): exps/repro/dann_l0_fwd_w16 (scripts/anatomy/slurm/b14_tls_dann_l0.slurm), scored by
scripts/inference/run_dann_diagonal_lastepoch.py. Optional: dann_rerun_fwd_w16 (lambda 1 rerun of a few weeks with today's code,
a reproduction / run-to-run-noise check). Metric and rows = p10 maintenance() (A5b): the evaluation rows (lab_labels_grid.eidx_dense),
macro-F1 over all 180 apps (absent app = 0), mean of weeks 41-52. Alignment gain = DANN - control, with a paired week bootstrap CI.
Output: results/anatomy/paper/p28_tls_dann_control.json
Run (CPU, ~1 min): python scripts/anatomy/p28_tls_dann_control.py
"""
import json
import os
import sys

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/analysis')
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
import lab_labels_grid as G  # noqa: E402
from anat_common import counts_from_labels, f1_from_counts  # noqa: E402

WEEKS = list(range(41, 53))
RUNS = {'static': 'results/inference/cesnet_mm_repro_w16_vanilla',
        'dann': 'results/inference_repro/dann_fwd_w16_lastepoch_diagonal',
        'control_l0': 'results/inference_repro/dann_l0_fwd_w16_lastepoch_diagonal',
        'dann_rerun': 'results/inference_repro/dann_rerun_fwd_w16_lastepoch_diagonal'}
OUT = f'{ROOT}/results/anatomy/paper/p28_tls_dann_control.json'


def week_f1(d, w):
    f = f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz'
    if not os.path.exists(f):
        return None
    z = np.load(f)
    t, p = z['true_labels'].astype(int), z['pred_labels'].astype(int)
    ev = G.eidx_dense(w)
    if len(t) != len(ev):
        t, p = t[ev], p[ev]
    return float(f1_from_counts(counts_from_labels(t, p))[0].mean())


def boot(d, n=10000, seed=0):
    r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    pw = {k: {w: week_f1(d, w) for w in WEEKS} for k, d in RUNS.items()}
    pw = {k: {w: v for w, v in d.items() if v is not None} for k, d in pw.items()}
    out = {'weeks': WEEKS, 'metric': 'macro-F1, eval rows (eidx_dense), 180 apps, absent=0', 'dirs': RUNS, 'seed': 42,
           'per_week': {k: {str(w): v for w, v in d.items()} for k, d in pw.items()},
           'last12_mean': {k: float(np.mean(list(d.values()))) for k, d in pw.items() if len(d) == len(WEEKS)}}
    pairs = {}
    for a, b in (('dann', 'control_l0'), ('dann', 'static'), ('control_l0', 'static')):
        if len(pw[a]) == len(pw[b]) == len(WEEKS):
            d = np.array([pw[a][w] - pw[b][w] for w in WEEKS])
            pairs[f'{a}-{b}'] = {'mean': float(d.mean()), 'ci95_week_boot': boot(d), 'n_weeks_pos': int((d > 0).sum())}
    out['paired'] = pairs
    rr = sorted(pw['dann_rerun'])
    if rr:
        d = np.array([pw['dann_rerun'][w] - pw['dann'][w] for w in rr])
        out['rerun_check'] = {'weeks': rr, 'rerun_minus_original': [float(x) for x in d], 'mean_abs': float(np.abs(d).mean())}
    json.dump(out, open(OUT, 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('last12_mean', 'paired')}, indent=1), out.get('rerun_check'))


if __name__ == '__main__':
    main()
