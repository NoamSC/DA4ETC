#!/usr/bin/env python
"""Talk B4: TENT and CoTTA on CESNET-TLS-Year22 at batch 256 vs the paper setting (batch 64), weeks 41-52 (the paper's last 12
weeks), scored as Fig. 8 / Sec. 6: the week-16 model, the evaluation rows (fixed 10% sample, lab_labels_grid.eidx_dense),
macro-F1 over all 180 apps (absent app = 0), from the prediction files.

Runs (all start from exps/cesnet_mm_repro_w16_nw2 WEEK-2022-16, reset every week, 10% test sample, seed 42 seeded shuffle):
  static           results/inference/cesnet_mm_repro_w16_vanilla
  paper TENT/CoTTA results/inference_repro/week_16_{tent,cotta} (batch 64; slurm_files/run_inference_tent.slurm,
                   slurm_files/repro/cotta_w16.slurm)
  paper AdaBN      results/inference_repro/week_16_bnstats (batch 256)
  TENT/CoTTA 256   talk_assets/data/b4_tls_tta/{tent,cotta}_bs256: run_inference.py with the paper runs' arguments and
                   --batch_size 256 (the loader's seeded shuffle gives the same row order at any batch size; asserted here)
Output: talk_assets/data/b4_tls_tta_score.json
Run (repo root): python talk_assets/scripts/b4_tls_tta_score.py
"""
import json
import os
import sys

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path[:0] = [f'{ROOT}/scripts/anatomy', f'{ROOT}/scripts/analysis']
from anat_common import counts_from_labels, f1_from_counts, jdump  # noqa: E402
import lab_labels_grid as G  # noqa: E402

RUNS = {'static': 'results/inference/cesnet_mm_repro_w16_vanilla', 'paper TENT (bs64)': 'results/inference_repro/week_16_tent',
        'paper CoTTA (bs64)': 'results/inference_repro/week_16_cotta', 'paper AdaBN (bs256)': 'results/inference_repro/week_16_bnstats',
        'TENT bs256': 'talk_assets/data/b4_tls_tta/tent_bs256', 'CoTTA bs256': 'talk_assets/data/b4_tls_tta/cotta_bs256'}
W = range(41, 53)
pw = {n: {} for n in RUNS}
for w in W:
    t0 = np.load(f'{ROOT}/{RUNS["static"]}/WEEK-2022-{w:02d}.npz')['true_labels']
    ev = G.eidx_dense(w)
    for n, d in RUNS.items():
        f = f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz'
        if not os.path.exists(f):
            continue
        z = np.load(f)
        assert np.array_equal(z['true_labels'], t0), (n, w, 'row order differs from static')
        t, p = z['true_labels'][ev].astype(int), z['pred_labels'][ev].astype(int)
        pw[n][w] = float(f1_from_counts(counts_from_labels(t, p))[0].mean())
out = dict(weeks=list(W), per_week=pw, summary={})
st = np.mean([pw['static'][w] for w in W])
for n, v in pw.items():
    if len(v) == len(W):
        m = float(np.mean([v[w] for w in W]))
        out['summary'][n] = dict(macro_f1=m, minus_static=m - st, weeks_below_static=sum(v[w] < pw['static'][w] for w in W))
        print(f"{n:22s} {m:.3f} ({m - st:+.3f})  below static in {out['summary'][n]['weeks_below_static']} of 12 weeks")
    else:
        print(f'{n:22s} {len(v)} of 12 weeks done')
jdump(out, f'{ROOT}/talk_assets/data/b4_tls_tta_score.json')
