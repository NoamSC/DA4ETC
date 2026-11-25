#!/usr/bin/env python
"""Talk v3 item E: lambda-0 control of the week-1 DANN (B1) on the weeks that were trained: macro-F1 of static, DANN (lambda 1)
and DANN with lambda 0 (same retraining, target batches still through BatchNorm, no adversarial loss), and the split of DANN's
gain into retraining (lambda 0 - static) and alignment (lambda 1 - lambda 0), before vs after the week-10 exporter update.

Rows / metric = B1 (talk_assets/scripts/b1_week10_dann.py): the fixed ~10% scoring sample (week_1_vanilla embedding_indices),
macro-F1 over all 180 apps (absent app = 0); the three runs are asserted to score the same rows in the same order.
  static   results/inference_repro/week_1_vanilla (the paper's week-1 model)
  dann     talk_assets/data/b1_dann_w01_lastepoch (archive/exps/repro/dann_fwd_w01, last epoch)
  dann_l0  talk_assets/v3/data/e_dann_l0_lastepoch (talk_assets/v3/exps/dann_l0_fwd_w01, last epoch; inference =
           scripts/inference/run_dann_diagonal_lastepoch.py with the B1 arguments, job in REPORT.md)
Output: talk_assets/v3/data/e_dann_l0.json, e_dann_l0.csv
Run (repo root): python talk_assets/v3/scripts/e_score.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
from anat_common import counts_from_labels, f1_from_counts  # noqa: E402

RUNS = {'static': 'results/inference_repro/week_1_vanilla', 'dann': 'talk_assets/data/b1_dann_w01_lastepoch',
        'dann_l0': 'talk_assets/v3/data/e_dann_l0_lastepoch'}
rows = []
for w in range(2, 21):
    if not os.path.exists(f'{ROOT}/{RUNS["dann_l0"]}/WEEK-2022-{w:02d}.npz'):
        continue
    z0 = np.load(f'{ROOT}/{RUNS["static"]}/WEEK-2022-{w:02d}.npz')
    ev, t0 = z0['embedding_indices'], z0['true_labels']
    for n, d in RUNS.items():
        z = np.load(f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz')
        assert np.array_equal(z['true_labels'], t0), (n, w)
        t, p = z['true_labels'][ev].astype(int), z['pred_labels'][ev].astype(int)
        rows.append((w, n, float(f1_from_counts(counts_from_labels(t, p))[0].mean())))
df = pd.DataFrame(rows, columns=['week', 'method', 'macro_f1'])
df.to_csv(f'{ROOT}/talk_assets/v3/data/e_dann_l0.csv', index=False, float_format='%.6f')
pv = df.pivot(index='week', columns='method', values='macro_f1')
out = dict(weeks=[int(w) for w in pv.index], per_week={int(w): r.to_dict() for w, r in pv.iterrows()})
for tag, sel in (('before_w10', pv.index < 10), ('from_w10', pv.index >= 10)):
    q = pv[sel]
    if len(q):
        out[tag] = dict(weeks=[int(w) for w in q.index], static=float(q.static.mean()), dann=float(q.dann.mean()),
                        dann_l0=float(q.dann_l0.mean()), dann_minus_static=float((q.dann - q.static).mean()),
                        retraining_l0_minus_static=float((q.dann_l0 - q.static).mean()),
                        alignment_dann_minus_l0=float((q.dann - q.dann_l0).mean()))
json.dump(out, open(f'{ROOT}/talk_assets/v3/data/e_dann_l0.json', 'w'), indent=1)
print(pv.round(3).to_string())
print(json.dumps({k: v for k, v in out.items() if k in ('before_w10', 'from_w10')}, indent=1))
