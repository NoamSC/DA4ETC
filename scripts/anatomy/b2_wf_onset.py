#!/usr/bin/env python
"""B2: Tor website fingerprinting (TemporalDrift) - onset timing only (no step/ramp fit:
6 snapshots are too few for a changepoint fit; user decision 2026-10-23).
Frozen day-0 model (results/inference_repro/wf_day0_vanilla). Per website: F1 at day 0
(valid split) and at days 14/30/90/150/270; onset = first snapshot whose F1 is more
than THR below the day-0 F1 (same drop rule as CESNET), sites with >= 20 flows in every
snapshot. Reports the onset histogram (asynchrony), the share never dropping, and the
share that recover after onset (F1 back within THR of day 0 at the last snapshot).
Output: results/anatomy/b2_wf_onset.{json,md}"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402

D = f'{ROOT}/results/inference_repro/wf_day0_vanilla'
SNAPS = ['day14', 'day30', 'day90', 'day150', 'day270']
NC = 102


def f1n(split):
    z = np.load(f'{D}/{split}.npz')
    t, p = z['true_labels'], z['pred_labels']
    tp = np.bincount(t[t == p], minlength=NC)[:NC].astype(float)
    npred = np.bincount(p, minlength=NC)[:NC]
    nt = np.bincount(t, minlength=NC)[:NC]
    den = tp + npred + nt
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), np.nan), nt


ref, nref = f1n('valid')
F = np.stack([f1n(s)[0] for s in SNAPS])
N = np.stack([f1n(s)[1] for s in SNAPS])
ok = (N >= 20).all(0) & (nref >= 10)
out = {}
for thr in (0.10, 0.15, 0.20):
    drop = (ref[None, :] - F) > thr
    onset = np.where(drop.any(0), drop.argmax(0), -1)
    hist = {s: int(((onset == i) & ok).sum()) for i, s in enumerate(SNAPS)}
    never = int(((onset == -1) & ok).sum())
    rec = int(((onset >= 0) & ok & ((ref - F[-1]) <= thr)).sum())
    out[str(thr)] = dict(n_sites=int(ok.sum()), onset_hist=hist, never=never, recovered_by_day270=rec)
    print(thr, out[str(thr)])
jdump(out, f'{ROOT}/results/anatomy/b2_wf_onset.json')
L = ['# B2 Tor WF: per-site F1 drop onset (frozen day-0 model; auto-generated)', '',
     '| drop cutoff | sites | first drop at day 14 / 30 / 90 / 150 / 270 | never drop | recovered by day 270 |', '|---|---|---|---|---|']
for k, v in out.items():
    L.append(f"| {k} | {v['n_sites']} | {' / '.join(str(v['onset_hist'][s]) for s in SNAPS)} | {v['never']} | {v['recovered_by_day270']} |")
open(f'{ROOT}/results/anatomy/b2_wf_onset.md', 'w').write('\n'.join(L) + '\n')
