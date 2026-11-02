#!/usr/bin/env python
"""Anatomy statistics with the weeks 25-26 changepoint apps removed (as for the week-10
break in A3): step fraction, lost-F1 mass in steps, median width (all degraded; step apps),
THR 0.15, per panel. Apps whose step changepoint is 25 or 26 are removed from every count.
Output: results/anatomy/a4d_anatomy_without_cluster.json"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, fit_all, anatomy_stats, jdump  # noqa: E402
from a3_anatomy_robustness import from_cache, from_dir  # noqa: E402

out = {}
panels = {'MM-w16': lambda: from_cache('figs_repro/isolation_scores_cache.npz', 17),
          'FS-w16': lambda: from_dir('results/inference/fsnet_source16', 16, range(17, 53)),
          'MM-w1-c_postbreak': None,
          'MM-w16-old': lambda: from_cache('figs/isolation_w16/isolation_scores_cache.npz', 17)}
for k, fn in panels.items():
    if fn is None:
        continue
    W, F1, N, ref = fn()
    fits = fit_all(W, F1, N, ref)
    cl = {c for c, r in fits.items() if r['drop'] > 0.15 and r['step_wins'] and r['step_week'] in (25, 26)}
    base = anatomy_stats(fits, 0.15)
    wo = anatomy_stats({c: r for c, r in fits.items() if c not in cl}, 0.15)
    out[k] = dict(n_cluster_apps=len(cl), all=base, without_cluster=wo)
    print(k, len(cl), {x: round(base[x], 3) for x in ('step_fraction', 'lost_mass_share_step', 'median_width_all')},
          '->', {x: round(wo[x], 3) for x in ('step_fraction', 'lost_mass_share_step', 'median_width_all')}, wo['n_degraded'])
jdump(out, f'{ROOT}/results/anatomy/a4d_anatomy_without_cluster.json')
