#!/usr/bin/env python
"""A3b: transition width on the SAME population as the paper's 1.9-week number.

The 1.9 weeks (e4_threshold_sweep.json, THR 0.15: 1.911; stored critic-A fits: 1.864)
is the median 10-90% logistic width over ALL degraded apps (drop > 0.15, step- and
ramp-winners together, all with finite widths). Same population on the new backbone,
with an app-bootstrap CI and the step/ramp split.
Output: results/anatomy/a3b_width_population.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402

rng = np.random.default_rng(0)
out = {}
for lab, f in (('old_backbone', 'results/critics/step_vs_ramp_fits.json'),
               ('new_backbone', 'figs_repro/step_vs_ramp_fits.json')):
    r = json.load(open(f'{ROOT}/{f}'))
    t = np.array([x['trans_weeks_10_90'] for x in r], float)
    s = np.array([x['step_wins'] for x in r])
    fin = np.isfinite(t)
    bs = np.median(t[fin][rng.integers(0, fin.sum(), (2000, fin.sum()))], axis=1)
    out[lab] = dict(fits=f, population='all degraded apps, drop > 0.15 (step + ramp), finite width',
                    n=int(fin.sum()), median=float(np.median(t[fin])),
                    ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    iqr=[float(np.percentile(t[fin], 25)), float(np.percentile(t[fin], 75))],
                    median_step=float(np.nanmedian(t[s])), median_ramp=float(np.nanmedian(t[~s])),
                    share_le_2wk=float((t[fin] <= 2).mean()), share_le_4wk=float((t[fin] <= 4).mean()))
    print(lab, {k: v for k, v in out[lab].items() if k != 'fits'})
jdump(out, f'{ROOT}/results/anatomy/a3b_width_population.json')
