#!/usr/bin/env python
"""P24: LAME and SAR (b13_robust_tta_tls.py) on CESNET-TLS-Year22 next to the static model, AdaBN and TENT (CPU).

Runs a1_adaptation_damage.py read-only exactly as p5_a1_paper.tls() (paper step rule gate_steps, count cache
results/anatomy/paper/cache, MM-w16 static and groups, rows 'all' = every row of the 10% weekly sample), with the method list
replaced by AdaBN, TENT (matched controls: same rows, batches and order; SAR adapts the same BN parameters as TENT on
batch statistics as AdaBN), LAME and SAR, and its output captured. Adds absolute weekly macro-F1 (mean F1 over apps present in
the week, weeks 17-52) and its final-quarter mean (weeks 41-52). Existing Sec. 6 rows are copied from a1_tls_v2.json.
Output: results/anatomy/paper/p24_tls_robust_tta.json. Run: python scripts/anatomy/p24_tls_robust_tta.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anat_common  # noqa: E402
from anat_common import ROOT, gate_steps, jdump, load_counts, f1_from_counts  # noqa: E402
import a1_adaptation_damage as A  # noqa: E402

_groups = A.groups_from_fits
A.groups_from_fits = lambda fits, thr: _groups(gate_steps(fits), thr)   # p5 paper step rule
P = f'{ROOT}/results/anatomy/paper'
METHODS = [('AdaBN (bs256)', 'results/inference_repro/week_16_bnstats', 'all'),
           ('TENT (bs64)', 'results/inference_repro/week_16_tent', 'all'),
           ('LAME', 'results/inference_repro/week_16_lame', 'all'),
           ('SAR', 'results/inference_repro/week_16_sar', 'all')]


def main():
    anat_common.CACHE_DIR = f'{P}/cache'
    cfg = A.BACKBONES['MM-w16']
    cfg['methods'] = METHODS
    A.BACKBONES = {'MM-w16': cfg}
    cap = {}
    A.jdump = lambda obj, path: cap.update(obj)
    A.write_md = lambda rep: None
    A.main()
    absf = {}
    for name, d in [('static', cfg['static'])] + [(n, d) for n, d, _ in METHODS]:
        cnt = load_counts(d, A.FWD)
        pw = {w: float(f1_from_counts(c)[0][c[3] > 0].mean()) for w, c in cnt.items()}
        fq = [pw[w] for w in sorted(A.FQ) if w in pw]
        absf[name] = dict(per_week=pw, n_weeks=len(pw), fq_mean=float(np.mean(fq)) if len(fq) == len(A.FQ) else None,
                          year_mean=float(np.mean(list(pw.values()))) if len(pw) == len(A.FWD) else None)
    old = json.load(open(f'{P}/a1_tls_v2.json'))['MM-w16']['methods']
    existing = {k: dict(fq_d_macroF1=v['fq'].get('d_macroF1'), fq_never_changed=v['fq'].get('stable'))
                for k, v in old.items()}
    jdump(dict(protocol=__doc__.split('\n')[2:8], a1=cap, abs_macroF1_present_apps=absf, existing_sec6=existing),
          f'{P}/p24_tls_robust_tta.json')
    for name, _, _ in METHODS:
        r = cap['MM-w16']['methods'][name]
        print(name, r['weeks'][:1], len(r['weeks']), 'FQ dmacro %+.4f' % r['fq']['d_macroF1'],
              'never-changed %+.4f %s' % (r['fq']['stable']['mean_dF1'], r['fq']['stable'].get('ci95')),
              'abs FQ', absf[name]['fq_mean'], flush=True)


if __name__ == '__main__':
    main()
