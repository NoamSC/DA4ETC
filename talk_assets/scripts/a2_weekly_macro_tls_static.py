#!/usr/bin/env python
"""Talk A2: the static model's weekly macro-F1 on CESNET-TLS-Year22, weeks 17-52 = the black line of paper Fig. 8
(fig_maintenance, scripts/anatomy/p10_report_figs.py maintenance()): week-16 model, evaluation rows (fixed 10% sample,
lab_labels_grid.eidx_dense), macro over all 180 apps (absent app = 0). Recomputed from the prediction files and checked
against the cache the figure reads (results/anatomy/cache/maintenance_tls_evalrows.json, key 'static (no update)').
Output: talk_assets/weekly_macro_f1_tls_static.csv (week, macro_f1); prints the values as a Python list.
Run (repo root): python talk_assets/scripts/a2_weekly_macro_tls_static.py
"""
import json
import sys

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path[:0] = [f'{ROOT}/scripts/anatomy', f'{ROOT}/scripts/analysis']
from anat_common import counts_from_labels, f1_from_counts  # noqa: E402
import lab_labels_grid as G  # noqa: E402

d = json.load(open(f'{ROOT}/results/anatomy/paper/a1_tls_v2.json'))['MM-w16']['static']
cache = json.load(open(f'{ROOT}/results/anatomy/cache/maintenance_tls_evalrows.json'))['static (no update)']
rows = []
for w in range(17, 53):
    z = np.load(f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz')
    t, p = z['true_labels'].astype(int), z['pred_labels'].astype(int)
    ev = G.eidx_dense(w)
    t, p = t[ev], p[ev]
    m = float(f1_from_counts(counts_from_labels(t, p))[0].mean())
    assert abs(m - cache[str(w)]) < 1e-12, (w, m, cache[str(w)])
    rows.append((w, m))
with open(f'{ROOT}/talk_assets/weekly_macro_f1_tls_static.csv', 'w') as f:
    f.write('week,macro_f1\n')
    for w, m in rows:
        f.write(f'{w},{m:.4f}\n')
print('weeks =', [w for w, _ in rows])
print('macro_f1 =', [round(m, 4) for _, m in rows])
print('mean weeks 41-52 =', round(float(np.mean([m for w, m in rows if w >= 41])), 4))
