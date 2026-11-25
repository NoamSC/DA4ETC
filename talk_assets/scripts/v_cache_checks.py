#!/usr/bin/env python
"""Talk validation: every cache the talk numbers or figures read is recomputed from the raw prediction files, all weeks.

  tls_isolation   figs_repro/isolation_scores_cache.npz (TLS per-app weekly F1, Ntrue, f1_ref; read by the anatomy fits:
                  Table 2, C1-C6, fig_hero, fig_stepmap) vs per-class F1 / true counts of
                  results/inference/cesnet_mm_repro_w16_vanilla/WEEK-2022-NN.npz (all rows of the 10% test sample), every
                  cached week, and f1_ref vs week 16.
  quic_panel      results/anatomy/quic/panel_source_final.npz (QUIC per-app confusion counts; built once, never refreshed;
                  read by the QUIC anatomy, C1-C6, fig_hero) vs counts recomputed from results/anatomy/quic/infer_source_final
                  with the same label join (b1_anatomy.panel logic), every week.
  maintenance     results/anatomy/cache/maintenance_tls_evalrows.json (Fig. 8 TLS lines; read by the slide fig_maintenance)
                  vs eval-row macro-F1 from each method's prediction files (a1_tls_v2.json dirs), every cached week.
  p14             results/anatomy/paper/p14_quic_uda.json per-week static / TENT / CoTTA vs talk_assets/data/b2_score.json
                  (recomputed from raw predictions) on the 16 weeks scored there.
Output: talk_assets/data/v_cache_checks.json (max abs differences; all_ok)
Run (CPU job): sbatch -J v_cache talk_assets/scripts/talk_cpu.slurm talk_assets/scripts/v_cache_checks.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path[:0] = [f'{ROOT}/scripts/anatomy', f'{ROOT}/scripts/analysis']
from anat_common import counts_from_labels, f1_from_counts, jdump  # noqa: E402
import b1_anatomy as B  # noqa: E402
from b7_uda_quic import QD, RUN, test_labels  # noqa: E402

out = {}
TOL = 1e-9

# ---------------------------------------------------------------- TLS isolation cache
cz = np.load(f'{ROOT}/figs_repro/isolation_scores_cache.npz', allow_pickle=True)
D = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
r = dict(weeks=[], max_abs_f1=0.0, max_abs_ntrue=0, f1_nan_mismatch=0)
for i, w in enumerate(cz['week_nums']):
    z = np.load(f'{D}/WEEK-2022-{int(w):02d}.npz')
    c = counts_from_labels(z['true_labels'].astype(int), z['pred_labels'].astype(int))
    f, nt = f1_from_counts(c)[0], c[3]
    fc = cz['F1_true'][i]
    both = np.isfinite(fc)
    r['f1_nan_mismatch'] += int((~both & (nt > 0)).sum())
    r['max_abs_f1'] = max(r['max_abs_f1'], float(np.max(np.abs(f[both] - fc[both]))) if both.any() else 0.0)
    r['max_abs_ntrue'] = max(r['max_abs_ntrue'], int(np.max(np.abs(nt - cz['Ntrue'][i]))))
    r['weeks'].append(int(w))
z = np.load(f'{D}/WEEK-2022-16.npz')
fr = f1_from_counts(counts_from_labels(z['true_labels'].astype(int), z['pred_labels'].astype(int)))[0]
m = np.isfinite(cz['f1_ref'])
r['ref_max_abs'] = float(np.max(np.abs(fr[m] - cz['f1_ref'][m])))
r['ref_nan'] = int((~m).sum())
r['ok'] = r['max_abs_f1'] < TOL and r['max_abs_ntrue'] == 0 and r['ref_max_abs'] < TOL and r['f1_nan_mismatch'] == 0
out['tls_isolation'] = r
print('tls_isolation', {k: v for k, v in r.items() if k != 'weeks'}, flush=True)

# ---------------------------------------------------------------- QUIC panel cache
pz = np.load(f'{QD}/panel_{RUN}.npz', allow_pickle=True)
d = f'{QD}/infer_{RUN}'
weeks = sorted(f[:-4] for f in os.listdir(d) if f.endswith('.npz'))
r = dict(weeks_cache=len(pz['weeks']), weeks_infer=len(weeks), same_weeks=list(pz['weeks']) == weeks, max_abs_count=0,
         infer_newer_than_panel=[w for w in weeks if os.path.getmtime(f'{d}/{w}.npz') > os.path.getmtime(f'{QD}/panel_{RUN}.npz')])
classes = list(pz['classes'])
for i, w in enumerate(pz['weeks']):
    z = np.load(f'{d}/{w}.npz')
    assert list(z['classes']) == classes
    c2i = {c: k for k, c in enumerate(classes)}
    app = pd.Series(z['rowkey']).map(test_labels(w))
    keep = app.isin(c2i).to_numpy()
    C = B.counts(z['pred'][keep].astype(int), app[keep].map(c2i).to_numpy(), len(classes))
    r['max_abs_count'] = max(r['max_abs_count'], int(np.max(np.abs(C - pz['C'][i]))))
r['ok'] = r['same_weeks'] and r['max_abs_count'] == 0
out['quic_panel'] = r
print('quic_panel', r, flush=True)

# ---------------------------------------------------------------- maintenance cache (Fig. 8 TLS lines)
import lab_labels_grid as G  # noqa: E402
a1 = json.load(open(f'{ROOT}/results/anatomy/paper/a1_tls_v2.json'))['MM-w16']
dirs = {'static (no update)': a1['static']}
for name, key in (('AdaBN', 'AdaBN (bs256)'), ('TENT', 'TENT (bs64)'), ('CoTTA', 'CoTTA (bs64)'), ('Self-training', 'Self-training'),
                  ('UniAlign', 'UniAlign'), ('DroidEvolver++', 'DroidEvolver++'), ('Proteus', 'Proteus (35/36 wk; wk 17 diverged)'),
                  ('DANN', 'DANN last epoch (label-free, Agent-1 P1)')):
    dirs[name] = a1['methods'][key]['dir']
mc = json.load(open(f'{ROOT}/results/anatomy/cache/maintenance_tls_evalrows.json'))
r = {}
for name, dd in dirs.items():
    mx, n = 0.0, 0
    for w, v in mc[name].items():
        z = np.load(f'{ROOT}/{dd}/WEEK-2022-{int(w):02d}.npz')
        t, p = z['true_labels'].astype(int), z['pred_labels'].astype(int)
        ev = G.eidx_dense(int(w))
        if len(t) != len(ev):
            t, p = t[ev], p[ev]
        mx = max(mx, abs(float(f1_from_counts(counts_from_labels(t, p))[0].mean()) - v))
        n += 1
    r[name] = dict(weeks=n, max_abs=mx)
out['maintenance'] = dict(methods=r, ok=all(v['max_abs'] < TOL for v in r.values()))
print('maintenance', out['maintenance'], flush=True)

# ---------------------------------------------------------------- p14 per-week vs raw recomputation (b2_score)
p14 = json.load(open(f'{ROOT}/results/anatomy/paper/p14_quic_uda.json'))['methods']
b2 = json.load(open(f'{ROOT}/talk_assets/data/b2_score.json'))['per_week']
r = {}
for k, n in (('static', 'static'), ('tent', 'paper TENT (bs64)'), ('cotta', 'paper CoTTA (bs64)')):
    r[k] = float(max(abs(p14[k]['per_week'][w] - v) for w, v in b2[n].items()))
out['p14'] = dict(max_abs=r, ok=all(v < TOL for v in r.values()))
print('p14', out['p14'], flush=True)
out['all_ok'] = all(out[k]['ok'] for k in ('tls_isolation', 'quic_panel', 'maintenance', 'p14'))
jdump(out, f'{ROOT}/talk_assets/data/v_cache_checks.json')
print('all_ok', out['all_ok'])
