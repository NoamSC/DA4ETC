#!/usr/bin/env python
"""Talk v3 item B: weekly F1 / precision / recall / flows of the 18 CESNET-QUICEXT-25 apps whose step falls in 2025-W08 (17 Feb
2025), static model (quic_data.SRC_RUN = source_final, trained on 2024-W41), every used week from the training week on.

Per-app numbers = the paper's per-app anatomy (Table 2, Fig. hero / examples / stepmap): the QUIC panel
results/anatomy/quic/panel_source_final.npz = confusion counts over the FULL test split of each week (re-validated against the
raw predictions, talk_assets/data/v_cache_checks.json). A week counts in the step fit if n_flows >= 30 (anat_common.N_PRESENT).
Excluded weeks (b1_anatomy.EXCL: 2024-W44, 2024-W50, 2025-W11 outages) are not scored and not listed.
Step fit = p30_hero_candidates.quic_anatomy() (anat_common.fit_all + gate; asserted == p1 Table 2 counts): step week, F1 level
before / after. The 18 apps are asserted to be exactly the gated step apps with step week 2025-W08 (p1 QUIC_cluster_apps).
Output: talk_assets/v3/data/google_w08_apps.csv, b_google_w08_apps.json; quicklook/b_google_w08_apps.png
Run (repo root): python talk_assets/v3/scripts/b_google_w08_apps.py
"""
import json
import sys

import numpy as np
import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
V3 = f'{ROOT}/talk_assets/v3'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
import p30_hero_candidates as H  # noqa: E402
import b1_anatomy as B  # noqa: E402
from anat_common import N_PRESENT  # noqa: E402

APPS = ['dns-doh', 'firebase-crashlytics', 'google-ads', 'google-authentication', 'google-autofill', 'google-calendar',
        'google-docs', 'google-drive', 'google-fonts', 'google-gstatic', 'google-imasdk', 'google-photos', 'google-play',
        'google-safebrowsing', 'google-translate', 'google-usercontent', 'google-www', 'youtube']
dates, Y, fits, st, classes, wk, nw = H.quic_anatomy()
w08 = sorted(classes[c] for c in st if wk(c) == '2025-W08')
assert w08 == sorted(APPS), (w08, APPS)
p1 = json.load(open(f'{ROOT}/results/anatomy/paper/p1_side_by_side.json'))['QUIC_cluster_apps']['gated']
assert sorted(p1) == sorted(APPS)
weeks, C, cls = B.panel(B.Q.SRC_RUN)
assert list(cls) == list(classes)
idx = {w: i for i, w in enumerate(weeks)}
use = [w for w in weeks if w >= '2024-W41' and w not in B.EXCL]
rows, meta = [], {}
for a in APPS:
    c = classes.index(a)
    f = fits[c]
    meta[a] = dict(step_week=wk(c), f1_before=f['step_pre'], f1_after=f['step_post'], f1_training_week=f['ref'],
                   drop=f['drop'], n_weeks_fitted=f['n_weeks'])
    for w in use:
        tp, fp, fn, nt = (float(x) for x in C[idx[w]][:, c])
        rows.append(dict(app=a, week=w, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0.0,
                         precision=tp / (tp + fp) if tp + fp > 0 else np.nan, recall=tp / nt if nt > 0 else np.nan,
                         n_flows=int(nt), in_fit=bool(nt >= N_PRESENT and w > '2024-W41'),
                         week_role='training' if w == '2024-W41' else 'forward', step_week=wk(c)))
df = pd.DataFrame(rows)
# the panel F1 must equal the series the paper's figures plot (quic_anatomy: present weeks only)
span = [w for w in weeks if w >= '2024-W41']               # = quic_anatomy's plotting weeks (EXCL weeks are NaN there)
for a in APPS:
    c = classes.index(a)
    d = df[(df.app == a) & (df.n_flows >= N_PRESENT)]
    ys = np.array([Y[c][span.index(w)] for w in d.week])
    assert np.allclose(d.f1.to_numpy(), ys), a
df.to_csv(f'{V3}/data/google_w08_apps.csv', index=False, float_format='%.6f')
json.dump(dict(apps=APPS, weeks=use, excluded=sorted(B.EXCL), fits=meta,
               source='results/anatomy/quic/panel_source_final.npz (full test split), fits p30_hero_candidates.quic_anatomy'),
          open(f'{V3}/data/b_google_w08_apps.json', 'w'), indent=1, default=float)
print(pd.DataFrame(meta).T[['step_week', 'f1_before', 'f1_after']].round(3).to_string())

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
fig, axs = plt.subplots(3, 6, figsize=(14, 6), sharex=True, sharey=True)
x = {w: i for i, w in enumerate(use)}
for ax, a in zip(axs.flat, APPS):
    d = df[(df.app == a) & (df.n_flows >= N_PRESENT)]
    ax.plot([x[w] for w in d.week], d.f1, '.-', lw=0.8)
    ax.axvline(x['2025-W08'], color='gray', ls=':')
    ax.set_title(a, fontsize=8)
    ax.set_ylim(0, 1.02)
for ax in axs[-1]:
    ax.set_xticks([0, x['2025-W08'], len(use) - 1], ['W41', 'W08', 'W22'], fontsize=7)
fig.tight_layout()
fig.savefig(f'{V3}/quicklook/b_google_w08_apps.png', dpi=110)
