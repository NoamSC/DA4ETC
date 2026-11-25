#!/usr/bin/env python
"""Talk v3 item A.3: weekly macro-F1 of every line of the paper's adaptation figure (Fig. "maint", p10_report_figs.maintenance)
plus the weekly-retraining oracle on every scored week, both datasets. Every value is recomputed from prediction files (no
cache) and checked against the data the paper figure reads.

TLS (CESNET-TLS-Year22, week-16 model, weeks 17-52): Fig. 8 rows = the fixed 10% evaluation rows (lab_labels_grid.eidx_dense),
  macro-F1 over all 180 apps (absent app = 0). Methods: a1_tls_v2.json dirs, exactly the p10 list. Check: equals
  results/anatomy/cache/maintenance_tls_evalrows.json (the figure's values; itself validated, talk_assets/data/v_cache_checks.json).
  oracle = weekly retraining with every flow labeled: model trained on week w's train split (checkpoint on a 5% split of it),
  scored on week w's test split. Weeks 41-52 = the paper's stored predictions (results/inference_repro/valtrain/
  weekly_retrain_diagonal; = corrected_anchor.json, asserted); weeks 17-40 = talk_assets/v3/data/a_tls_oracle_infer (same models
  exps/repro/weekly_retrain_valtrain, same inference; week 33 retrained, the original run crashed at epoch 71). The re-inferred
  weeks 41-52 are compared with the stored ones (oracle_check).
QUIC (CESNET-QUICEXT-25, source_final 2024-W41, the 30 forward weeks): Fig. "maint" rows = the repair-pool rows (source
  embedding_indices, 50-app rows), macro-F1 over all 50 apps (p14_quic_uda.py logic). Methods: p14 METHODS dirs. Check: equals
  results/anatomy/paper/p14_quic_uda.json per_week. oracle = weekly retraining (b1_train_source.py --tag retrain: trained on week
  w's train split, checkpoint on 10% of it, scored on week w; results/anatomy/quic/infer_retrain_<w>); final quarter asserted
  = quic/repair/anchors.json retrain_pool. oracle_finetune = R4 "fine-tune, every labeled flow" (b1_repair ft K=max,
  src_frozen_unif_s prior; lag-1 accumulated recordings): mean over the seeds present per week; last 12 weeks =
  results/anatomy/quic/repair/ft_K1000000_S1_seed{0,1,2}.json (paper 0.847), earlier weeks talk_assets/v3/data/a_quic_ft.
PLACEHOLDER: a missing TLS oracle week between two present ones (week 33 until its retrain finishes) is filled with the mean of
  its neighbours and flagged in the extra column interpolated (True) and in a_maint_summary.json; it disappears on the rerun.
Output: talk_assets/v3/data/maint_tls.csv (week, method, macro_f1, interpolated), maint_quic.csv (week, method, macro_f1), a_maint_summary.json,
        talk_assets/v3/quicklook/a_maint.png
Run (repo root): python talk_assets/v3/scripts/a_export_maint.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
V3 = f'{ROOT}/talk_assets/v3'
sys.path[:0] = [f'{ROOT}/scripts/anatomy', f'{ROOT}/scripts/analysis']
from anat_common import counts_from_labels, f1_from_counts  # noqa: E402
import lab_labels_grid as G  # noqa: E402

summ = {}


def tls_macro(d, w):
    f = f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz' if not d.startswith('/') else f'{d}/WEEK-2022-{w:02d}.npz'
    if not os.path.exists(f):
        return None, None
    z = np.load(f)
    t, p = z['true_labels'].astype(int), z['pred_labels'].astype(int)
    ev = G.eidx_dense(w)
    if len(t) != len(ev):
        t, p = t[ev], p[ev]
    return float(f1_from_counts(counts_from_labels(t, p))[0].mean()), p


# ---------------------------------------------------------------- TLS
a1 = json.load(open(f'{ROOT}/results/anatomy/paper/a1_tls_v2.json'))['MM-w16']
TM = [('static', a1['static'])] + [(n, a1['methods'][k]['dir']) for n, k in (
    ('AdaBN', 'AdaBN (bs256)'), ('TENT', 'TENT (bs64)'), ('CoTTA', 'CoTTA (bs64)'), ('Self-training', 'Self-training'),
    ('UniAlign', 'UniAlign'), ('DroidEvolver++', 'DroidEvolver++'), ('Proteus', 'Proteus (35/36 wk; wk 17 diverged)'),
    ('DANN', 'DANN last epoch (label-free, Agent-1 P1)'))]
cache = json.load(open(f'{ROOT}/results/anatomy/cache/maintenance_tls_evalrows.json'))
cname = {'static': 'static (no update)'}
rows, chk = [], {}
for name, d in TM:
    mx = 0.0
    for w in range(17, 53):
        v, _ = tls_macro(d, w)
        if v is None:
            continue
        c = cache[cname.get(name, name)][str(w)]
        mx = max(mx, abs(v - c))
        rows.append((w, name, v))
    chk[name] = mx
assert max(chk.values()) < 1e-12, chk
anc = json.load(open(f'{ROOT}/results/critics_repro/lab_labels/corrected_anchor.json'))
stored = 'results/inference_repro/valtrain/weekly_retrain_diagonal'
new = f'{V3}/data/a_tls_oracle_infer/weekly_retrain_diagonal'
oc = {}
for w in range(17, 53):
    if w >= 41:
        v, ps = tls_macro(stored, w)
        assert abs(v - anc['per_week'][str(w)]['corrected_eval']) < 1e-6, w
        rows.append((w, 'oracle', v))
        vn, pn = tls_macro(new, w)
        if vn is not None:
            oc[w] = dict(stored=v, reinferred=vn, pred_agree_eval_rows=float((ps == pn).mean()))
    else:
        v, _ = tls_macro(new, w)
        if v is not None:
            rows.append((w, 'oracle', v))
tls = pd.DataFrame(rows, columns=['week', 'method', 'macro_f1'])
tls['interpolated'] = False
# PLACEHOLDER (user, 25 Nov): a TLS oracle week whose retrained model is not finished yet (week 33) gets the linear interpolation
# of its two neighbours, flagged interpolated=True; it is replaced automatically once the real prediction file exists.
have = set(tls[tls.method == 'oracle'].week)
interp = []
for w in range(18, 52):
    if w not in have and w - 1 in have and w + 1 in have:
        o = tls[tls.method == 'oracle'].set_index('week').macro_f1
        tls.loc[len(tls)] = (w, 'oracle', float((o[w - 1] + o[w + 1]) / 2), True)
        interp.append(w)
tls = tls.sort_values(['method', 'week']).reset_index(drop=True)
tls.to_csv(f'{V3}/data/maint_tls.csv', index=False, float_format='%.6f')
pv = tls.pivot(index='week', columns='method', values='macro_f1')
summ['tls'] = dict(check_vs_figure_cache_max_abs=chk, oracle_interpolated_placeholder_weeks=interp,
                   oracle_weeks=sorted(int(w) for w in pv['oracle'].dropna().index if w not in interp),
                   oracle_mean_41_52=float(pv.loc[41:52, 'oracle'].mean()), paper_oracle_41_52=anc['corrected_eval_rows'],
                   oracle_mean_17_52=float(pv['oracle'].mean()) if pv['oracle'].notna().sum() == 36 else None,
                   oracle_mean_17_52_is_with_placeholder=bool(interp),
                   static_mean_41_52=float(pv.loc[41:52, 'static'].mean()), oracle_check_41_52=oc,
                   last12_means={m: float(pv.loc[41:52, m].mean()) for m in pv.columns if pv.loc[41:52, m].notna().all()})

# ---------------------------------------------------------------- QUIC
from b7_uda_quic import QD, RUN, forward_weeks, test_labels  # noqa: E402
from p14_quic_uda import METHODS, align  # noqa: E402
p14 = json.load(open(f'{ROOT}/results/anatomy/paper/p14_quic_uda.json'))['methods']
fw, fq = forward_weeks(), json.load(open(f'{QD}/fq_weeks.json'))
classes = json.load(open(f'{QD}/{RUN}/classes.json'))['classes']
c2i = {c: i for i, c in enumerate(classes)}
QN = {'static': 'static', 'adabn': 'AdaBN', 'tent': 'TENT', 'cotta': 'CoTTA', 'selftrain': 'Self-training', 'unialign': 'UniAlign',
      'droidevolver': 'DroidEvolver++', 'proteus': 'Proteus', 'dann': 'DANN'}
anchors = json.load(open(f'{QD}/repair/anchors.json'))['per_week']
rows, chk = [], {k: 0.0 for k in QN}
for w in fw:
    z = np.load(f'{QD}/infer_{RUN}/{w}.npz')
    ei = z['embedding_indices']
    app = pd.Series(z['rowkey'][ei]).map(test_labels(w))
    k = app.isin(c2i).to_numpy()
    r, rk, true = ei[k], z['rowkey'][ei][k], app[k].map(c2i).to_numpy().astype(np.int64)
    C = len(classes)

    def mf(p):          # as p14: an uncovered row (-1) counts as wrong (extra class C), macro over the 50 apps
        c = counts_from_labels(true, np.where(p >= 0, p, C), C + 1)[:, :C]
        return float(f1_from_counts(c)[0].mean())
    for key, name in QN.items():
        if key == 'static':
            pred = z['pred'][r].astype(np.int64)
        else:
            f = f'{QD}/{METHODS[key]}/{w}.npz'
            if not os.path.exists(f):
                continue
            pred = align(np.load(f), r, rk)
        v = mf(pred)
        ref = p14[key]['per_week'].get(w)
        assert ref is not None, (key, w)
        chk[key] = max(chk[key], abs(v - ref))
        rows.append((w, name, v))
    f = f'{QD}/infer_retrain_{w}/{w}.npz'
    if os.path.exists(f):
        y = np.load(f)
        assert list(y['classes']) == classes
        pred = align(y, r, rk)
        assert (pred >= 0).all()
        v = mf(pred)
        if w in fq:
            assert abs(v - anchors[w]['retrain_pool']) < 1e-6, (w, v, anchors[w]['retrain_pool'])
        rows.append((w, 'oracle', v))
assert max(chk.values()) < 1e-12, chk
qdf = pd.DataFrame(rows, columns=['week', 'method', 'macro_f1'])
for key, name in QN.items():
    assert sorted(qdf[qdf.method == name].week) == sorted(p14[key]['per_week']), (key, 'weeks differ from p14')
ftv, ftn = {}, {}
for s in range(3):
    for src in (f'{QD}/repair/ft_K1000000_S1_seed{s}.json', f'{V3}/data/a_quic_ft/ft_K1000000_S1_seed{s}.json'):
        if os.path.exists(src):
            for w, e in json.load(open(src))['per_week'].items():
                if src.startswith(V3) and w in fq:       # the rerun of a final-quarter week is a check, not a value
                    continue
                ftv.setdefault(w, []).append(e['f1']['src_frozen_unif_s'])
for w in fw:
    if w in ftv:
        rows.append((w, 'oracle_finetune', float(np.mean(ftv[w]))))
        ftn[w] = len(ftv[w])
quic = pd.DataFrame(rows, columns=['week', 'method', 'macro_f1'])
quic.to_csv(f'{V3}/data/maint_quic.csv', index=False, float_format='%.6f')
pq_ = quic.pivot(index='week', columns='method', values='macro_f1')
ftchk = {}
for s in range(3):
    p, q = f'{QD}/repair/ft_K1000000_S1_seed{s}.json', f'{V3}/data/a_quic_ft/ft_K1000000_S1_seed{s}.json'
    if os.path.exists(q):
        a_, b_ = json.load(open(p))['per_week'], json.load(open(q))['per_week']
        ftchk[s] = {w: dict(stored=a_[w]['f1']['src_frozen_unif_s'], rerun=b_[w]['f1']['src_frozen_unif_s']) for w in b_ if w in a_}
summ['quic'] = dict(check_vs_p14_max_abs=chk, oracle_weeks=list(pq_['oracle'].dropna().index),
                    oracle_mean_last12=float(pq_.loc[fq, 'oracle'].mean()), paper_retrain_last12_p31=0.6543565282294189,
                    oracle_mean_year=float(pq_['oracle'].mean()), static_mean_last12=float(pq_.loc[fq, 'static'].mean()),
                    oracle_finetune_mean_last12=float(pq_.loc[fq, 'oracle_finetune'].mean()) if 'oracle_finetune' in pq_ else None,
                    paper_finetune_last12=0.847, oracle_finetune_seeds_per_week=ftn, oracle_finetune_rerun_check=ftchk,
                    last12_means={m: float(pq_.loc[fq, m].mean()) for m in pq_.columns if pq_.loc[fq, m].notna().all()})
json.dump(summ, open(f'{V3}/data/a_maint_summary.json', 'w'), indent=1)
print(json.dumps({k: {a: b for a, b in v.items() if a not in ('oracle_check_41_52', 'oracle_finetune_rerun_check')} for k, v in summ.items()},
                 indent=1, default=str))

# ---------------------------------------------------------------- quick look
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a_, df, title in ((ax, pv, 'CESNET-TLS-Year22 (week 16 model)'), (bx, pq_, 'CESNET-QUICEXT-25 (2024-W41 model)')):
    x = list(range(len(df.index)))
    for m in df.columns:
        st = dict(color='k', lw=2) if m == 'static' else dict(color='gray', lw=2, ls='--') if m == 'oracle' else \
            dict(color='tab:green', lw=2, ls=':') if m == 'oracle_finetune' else dict(lw=0.8, alpha=0.7)
        a_.plot(x, df[m].values, label=m, **st)
        if m == 'oracle' and a_ is ax and interp:
            for w in interp:
                a_.plot([list(df.index).index(w)], [df.loc[w, m]], 'o', mfc='white', mec='gray', ms=6)
                a_.annotate('interpolated\n(placeholder)', (list(df.index).index(w), df.loc[w, m]), xytext=(0, -28),
                            textcoords='offset points', ha='center', fontsize=7, color='gray')
    a_.set_xticks(x[::4])
    a_.set_xticklabels([str(i) for i in df.index[::4]], rotation=45, fontsize=8)
    a_.set_title(title, fontsize=10)
    a_.grid(alpha=0.3)
ax.set_ylabel('macro-F1')
ax.set_ylim(0.1, 1.0)
bx.legend(fontsize=7, ncol=2, loc='lower left')
fig.tight_layout()
fig.savefig(f'{V3}/quicklook/a_maint.png', dpi=120)
print('wrote quicklook/a_maint.png')
