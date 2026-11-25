#!/usr/bin/env python
"""Talk v3 item H: the "solution ladder" (from naive weekly retraining from scratch to the paper's 88%), every number from the
result files behind the paper's Fig. "repair" (p10_report_figs.repair / quic_repair), Fig. "prior" (p10 prior) and section D3
(QUIC recording schedules); only CESNET-QUICEXT-25 fine-tune at 5 flows x 1 session is new (talk_assets/v3/scripts/h_quic_ft.py).

Setup = Fig. "repair": mm-CESNET-v2; lab recordings (one session = client x destination network x day, widened if too few flows)
of every app, equal split, recorded in week t-1 for week t, accumulated; 3 seeds = 3 recording draws, shared by every head at a
budget; macro-F1 over the last 12 weeks on the paper's evaluation rows (TLS 180 apps, QUIC 50 apps; absent app = 0).
  TLS   last layer = results/critics_repro/lab_labels/points_dense_gpu/<PID>.json (GPU logistic-regression head);
        fine-tune = points_net/ft_ep16__<PID>.json; from scratch = points_net/scratch__<PID>.json; seeds s0-s2 (as Fig. repair).
        correction: none = fq_by_prior['none']; training-week prior = 'w16_frozen' (the paper's headline).
  QUIC  results/anatomy/quic/repair/refit_K<K>_S1_seed<s>_v2.json (last layer), scratch_K<K>_S1_seed<s>_lr1e-3.json,
        ft_K<K>_S1_seed<s>.json (K = 25, 100, max: paper; K = 5: talk_assets/v3/data/h_quic_ft); correction: none = 'none',
        training-week prior = 'src_frozen_unif_s' (the paper's QUIC convention, R4).
Fig. "prior" = results/anatomy/paper/p7_bbse_heldout.json (last layer refit on a held-out source split, so its values differ from
  Fig. "repair" by design, NUMBERS R5): none / estimated (bbse_fixed) / training week (frozen) / true mix (oracle); QUIC keys
  with _unif_s. std = fq_seed_std (QUIC 77k: 1 seed).
QUIC trigger = results/anatomy/quic/repair/schedules_summary.json (weekly29 vs causal5 vs even5; last layer, 5 flows/app, training-
  week prior, 3 seeds); total labels = labels_per_week x 30 forward weeks.
gap_closed (TLS) = (F1 - 0.6246) / (0.9161 - 0.6246) with the paper's exact anchors (corrected_anchor.json; the rounded 0.625 /
  0.916 change no value by more than 0.002).
Output: talk_assets/v3/data/solution_ladder.csv (dataset, config, budget, correction, macro_f1, std, gap_closed, minus_static,
        labels_per_week, n_seeds, source), h_solution_ladder.json (+ checks)
Run (repo root): python talk_assets/v3/scripts/h_solution_ladder.py
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
LL = f'{ROOT}/results/critics_repro/lab_labels'
QR = f'{ROOT}/results/anatomy/quic/repair'
V3 = f'{ROOT}/talk_assets/v3'
PID = 'all_equal_K{}_S{}_I1_L1_client-asn-day_none_shipped_gnone_mp_s{}'
anc = json.load(open(f'{LL}/corrected_anchor.json'))
ST, RT = anc['static_eval_rows'], anc['corrected_eval_rows']
QST = json.load(open(f'{ROOT}/results/anatomy/paper/p14_quic_uda.json'))['methods']['static']['last12_mean']
TLS, QUIC = 'CESNET-TLS-Year22', 'CESNET-QUICEXT-25'
rows, checks, missing = [], {}, []


def add(ds, config, budget, corr, vals, lpw, src, std=None):
    v = np.array(vals, float)
    m = float(v.mean())
    s = float(v.std(ddof=0)) if std is None else float(std)
    st = ST if ds == TLS else QST
    rows.append(dict(dataset=ds, config=config, budget=budget, correction=corr, macro_f1=m, std=s,
                     gap_closed=(m - ST) / (RT - ST) if ds == TLS else np.nan, minus_static=m - st,
                     labels_per_week=lpw, n_seeds=len(v), source=src))
    return m


def files(pattern, seeds=(0, 1, 2)):
    fs = [pattern.format(s=s) for s in seeds]
    ok = [f for f in fs if os.path.exists(f)]
    if len(ok) < len(fs):
        missing.append(pattern)
    return [json.load(open(f)) for f in ok]


# ---------------------------------------------------------------- references
add(TLS, 'static model (no update)', '0', '-', [ST], 0, 'corrected_anchor.json static_eval_rows')
add(TLS, 'weekly retraining, every flow labeled (ceiling)', 'all flows (~6.1M/wk)', '-', [RT], 6.1e6, 'corrected_anchor.json')
add(QUIC, 'static model (no update)', '0', '-', [QST], 0, 'p14_quic_uda.json static last12')

# ---------------------------------------------------------------- TLS ladder (Fig. repair files)
heads = [('train from scratch', 'points_net/scratch__'), ('retrain last layer', 'points_dense_gpu/'), ('fine-tune whole network', 'points_net/ft_ep16__')]
for K, S in ((5, 1), (25, 1), (100, 1), (1000, 1), (1000, 4)):
    for hname, pre in heads:
        if (K, S) == (1000, 4) and hname != 'train from scratch':
            continue
        js = files(f'{LL}/{pre}' + PID.format(K, S, '{s}') + '.json')
        if len(js) < 3:
            continue
        lpw = float(np.mean([j['labels_per_week'] for j in js]))
        for corr, key in (('none', 'none'), ('training-week prior', 'w16_frozen')):
            add(TLS, hname, f'{K}x{S}', corr, [j['fq_by_prior'][key] for j in js], lpw, f'{pre}{PID.format(K, S, "{0,1,2}")}.json [{key}]')

# ---------------------------------------------------------------- QUIC ladder
qheads = [('train from scratch', f'{QR}/scratch_K{{K}}_S1_seed{{s}}_lr1e-3.json'), ('retrain last layer', f'{QR}/refit_K{{K}}_S1_seed{{s}}_v2.json'),
          ('fine-tune whole network', f'{QR}/ft_K{{K}}_S1_seed{{s}}.json')]
for K in (5, 25, 100, 1000000):
    for hname, pat in qheads:
        p = pat.replace('{K}', str(K))
        if hname.startswith('fine-tune') and K == 5:
            p = f'{V3}/data/h_quic_ft/ft_K5_S1_seed{{s}}.json'
        js = files(p)
        js = [j for j in js if j.get('fq_by_prior')]
        if len(js) < 3:
            continue
        lpw = float(np.mean([j['labels_per_week'] for j in js]))
        for corr, key in (('none', 'none'), ('training-week prior', 'src_frozen_unif_s')):
            add(QUIC, hname, f'{"max" if K == 1000000 else K}x1', corr, [j['fq_by_prior'][key] for j in js], lpw,
                os.path.relpath(p, ROOT).replace('{s}', '{0,1,2}') + f' [{key}]')

# ---------------------------------------------------------------- Fig. "prior" (p7)
p7 = json.load(open(f'{ROOT}/results/anatomy/paper/p7_bbse_heldout.json'))
for key, ds, budget, sfx in (('tls_K5', TLS, '900/wk (5x1)', ''), ('tls_K100', TLS, '17k/wk (100x1)', ''), ('tls_K1000', TLS, '100k/wk (1000x1)', ''),
                             ('quic_K5', QUIC, '250/wk (5x1)', '_unif_s'), ('quic_K1000000', QUIC, '77k/wk (max x1)', '_unif_s')):
    r = p7[key]
    for corr, k in (('none', 'none'), ('estimated (BBSE)', 'bbse_fixed' + sfx), ('training-week prior', 'frozen' + sfx), ('true mix (oracle)', 'oracle' + sfx)):
        add(ds, 'Fig. prior: retrain last layer (held-out split, p7)', budget, corr, [r['fq'][k]], r['labels_per_week'],
            f'p7_bbse_heldout.json {key} fq[{k}]', std=r['fq_seed_std'].get(k, np.nan))
        rows[-1]['n_seeds'] = len(r['seeds'])

# ---------------------------------------------------------------- QUIC detector trigger (D3)
sch = json.load(open(f'{QR}/schedules_summary.json'))['rows']
for name, k in (('record every week', 'weekly29'), ('record only when the trigger fires', 'causal5'), ('even calendar, same number of weeks', 'even5')):
    r = sch[k]
    tot = float(np.mean(r['labels_per_week'])) * 30
    add(QUIC, f'trigger: {name} ({len(r["rec_weeks"])} recording weeks)', f'5x1, {tot:,.0f} labels total', 'training-week prior',
        r['fq'], float(np.mean(r['labels_per_week'])), f'schedules_summary.json {k} (rec weeks {",".join(r["rec_weeks"])})')

df = pd.DataFrame(rows)
df.to_csv(f'{V3}/data/solution_ladder.csv', index=False, float_format='%.6f')

# ---------------------------------------------------------------- checks against the paper (NUMBERS R1 / R4 / R5 / D3, fig_repair)
g = lambda ds, c, b, corr: float(df[(df.dataset == ds) & (df.config == c) & (df.budget == b) & (df.correction == corr)].macro_f1.iloc[0])  # noqa: E731
want = {('TLS last layer 5x1 prior', g(TLS, 'retrain last layer', '5x1', 'training-week prior')): 0.770,
        ('TLS scratch 1000x4 prior (88%)', g(TLS, 'train from scratch', '1000x4', 'training-week prior')): 0.880,
        ('TLS scratch 1000x1 prior (84%)', g(TLS, 'train from scratch', '1000x1', 'training-week prior')): 0.869,
        ('QUIC last layer 5x1 prior', g(QUIC, 'retrain last layer', '5x1', 'training-week prior')): 0.701,
        ('QUIC scratch 5x1 prior', g(QUIC, 'train from scratch', '5x1', 'training-week prior')): 0.463,
        ('QUIC ft max prior', g(QUIC, 'fine-tune whole network', 'maxx1', 'training-week prior')): 0.847,
        ('QUIC trigger causal', g(QUIC, 'trigger: record only when the trigger fires (5 recording weeks)', '5x1, 1,241 labels total', 'training-week prior')): 0.689}
for (name, got), ref in want.items():
    checks[name] = dict(ours=round(got, 4), paper=ref, ok=abs(round(got, 3) - ref) < 0.0015)
checks['TLS fine-tune 5x1 prior vs NUMBERS R1 table (0.782) / R6 (0.785)'] = round(g(TLS, 'fine-tune whole network', '5x1', 'training-week prior'), 4)
out = dict(anchors=dict(static=ST, ceiling=RT, quic_static=QST), checks=checks, missing=missing, n_rows=len(df))
json.dump(out, open(f'{V3}/data/h_solution_ladder.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(df.drop(columns=['source']).round(3).to_string(index=False))
print(json.dumps(out, indent=1))
