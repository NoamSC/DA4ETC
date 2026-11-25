#!/usr/bin/env python
"""Talk v3 item I: what does NOT work, one row per idea, with its number and the reference it fails to beat.

Values: (a) recomputed talk data (talk_assets/v3/data/maint_*.csv, solution_ladder.csv; talk_assets/data/b2_score.json,
b4_tls_tta_score.json), read here; (b) copied from docs/NUMBERS.md, the paper's single number source, whose sections name the
producing result file (section given in 'source'). Last-12-week macro-F1 unless the row says otherwise; static TLS 0.625,
QUIC 0.655; TLS gap closed = (F1 - 0.6246) / (0.9161 - 0.6246).
Output: talk_assets/v3/data/what_does_not_work.csv (area, dataset, idea, result, value, reference, reference_value, source)
Run (repo root): python talk_assets/v3/scripts/i_not_working.py
"""
import json

import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
V3 = f'{ROOT}/talk_assets/v3/data'
TLS, QUIC = 'CESNET-TLS-Year22', 'CESNET-QUICEXT-25'
rows = []


def add(area, ds, idea, result, value, reference, ref_value, source):
    rows.append(dict(area=area, dataset=ds, idea=idea, result=result, value=value, reference=reference,
                     reference_value=ref_value, source=source))


# ---------------------------------------------------------------- 1. detecting which apps change (label-free)
A = 'detect which apps change'
add(A, TLS, 'share-shift detector (top 18 apps/wk)', 'precision of flags (share of flags on apps that stepped within 4 wk)', 0.15,
    'chance', 0.05, 'NUMBERS D1')
add(A, TLS, 'share-shift detector (top 18 apps/wk)', 'flags in the 3 weeks BEFORE a step (early warning)', 0.24, 'chance', 0.27, 'NUMBERS D1')
add(A, QUIC, 'share-shift detector (> 0.3)', 'flags in the 3 weeks BEFORE a step (early warning)', 0.39, 'chance', 0.45, 'NUMBERS D1')
add(A, TLS, 'confidence-drop detector (> 0.05)', 'precision of flags', 0.23, 'chance', 0.05, 'NUMBERS D1')
add(A, TLS, 'confidence-drop detector (> 0.05)', 'flags in the 3 weeks before a step (slightly above chance; median lag 0)', 0.33,
    'chance', 0.21, 'NUMBERS D1')
add(A, TLS, 'stronger scores: energy / conformal credibility / packet-size KS (13 flags/wk)', 'precision of flags', '0.20 / 0.17 / 0.13',
    'confidence drop', 0.23, 'NUMBERS D4')
add(A, TLS, 'predict which apps will step from fragility to padding (+64/+144 B)', 'AUC', 0.56, 'chance', 0.50, 'NUMBERS A3d')
add(A, QUIC, 'predict which apps will step from fragility to padding', 'AUC', 0.47, 'chance', 0.50, 'NUMBERS A3d')

# ---------------------------------------------------------------- 2. using detection to decide what / when to label
A = 'targeted labeling'
add(A, TLS, 'label only the apps a label-free detector flags (~138 apps/wk, K=5, last layer)', 'macro-F1', 0.744,
    'record every app equally (K=5)', 0.770, 'NUMBERS R1 (loses at every K 5-1000 by 0.021-0.027)')
add(A, TLS, 'boost labels to apps that stepped, WITH hindsight (oracle; half the budget)', 'macro-F1 minus equal split (K=5/25/100, last layer)',
    '-0.001 / -0.002 / -0.002', 'equal split', 0.0, 'NUMBERS R6')
add(A, TLS, 'all labels to the apps that stepped (oracle, beta 0)', 'macro-F1 minus equal split (K=5/25)', '-0.054 / -0.068',
    'equal split', 0.0, 'NUMBERS R6')
add(A, TLS, 'boost labels to label-free shift-flagged apps', 'macro-F1 minus equal split (K=5/25/100)', '0.000 / -0.001 / -0.003',
    'equal split', 0.0, 'NUMBERS R6')
add(A, TLS, 'record only in the weeks a detector ranks highest (9 recording weeks: tv / confidence)', 'macro-F1', '0.722 / 0.700',
    'same number of weeks, even calendar', 0.741, 'NUMBERS D3')
add(A, TLS, 'record when the energy score triggers (9 weeks; fires in artifact weeks)', 'macro-F1', 0.733,
    'even calendar, 9 weeks', 0.741, 'NUMBERS D4')
add(A, TLS, 'causal confidence trigger', 'fires in no week (only the first recording)', 0.590, 'record every week (K=5)', 0.770,
    'NUMBERS D2/D3')
sch = json.load(open(f'{ROOT}/results/anatomy/quic/repair/schedules_summary.json'))['rows']
add(A, QUIC, 'causal confidence trigger (5 recording weeks, 17% of labels) -- PARTLY works', 'macro-F1 (last 12 / whole year)',
    f"{sch['causal5']['mean_fq']:.3f} / {sch['causal5']['mean_whole']:.3f}", 'every week (last 12 / whole year); static whole year 0.755',
    f"{sch['weekly29']['mean_fq']:.3f} / {sch['weekly29']['mean_whole']:.3f}", 'NUMBERS D3; schedules_summary.json')

# ---------------------------------------------------------------- 3. adaptation without labels
A = 'unsupervised adaptation'
for ds, f, st in ((TLS, 'maint_tls.csv', None), (QUIC, 'maint_quic.csv', None)):
    d = pd.read_csv(f'{V3}/{f}')
    weeks = sorted(d.week.unique())[-12:] if ds == TLS else json.load(open(f'{ROOT}/results/anatomy/quic/fq_weeks.json'))
    m = d[d.week.isin([int(w) for w in weeks] if ds == TLS else weeks)].groupby('method').macro_f1.mean()
    for meth in ('AdaBN', 'TENT', 'CoTTA', 'Self-training', 'UniAlign', 'DroidEvolver++', 'Proteus', 'DANN'):
        add(A, ds, meth, 'macro-F1', round(float(m[meth]), 3), 'static', round(float(m['static']), 3), f'v3 data/{f} (= paper Fig. maint)')
add(A, QUIC, 'LAME / SAR / SHOT (robust / source-free TTA)', 'macro-F1', '0.619 / 0.597 / 0.230', 'static', 0.655, 'NUMBERS A5e')
add(A, TLS, 'LAME / SAR', 'macro-F1 minus static', '-0.011 / -0.004', 'static', 0.0, 'NUMBERS A5e')
add(A, 'both', 'any adaptation method, on apps that NEVER changed', 'mean F1 change of never-changed apps', '< 0 for every method',
    'static', 0.0, 'NUMBERS A5 / QS2 (p5, p15)')
b2 = json.load(open(f'{ROOT}/talk_assets/data/b2_score.json'))
o = b2['oracle']
add(A, QUIC, 'TENT / CoTTA / DANN tuned on target labels (oracle lr / lambda grid)', 'best macro-F1',
    f"{o['TENT']['macro_f1']:.3f} / {o['CoTTA']['macro_f1']:.3f} / {o['DANN']['macro_f1']:.3f}", 'static', 0.655, 'talk B3/D (b2_score.json)')
add(A, QUIC, 'TENT / CoTTA with 4x larger batches', 'macro-F1',
    f"{b2['summary']['b_tent_bs256']['last12']['macro_f1']:.3f} / {b2['summary']['b_cotta_bs256']['last12']['macro_f1']:.3f}",
    'static', 0.655, 'talk B2')
b4 = json.load(open(f'{ROOT}/talk_assets/data/b4_tls_tta_score.json'))['summary']
add(A, TLS, 'TENT / CoTTA with 4x larger batches', 'macro-F1',
    f"{b4['TENT bs256']['macro_f1']:.3f} / {b4['CoTTA bs256']['macro_f1']:.3f}", 'static', 0.625, 'talk F')

# ---------------------------------------------------------------- 4. label recipes that do not work
A = 'labeled repair'
L = pd.read_csv(f'{V3}/solution_ladder.csv')
g = lambda ds, c, b, corr: float(L[(L.dataset == ds) & (L.config == c) & (L.budget == b) & (L.correction == corr)].macro_f1.iloc[0])  # noqa: E731
add(A, TLS, 'train from scratch every week on a lab budget (5 flows/app, no correction)', 'macro-F1',
    round(g(TLS, 'train from scratch', '5x1', 'none'), 3), 'static', 0.625, 'v3 solution_ladder.csv')
add(A, QUIC, 'train from scratch every week (5 / 25 / 100 flows/app, with correction)', 'macro-F1',
    f"{g(QUIC, 'train from scratch', '5x1', 'training-week prior'):.3f} / {g(QUIC, 'train from scratch', '25x1', 'training-week prior'):.3f} / "
    f"{g(QUIC, 'train from scratch', '100x1', 'training-week prior'):.3f}", 'static', 0.655, 'v3 solution_ladder.csv')
add(A, QUIC, 'weekly retraining with every flow labeled, TLS recipe (100 epochs from scratch)', 'macro-F1', 0.654,
    'static', 0.655, 'v3 data/maint_quic.csv (talk A)')
add(A, TLS, 'partial retraining (post-fusion block; also LoRA, LP-FT, last layer) instead of full fine-tune', 'macro-F1 minus full fine-tune (K=5/25/100, block)',
    '-0.003 / -0.010 / -0.010', 'full fine-tune', 0.0, 'NUMBERS R6')
add(A, TLS, 'estimate the app mix (BBSE) instead of using the training-week mix (900/wk, last layer)', 'macro-F1', 0.762,
    'training-week prior', 0.770, 'NUMBERS R5 / Fig. prior (frozen >= BBSE in every seed and setting)')
add(A, QUIC, 'estimate the app mix (BBSE), 250/wk', 'macro-F1', 0.683, 'training-week prior', 0.712, 'NUMBERS R5 / Fig. prior')
add(A, QUIC, 'application-mix correction on a FINE-TUNED network at 5 flows/app (new cell; helps at 25x1 and above)', 'macro-F1 with correction',
    round(g(QUIC, 'fine-tune whole network', '5x1', 'training-week prior'), 3), 'same, without correction',
    round(g(QUIC, 'fine-tune whole network', '5x1', 'none'), 3), 'v3 solution_ladder.csv (H)')
add(A, TLS, 'more flows from the same single session per app (K = max x 1, ~245k/wk)', 'macro-F1 (last layer / from scratch)',
    '0.797 / 0.868', '4 sessions per app (196k/wk), from scratch', 0.880, 'NUMBERS R1 notes (plateau)')
add(A, TLS, 'record every 2 / 4 / 8 weeks instead of weekly (K=5)', 'macro-F1 minus weekly', '-0.011 / -0.029 / -0.056',
    'weekly', 0.0, 'NUMBERS R3')
add(A, TLS, "allocate lab labels by the model's predicted class (BBSE-proportional) instead of equally", 'macro-F1 (lab labels)', 0.666,
    'equal split', 0.770, 'NUMBERS R2')
add(A, TLS, 'label flows by destination IP (learned on week 16) instead of a lab', 'gap closed (macro-F1)', '63% (0.808)',
    'lab labels, matched labels/wk', '88% (0.880)', 'NUMBERS R9 (IP labels vanish for 33% of server-class step apps)')
pd.DataFrame(rows).to_csv(f'{V3}/what_does_not_work.csv', index=False)
print(pd.DataFrame(rows)[['area', 'dataset', 'idea', 'value', 'reference_value']].to_string(index=False))
