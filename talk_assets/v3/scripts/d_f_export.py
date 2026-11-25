#!/usr/bin/env python
"""Talk v3 items D and F: export the finished runs of 25 Nov in the v3 layout (no new training).

D (DANN lambda sweep, CESNET-QUICEXT-25, last 12 weeks): talk_assets/data/b2_score.json (talk_assets/scripts/b2_score.py, from
  prediction files) restricted to static, the paper's DANN (results/anatomy/quic/infer_dann, lambda 1) and the sweep runs
  d_dann_lam{0.1,0.3,1} (talk_assets/scripts/b3_dann_quic.py: b6_dann_quic.py + b1_infer.py unchanged, per-lambda output root).
  Same structure as b2_score.json (per_week, summary.last12, rerun_agreement) + a CSV (week, method, macro_f1).
F (TENT / CoTTA on CESNET-TLS-Year22 at batch 256, weeks 41-52): talk_assets/data/b4_tls_tta_score.json
  (talk_assets/scripts/b4_tls_tta_score.py) + the QUIC batch-64 / batch-256 numbers of b2_score.json for comparison.
Output: talk_assets/v3/data/d_dann_lambda.json, d_dann_lambda.csv, f_tls_tta_bs256.json, f_tta_batch.csv
Run (repo root): python talk_assets/v3/scripts/d_f_export.py
"""
import json

import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
V3 = f'{ROOT}/talk_assets/v3/data'
b2 = json.load(open(f'{ROOT}/talk_assets/data/b2_score.json'))
keep = {'static': 'static', 'paper DANN (lambda 1)': 'dann_paper_lambda1', 'd_dann_lam0.1': 'dann_lambda0.1',
        'd_dann_lam0.3': 'dann_lambda0.3', 'd_dann_lam1': 'dann_lambda1.0_rerun'}
fq = b2['last12_weeks']
d = dict(last12_weeks=fq, per_week={v: {w: b2['per_week'][k][w] for w in fq} for k, v in keep.items()},
         summary={v: b2['summary'][k]['last12'] for k, v in keep.items()},
         rerun_agreement={'dann_lambda1.0_rerun vs dann_paper_lambda1': b2['rerun_agreement']['d_dann_lam1']},
         protocol='CESNET-QUICEXT-25 repair-pool rows (source embedding_indices, 50-app rows), macro-F1 over all 50 apps, absent '
                  'app = 0, last 12 used weeks; from prediction files (b2_score.py); DANN = b6 fine-tune from source_final, '
                  '10 epochs, last epoch, only lambda_dann changes')
for v in keep.values():
    assert len(d['per_week'][v]) == 12, v
json.dump(d, open(f'{V3}/d_dann_lambda.json', 'w'), indent=1)
pd.DataFrame([(w, m, x) for m, pw in d['per_week'].items() for w, x in pw.items()], columns=['week', 'method', 'macro_f1']) \
    .to_csv(f'{V3}/d_dann_lambda.csv', index=False, float_format='%.6f')
print('D last 12:', {k: round(v['macro_f1'], 3) for k, v in d['summary'].items()})

b4 = json.load(open(f'{ROOT}/talk_assets/data/b4_tls_tta_score.json'))
f = dict(tls=b4, quic_last12={n: b2['summary'][k]['last12'] for n, k in (
    ('static', 'static'), ('TENT bs64 (paper)', 'paper TENT (bs64)'), ('TENT bs256', 'b_tent_bs256'),
    ('CoTTA bs64 (paper)', 'paper CoTTA (bs64)'), ('CoTTA bs256', 'b_cotta_bs256'))},
         protocol='TLS: weeks 41-52, Fig. 8 evaluation rows, 180 apps; QUIC: last 12 weeks, repair-pool rows, 50 apps; '
                  'batch 256 = the paper runs with only --batch_size changed (same rows, order, lr 1e-3, reset per week)')
json.dump(f, open(f'{V3}/f_tls_tta_bs256.json', 'w'), indent=1)
rows = [('CESNET-TLS-Year22', n, v['macro_f1'], v['minus_static']) for n, v in b4['summary'].items()] + \
       [('CESNET-QUICEXT-25', n, v['macro_f1'], v['minus_static']) for n, v in f['quic_last12'].items()]
pd.DataFrame(rows, columns=['dataset', 'run', 'macro_f1_last12', 'minus_static']).to_csv(f'{V3}/f_tta_batch.csv', index=False,
                                                                                       float_format='%.6f')
print(pd.read_csv(f'{V3}/f_tta_batch.csv').round(3).to_string(index=False))
