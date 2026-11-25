#!/usr/bin/env python
"""Talk B3 (DANN part): DANN on CESNET-QUICEXT-25 at lambda_dann in {0.1, 0.3, 1.0}, last 12 weeks, the paper's recipe otherwise.

Per target week: scripts/anatomy/b6_dann_quic.py main() unchanged (fine-tune from quic_data.SRC_RUN = source_final, labeled
2024-W41 fit rows + the week's unlabeled TRAIN split, GRL 0.1 with the gamma-10 schedule, Adam 1e-4, 10 epochs x 10% rows, last
epoch = label-free checkpoint) with --lambda_dann L, then scripts/anatomy/b1_infer.py main() unchanged on the week's test split,
then the 50-app rows in b7_uda_quic.save format (as b7_uda_quic.run_dann). b6 names every lambda>0 run dann_<week>, so each
lambda gets its own root: both modules' ROOT is pointed at talk_assets/data/b3_root_lam<L> (the source model, the dataset and
labels are read from their real paths; nothing under results/ is written). lambda 1.0 is rerun through the same path (the
paper's results/anatomy/quic/infer_dann is not reused), so all three points come from one pipeline.
Output: talk_assets/data/b2_runs/d_dann_lam<L>/<week>.npz (scored by b2_score.py), models in talk_assets/data/b3_root_lam<L>/
Run (GPU, repo root): python talk_assets/scripts/b3_dann_quic.py --lam 0.1 --weeks 2025-W10,2025-W12
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
import b6_dann_quic as B6  # noqa: E402
import b1_infer as BI  # noqa: E402
import b7_uda_quic as B7  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--lam', type=float, required=True)
ap.add_argument('--weeks', required=True)
a = ap.parse_args()
assert a.lam > 0
rt = f'{ROOT}/talk_assets/data/b3_root_lam{a.lam:g}'
os.makedirs(f'{rt}/results/anatomy/quic', exist_ok=True)
B6.ROOT = BI.ROOT = rt
od = f'{ROOT}/talk_assets/data/b2_runs/d_dann_lam{a.lam:g}'
os.makedirs(od, exist_ok=True)
classes = __import__('json').load(open(f'{B7.QD}/{B7.RUN}/classes.json'))['classes']
fq = __import__('json').load(open(f'{B7.QD}/fq_weeks.json'))
for w in a.weeks.split(','):
    assert w in fq, w
    if os.path.exists(f'{od}/{w}.npz'):
        print(w, 'exists, skip', flush=True)
        continue
    t0 = time.time()
    run = f'dann_{w}'
    sys.argv = ['b6_dann_quic.py', '--week', w, '--lambda_dann', str(a.lam)]
    B6.main()
    lg = __import__('json').load(open(f'{rt}/results/anatomy/quic/{run}/log.json'))
    assert lg['lambda_dann'] == a.lam and lg['source_run'] == B7.RUN, lg
    sys.argv = ['b1_infer.py', '--run', run, '--weeks', w]
    BI.main()
    z = np.load(f'{rt}/results/anatomy/quic/infer_{run}/{w}.npz')
    assert list(z['classes']) == list(classes)
    app = pd.Series(z['rowkey']).map(B7.test_labels(w))
    assert app.notna().all(), f'label join failed {w}'
    c2i = {c: i for i, c in enumerate(classes)}
    keep = np.flatnonzero(app.isin(c2i).to_numpy())
    R = dict(rowkey=z['rowkey'][keep], row=keep.astype(np.int64), true=app.to_numpy()[keep],
             eval=np.isin(keep, z['embedding_indices']), c2i=c2i)
    B7.save(od, w, R, z['pred'][keep].astype(np.int64), classes, source_run=np.array(run), lambda_dann=np.float64(a.lam))
    print(w, 'dann lambda %g %.0fs' % (a.lam, time.time() - t0), flush=True)
