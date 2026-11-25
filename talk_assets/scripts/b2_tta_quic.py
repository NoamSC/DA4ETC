#!/usr/bin/env python
"""Talk B2: TENT and CoTTA on CESNET-QUICEXT-25 at the paper's batch size (64) and at 4x (256), same start model
(quic_data.SRC_RUN = source_final), same rows, same within-week order, same hyperparameters; only the batch size changes.

Paper setting (unchanged code paths):
  tent   scripts/anatomy/b5_tta_quic.py main() itself (--method tent --bs N): every test row of the 50 apps, in the seeded
         within-week shuffle np.random.default_rng(42), model reset to the source weights every week, Adam lr 1e-3 on the BN
         affine parameters, one step per batch, prediction from that step's forward pass. Run with b5's ROOT pointed at a
         symlink tree (talk_assets/data/b2_root) so the model is read from results/anatomy/quic/source_final and the output
         goes to talk_assets/data/b2_runs/<name>/ (nothing under results/ is written).
  cotta  b7_uda_quic.py's CoTTA branch with the batch size as a parameter (b7 hard-codes 64): b7.load_source, b7.week_rows
         (same b5 order), repair-pool rows only, torch.manual_seed(42 + forward-week index), run_inference.run_cotta with
         b7's arguments (lr 1e-3, restore 0.01, anchor gate 0.9, 32 augmentations, noise 0.02, 1 step, reset every week),
         b7.save. At --bs 64 this must reproduce results/anatomy/quic/infer_cotta (checked by b2_score.py).
Both methods are episodic (reset every week), so only the scored weeks are run: the first 4 forward weeks and the last 12
(--weeks last12: the last 12 only).
B3 (oracle learning-rate sweep, user OK 25 Nov for TENT/CoTTA only): --lr 1e-4 / 1e-5 at the paper's batch 64, last 12 weeks
(-> c_<method>_bs64_lr<lr>); lr 1e-3 = the paper setting (a_ runs / the paper outputs).
Output: talk_assets/data/b2_runs/{a_tent_bs64, b_tent_bs256, a_cotta_bs64, b_cotta_bs256, c_<method>_bs64_lr<lr>}/<week>.npz
TENT runs write through talk_assets/data/b2_root[_<name>] (a symlink tree per run; a_/b_ used the shared b2_root).
Control (B2): --method bnstats --bs 64 = AdaBN at the TENT batch size (b5 bnstats; paper AdaBN = batch 256) -> e_adabn_bs64.
Run (GPU, repo root): python talk_assets/scripts/b2_tta_quic.py --method tent|cotta|bnstats --bs 64|256 [--lr 1e-3] [--weeks scored|last12]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
TA = f'{ROOT}/talk_assets/data'

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['tent', 'cotta', 'bnstats'])
ap.add_argument('--bs', type=int, required=True)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--weeks', default='scored', choices=['scored', 'last12'])
a = ap.parse_args()
if a.method == 'bnstats':                     # control: AdaBN (BN batch statistics, no update) at this batch size
    name = f'e_adabn_bs{a.bs}'
elif a.lr == 1e-3:
    name = ('a' if a.bs == 64 else 'b') + f'_{a.method}_bs{a.bs}'
else:
    name = f'c_{a.method}_bs{a.bs}_lr{a.lr:g}'
od = f'{TA}/b2_runs/{name}'
os.makedirs(od, exist_ok=True)

import b7_uda_quic as B7  # noqa: E402
fw = B7.forward_weeks()
last12 = json.load(open(f'{B7.QD}/fq_weeks.json'))
weeks = last12 if a.weeks == 'last12' else fw[:4] + [w for w in last12 if w not in fw[:4]]
print('run', name, 'weeks', weeks, flush=True)

if a.method in ('tent', 'bnstats'):
    import b5_tta_quic as B5
    rt = f'{TA}/b2_root' if (a.lr == 1e-3 and a.method == 'tent') else f'{TA}/b2_root_{name}'
    q = f'{rt}/results/anatomy/quic'
    os.makedirs(q, exist_ok=True)
    for src, dst in ((f'{B7.QD}/{B7.RUN}', f'{q}/{B7.RUN}'), (od, f'{q}/infer_tta_{a.method}_bs{a.bs}')):
        try:
            os.symlink(src, dst)
        except FileExistsError:                      # the other TENT job made it
            assert os.path.realpath(dst) == os.path.realpath(src), dst
    B5.ROOT = rt
    sys.argv = ['b5_tta_quic.py', '--method', a.method, '--bs', str(a.bs), '--lr', str(a.lr), '--weeks', ','.join(weeks)]
    B5.main()
else:
    import torch
    import run_inference as RI
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, classes, st = B7.load_source(dev)
    src_state = {k: v.clone() for k, v in model.state_dict().items()}
    for w in weeks:
        if os.path.exists(f'{od}/{w}.npz'):
            print(w, 'exists, skip', flush=True)
            continue
        t0 = time.time()
        R = B7.week_rows(w, classes, st)
        R = {k: (v[R['eval']] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
        torch.manual_seed(42 + fw.index(w))
        n = len(R['ppi'])
        Pg, Fg = torch.from_numpy(R['ppi']).to(dev), torch.from_numpy(R['fs']).to(dev)

        def batches(bs=a.bs):
            for s in range(0, n, bs):
                yield [Pg[s:s + bs], Fg[s:s + bs]], torch.zeros(min(bs, n - s), dtype=torch.long)
        _, pred, _, _ = RI.run_cotta(model, batches(), dev, src_state, lr=a.lr, rst_m=0.01, ap=0.9, n_aug=32,
                                     noise_std=0.02, steps=1, reset=True)
        B7.save(od, w, R, np.asarray(pred), classes, stream=np.array('eval'), bs=np.int64(a.bs), lr=np.float64(a.lr))
        print(w, 'cotta bs', a.bs, 'total %.0fs' % (time.time() - t0), flush=True)
