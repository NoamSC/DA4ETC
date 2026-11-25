#!/usr/bin/env python
"""Talk v3 item A (TLS): diagonal inference of the weekly-retraining oracle = the model trained on week w scores week w's test
split (the paper's protocol for the Fig. "maint" dashed line, slurm_files/lab_labels/weekly_retrain_valtrain_diag.slurm).

Calls scripts/inference/run_retrain_curves.py main() unchanged (10% test sample, seed 42, batch 64, vanilla eval, clip+mask stats
from CESNET_NORM_STATS), but with build_pairs restricted to the diagonal pairs of the requested weeks (the script would also
run two 6-month forward series that item A does not need). Models: talk_assets/v3/data/a_tls_expdir/WEEK-2022-NN, a symlink to
exps/repro/weekly_retrain_valtrain/WEEK-2022-NN (paper runs), except week 33 -> talk_assets/v3/exps/weekly_retrain_valtrain/
WEEK-2022-33 (rerun: the original crashed at epoch 71).
Output: talk_assets/v3/data/a_tls_oracle_infer/weekly_retrain_diagonal/WEEK-2022-NN.npz
Run (GPU): python talk_assets/v3/scripts/a_tls_oracle_infer.py --weeks 17,18 [--shard i --nshards n]
"""
import argparse
import os
import sys

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/inference')
import run_retrain_curves as RC  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--weeks', required=True)
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--nshards', type=int, default=1)
a = ap.parse_args()
weeks = [int(w) for w in a.weeks.split(',')]
exp = f'{ROOT}/talk_assets/v3/data/a_tls_expdir'
for w in weeks:
    assert os.path.exists(f'{exp}/WEEK-2022-{w:02d}/weights/best_model.pth'), w
RC.build_pairs = lambda out_root: [(w, w, f'{out_root}/weekly_retrain_diagonal') for w in weeks]
sys.argv = ['run_retrain_curves.py', '--num-shards', str(a.nshards), '--shard-id', str(a.shard), '--experiment_dir', exp,
            '--week_dir_format', 'WEEK-2022-{w:02d}', '--out_root', f'{ROOT}/talk_assets/v3/data/a_tls_oracle_infer',
            '--device', 'cuda:0', '--batch_size', '64']
RC.main()
