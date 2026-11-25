#!/usr/bin/env python
"""Talk validation (GPU): re-infer a few weeks from the stored model weights with the original scripts and arguments, and compare
with the stored predictions the talk numbers read (stale-output check; also checks the B1 inference setup).

  tls_w16_static  exps/cesnet_mm_repro_w16_nw2 WEEK-2022-16, run_inference.py vanilla (args of the stored run: 10% sample, seed
                  42, batch 64, clip+mask stats) on weeks 41, 52 vs results/inference/cesnet_mm_repro_w16_vanilla
  tls_w01_static  exps/cesnet_mm_abl_cmsched WEEK-2022-01 (slurm_files/repro/infer_repro_w01.slurm args) on weeks 5, 12 vs
                  results/inference_repro/week_1_vanilla
  tls_w01_dann    week-1 DANN best_model.pth (archive/exps/repro/dann_fwd_w01 via talk_assets/data/b1_expdir), the B1 command
                  but run_dann_diagonal_inference.py, weeks 5, 12 vs results/inference_repro/dann_fwd_w01_diagonal (the stored
                  as-run outputs): same inference setup as the B1 last-epoch run
  quic_source     results/anatomy/quic/source_final, b1_infer.py (ROOT pointed at a symlink root) on 2024-W42, 2025-W22 vs
                  results/anatomy/quic/infer_source_final
TLS runs see a dataset root of symlinks holding only the checked weeks (talk_assets/data/vroot_tls_<tag>), so the original
scripts loop over those weeks only. Outputs: talk_assets/data/v_gpu/<tag>/; summary talk_assets/data/v_gpu_checks.json
Run (GPU job): sbatch -J v_gpu talk_assets/scripts/talk_gpu.slurm talk_assets/scripts/v_gpu_checks.py
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
TA = f'{ROOT}/talk_assets/data'
DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
PY = sys.executable
env = dict(os.environ, CESNET_NORM_STATS='normalization_stats_clipmask.npz')


def vroot(tag, weeks):
    r = f'{TA}/vroot_tls_{tag}'
    os.makedirs(r, exist_ok=True)
    for f in ['label_mapping.json', 'normalization_stats_clipmask.npz', 'normalization_stats.npz'] + [f'WEEK-2022-{w:02d}' for w in weeks]:
        if not os.path.islink(f'{r}/{f}'):
            os.symlink(f'{DS}/{f}', f'{r}/{f}')
    return r


def cmp_tls(new, ref, weeks):
    res = {}
    for w in weeks:
        a, b = np.load(f'{new}/WEEK-2022-{w:02d}.npz'), np.load(f'{ref}/WEEK-2022-{w:02d}.npz')
        same_rows = bool(np.array_equal(a['true_labels'], b['true_labels']))
        res[w] = dict(n=int(len(a['true_labels'])), same_rows=same_rows,
                      pred_agree=float((a['pred_labels'] == b['pred_labels']).mean()) if same_rows else None,
                      same_embedding_indices=bool(np.array_equal(a['embedding_indices'], b['embedding_indices']))
                      if 'embedding_indices' in a.files and 'embedding_indices' in b.files else None)
    return res


out = {}
for tag, exp, wk, weeks, ref in (('tls_w16_static', 'exps/cesnet_mm_repro_w16_nw2', 'WEEK-2022-16', (41, 52),
                                  'results/inference/cesnet_mm_repro_w16_vanilla'),
                                 ('tls_w01_static', 'exps/cesnet_mm_abl_cmsched', 'WEEK-2022-01', (5, 12),
                                  'results/inference_repro/week_1_vanilla')):
    od = f'{TA}/v_gpu/{tag}'
    subprocess.run([PY, f'{ROOT}/scripts/inference/run_inference.py', '--method', 'vanilla', '--experiment_dir', exp,
                    '--train_week', wk, '--dataset_root', vroot(tag, weeks), '--output_dir', od, '--data_sample_frac', '0.1',
                    '--seed', '42', '--batch_size', '64', '--num_workers', '2'], check=True, env=env, cwd=ROOT)
    out[tag] = cmp_tls(od, f'{ROOT}/{ref}', weeks)
    print(tag, out[tag], flush=True)

od = f'{TA}/v_gpu/tls_w01_dann'
subprocess.run([PY, f'{ROOT}/scripts/inference/run_dann_diagonal_inference.py', '--experiment_dir', f'{TA}/b1_expdir',
                '--dataset_root', vroot('tls_w01_dann', (5, 12)), '--source_week', '01', '--output_dir', od, '--batch_size', '64',
                '--num_workers', '2', '--data_sample_frac', '0.1', '--seed', '42'], check=True, env=env, cwd=ROOT)
out['tls_w01_dann'] = cmp_tls(od, f'{ROOT}/results/inference_repro/dann_fwd_w01_diagonal', (5, 12))
print('tls_w01_dann', out['tls_w01_dann'], flush=True)

q = f'{TA}/v_gpu/quic_root/results/anatomy/quic'
os.makedirs(q, exist_ok=True)
if not os.path.islink(f'{q}/source_final'):
    os.symlink(f'{ROOT}/results/anatomy/quic/source_final', f'{q}/source_final')
code = ("import sys; sys.path.insert(0, %r); import b1_infer as BI; BI.ROOT = %r; "
        "sys.argv = ['b1_infer.py', '--run', 'source_final', '--weeks', '2024-W42,2025-W22']; BI.main()") % (
    f'{ROOT}/scripts/anatomy', f'{TA}/v_gpu/quic_root')
subprocess.run([PY, '-c', code], check=True, cwd=ROOT)
res = {}
for w in ('2024-W42', '2025-W22'):
    a, b = np.load(f'{q}/infer_source_final/{w}.npz'), np.load(f'{ROOT}/results/anatomy/quic/infer_source_final/{w}.npz')
    same = bool(np.array_equal(a['rowkey'], b['rowkey']))
    res[w] = dict(n=int(len(a['pred'])), same_rows=same, pred_agree=float((a['pred'] == b['pred']).mean()) if same else None,
                  same_embedding_indices=bool(np.array_equal(a['embedding_indices'], b['embedding_indices'])))
out['quic_source'] = res
print('quic_source', res, flush=True)
json.dump(out, open(f'{TA}/v_gpu_checks.json', 'w'), indent=1, default=str)
