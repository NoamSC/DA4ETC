#!/usr/bin/env python
"""Preprocessed model inputs for every row of the 10% week sample, in inference-npz order.

Phase 3 (network heads: LP-FT, LoRA, full fine-tune, retrain) and the network baselines
train on lab-recorded flows, which need the raw model inputs, not cached embeddings.
This replays the inference dataset exactly (ParquetCESNETDataset on test.parquet,
data_sample_frac=0.1, seed=42, clip+mask normalization stats) and the sampler permutation
verified by lab_labels_metadata.py (one base-seed draw, then randperm), and writes
row i = the input of npz row i. Labels are asserted equal to the npz true_labels.

OUT: results/critics_repro/lab_labels/input_cache/WEEK-2022-NN_{ppi,fs,lab}.npy
     ppi float32 [n,3,30], fs float32 [n,44], lab int64 [n]
RUN (CPU): python scripts/data_prep/lab_labels_input_cache.py --week 17
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402
from torch.utils.data import DataLoader, Subset      # noqa: E402

from data_utils.cesnet_dataloader import ParquetCESNETDataset   # noqa: E402
from data_utils.cesnet_labels import load_label_mapping         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', type=int, required=True)
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--ref_dir', default='results/inference/cesnet_mm_repro_w16_vanilla')
    ap.add_argument('--out_dir', default='results/critics_repro/lab_labels/input_cache')
    ap.add_argument('--norm_stats', default='normalization_stats_clipmask.npz')
    ap.add_argument('--num_workers', type=int, default=4)
    a = ap.parse_args()
    name = f'WEEK-2022-{a.week:02d}'
    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    fs_ = {k: out / f'{name}_{k}.npy' for k in ('ppi', 'fs', 'lab')}
    if all(f.exists() for f in fs_.values()):
        print(f'{name}: exists, skip')
        return
    root = Path(a.dataset_root)
    lm, _ = load_label_mapping(root)
    ds = ParquetCESNETDataset(parquet_files=[root / name / 'test.parquet'], label_mapping=lm,
                              max_packets=30, data_sample_frac=0.1, seed=42,
                              normalization_stats=root / a.norm_stats)
    g = torch.Generator().manual_seed(42)
    torch.empty((), dtype=torch.int64).random_(generator=g)      # DataLoader base-seed draw
    perm = torch.randperm(len(ds), generator=g).tolist()
    ref = np.load(ROOT / a.ref_dir / f'{name}.npz')
    assert len(perm) == len(ref['true_labels']), 'sample size differs from the npz'
    dl = DataLoader(Subset(ds, perm), batch_size=4096, shuffle=False, num_workers=a.num_workers)
    P, F, L = [], [], []
    for (ppi, fs), lab in dl:
        P.append(ppi.numpy().astype(np.float32))
        F.append(fs.numpy().astype(np.float32))
        L.append(lab.numpy().astype(np.int64))
    P, F, L = np.concatenate(P), np.concatenate(F), np.concatenate(L)
    assert np.array_equal(L, ref['true_labels']), f'{name}: labels differ from npz order'
    for k, v in (('ppi', P), ('fs', F), ('lab', L)):
        tmp = out / f'.tmp_{name}_{k}.npy'
        np.save(tmp, v)
        os.replace(tmp, fs_[k])
    print(f'{name}: {len(L)} rows, ppi {P.shape}, fs {F.shape}, labels match npz', flush=True)


if __name__ == '__main__':
    main()
