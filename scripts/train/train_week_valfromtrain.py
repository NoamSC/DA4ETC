#!/usr/bin/env python
"""Weekly retrain with checkpoint selection on a validation split held out from the week's
TRAINING data (train.parquet), not from the scored test rows.

The shipped anchor (slurm_files/repro/weekly_retrain.slurm -> train_per_week_cesnet.py)
validates on WEEK-w/test.parquet with data_sample_frac 0.1, seed 42 -- the same rows the
diagonal evaluation scores -- so best_model.pth is chosen on the eval rows. This wrapper runs
train_per_week_cesnet.main() UNCHANGED (same CLI, model, optimizer, schedule, epochs) and only
replaces the two parquet loaders it builds:
  train loader -> Subset(train.parquet dataset, train_idx)           (shuffle as requested)
  val loader   -> Subset(same dataset, val_idx), VAL_FROM_TRAIN fraction, seeded, disjoint
Nothing from test.parquet is read during training or checkpoint selection.

ENV: VAL_FROM_TRAIN (default 0.05), VAL_FROM_TRAIN_SEED (default 12345)
     LAB_SELECT_FILE (optional): npz from scripts/data_prep/lab_labels_train_select.py; if set, the
       training dataset is restricted to those lab-recorded rows (train + val split taken from them),
       i.e. the same retrain algorithm on lab-style labels (item 4 weekly-retrain / MFWDD rows).
RUN: python scripts/train/train_week_valfromtrain.py <train_per_week_cesnet.py args>
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/train'))
import train_per_week_cesnet as T                       # noqa: E402 (its own path bootstrap)
import numpy as np                                      # noqa: E402
from torch.utils.data import DataLoader, Subset         # noqa: E402
from data_utils.cesnet_dataloader import ParquetCESNETDataset   # noqa: E402

VAL_FRAC = float(os.environ.get('VAL_FROM_TRAIN', '0.05'))
VAL_SEED = int(os.environ.get('VAL_FROM_TRAIN_SEED', '12345'))
_STATE = {}


def _loader(parquet_files, label_mapping, batch_size=64, shuffle=True, num_workers=4,
            pin_memory=True, max_packets=30, data_sample_frac=None, seed=42, columns=None,
            normalization_stats=None, drop_last=True, generator=None, per_app_cap=None):
    name = Path(parquet_files[0]).name
    if name == 'train.parquet':
        ds = ParquetCESNETDataset(parquet_files=parquet_files, label_mapping=label_mapping,
                                  max_packets=max_packets, data_sample_frac=data_sample_frac,
                                  seed=seed, columns=columns,
                                  normalization_stats=normalization_stats,
                                  per_app_cap=per_app_cap)
        cand = np.arange(len(ds))
        sel_file = os.environ.get('LAB_SELECT_FILE')
        if sel_file:
            z = np.load(sel_file)
            assert int(z['n_rows']) == len(ds), f'selection made on {int(z["n_rows"])} rows, dataset has {len(ds)}'
            cand = z['idx']
        perm = cand[np.random.RandomState(VAL_SEED).permutation(len(cand))]
        n_val = int(round(VAL_FRAC * len(cand)))
        _STATE.update(ds=ds, val_idx=np.sort(perm[:n_val]), train_idx=np.sort(perm[n_val:]))
        print(f'[valfromtrain] {parquet_files[0]}: {len(ds)} rows, candidates {len(cand)}'
              f'{" (lab-selected: " + sel_file + ")" if sel_file else ""} -> train {len(cand) - n_val}, '
              f'val {n_val} (frac {VAL_FRAC}, seed {VAL_SEED}); test.parquet NOT used', flush=True)
        return DataLoader(Subset(ds, _STATE['train_idx'].tolist()), batch_size=batch_size,
                          shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory,
                          drop_last=drop_last, generator=generator)
    if name == 'test.parquet':
        assert 'ds' in _STATE, 'train loader must be built before the val loader'
        return DataLoader(Subset(_STATE['ds'], _STATE['val_idx'].tolist()), batch_size=batch_size,
                          shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
                          drop_last=False)
    raise ValueError(f'unexpected parquet file {parquet_files}')


T.create_parquet_loader = _loader

if __name__ == '__main__':
    T.main()
