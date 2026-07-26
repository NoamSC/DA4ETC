#!/usr/bin/env python
"""
Reviewer-confound experiment: does TENT/CoTTA's underperformance on CESNET-TLS
come from CLASS-CORRELATED (class-homogeneous) evaluation batches rather than
from genuine negative transfer?

For each forward week (relative to the frozen week_16 source model) we score:
  vanilla   frozen source (batch order is irrelevant; no adaptation)
  tent  / cotta  under TWO batch orderings built from the SAME sample population:
    shuffled   : shuffle=True + seeded generator  == the SHIPPED benchmark loader
    correlated : class-SORTED contiguous batches (all flows of one app in a row)
                 -- the reviewer's worst case, forced deliberately.

We reuse run_vanilla / run_tent / run_cotta from scripts/inference/run_inference.py
verbatim, so the TTA math is byte-identical to the paper's runs; only the DataLoader
iteration order differs.

Output: one JSON with per-week accuracy + macro-F1 for every (method, ordering).
"""
import sys as _sys, json, argparse
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import numpy as np
import torch
from copy import deepcopy
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from temporal_generalization import load_model_from_checkpoint, get_available_weeks
from train_per_week_cesnet import load_label_mapping
from data_utils.cesnet_dataloader import ParquetCESNETDataset
from run_inference import run_vanilla, run_tent, run_cotta


def build_dataset(week_dir, label_mapping, data_sample_frac, seed):
    test_path = week_dir / 'test.parquet'
    if not test_path.exists():
        return None
    norm = week_dir.parent / 'normalization_stats.npz'
    return ParquetCESNETDataset(
        parquet_files=[test_path],
        label_mapping=label_mapping,
        data_sample_frac=data_sample_frac,
        seed=seed,
        normalization_stats=norm,
    )


def shuffled_loader(dataset, batch_size, seed, num_workers=0):
    """SHIPPED ordering: shuffle=True with a seeded generator (== create_week_loader)."""
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                      num_workers=num_workers, pin_memory=True,
                      drop_last=False, generator=gen)


def _labels_of(dataset):
    """Ground-truth label index for every dataset row, without decoding PPI tensors."""
    labs = []
    for df in dataset.dfs:
        labs.append(df['APP'].map(dataset.label_mapping).to_numpy())
    return np.concatenate(labs)


def correlated_loader(dataset, batch_size, num_workers=0):
    """CLASS-CORRELATED ordering: rows sorted by label so each contiguous batch is
    (almost) class-homogeneous -- the reviewer's collapse scenario. Same population,
    just a fixed contiguous permutation instead of a random one (shuffle=False)."""
    labels = _labels_of(dataset)
    order = np.argsort(labels, kind='stable')
    sub = torch.utils.data.Subset(dataset, order.tolist())
    return DataLoader(sub, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True, drop_last=False)


def metrics(true, pred):
    return dict(acc=float(accuracy_score(true, pred)),
                macro_f1=float(f1_score(true, pred, average='macro', zero_division=0)),
                n=int(len(true)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment_dir', default='exps/cesnet_multimodal_each_week_train_v01')
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--train_week', default='week_16')
    ap.add_argument('--weeks', default='17,18,19,20', help='comma week indices to eval')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--data_sample_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--tent_lr', type=float, default=1e-3)
    ap.add_argument('--tent_steps', type=int, default=1)
    ap.add_argument('--cotta_lr', type=float, default=1e-3)
    ap.add_argument('--rst_m', type=float, default=0.01)
    ap.add_argument('--ap', type=float, default=0.9)
    ap.add_argument('--n_aug', type=int, default=32)
    ap.add_argument('--noise_std', type=float, default=0.02)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    dataset_root = _Path(args.dataset_root)
    exp = _Path(args.experiment_dir)
    label_mapping, num_classes = load_label_mapping(dataset_root)
    print(f"{num_classes} classes")

    ckpt = exp / args.train_week / 'weights' / 'best_model.pth'
    cfg = exp / args.train_week / 'config.json'
    model = load_model_from_checkpoint(ckpt, cfg, num_classes, args.device)
    original_state = deepcopy(model.state_dict())
    print(f"Loaded frozen source: {ckpt}")

    want = {int(w) for w in args.weeks.split(',')}
    all_weeks = get_available_weeks(dataset_root)

    results = {}
    for wdir in all_weeks:
        widx = int(wdir.name.rsplit('-', 1)[-1])
        if widx not in want:
            continue
        ds = build_dataset(wdir, label_mapping, args.data_sample_frac, args.seed)
        if ds is None:
            print(f"{wdir.name}: no data, skip"); continue
        print(f"\n=== {wdir.name} (n={len(ds)}) ===")
        wk = {}

        # vanilla frozen (order-invariant; use shuffled loader)
        t, p, _, _ = run_vanilla(model, shuffled_loader(ds, args.batch_size, args.seed), args.device)
        wk['vanilla'] = metrics(t, p)
        print(f"  vanilla        acc={wk['vanilla']['acc']:.4f} mf1={wk['vanilla']['macro_f1']:.4f}")

        for order_name, mk_loader in [
            ('shuffled', lambda: shuffled_loader(ds, args.batch_size, args.seed)),
            ('correlated', lambda: correlated_loader(ds, args.batch_size)),
        ]:
            # TENT
            t, p, _, _ = run_tent(model, mk_loader(), args.device, original_state,
                                  lr=args.tent_lr, steps=args.tent_steps)
            wk[f'tent_{order_name}'] = metrics(t, p)
            m = wk[f'tent_{order_name}']
            print(f"  tent-{order_name:10s} acc={m['acc']:.4f} mf1={m['macro_f1']:.4f}")

            # CoTTA (reset per week == shipped default)
            t, p, _, _ = run_cotta(model, mk_loader(), args.device, original_state,
                                   lr=args.cotta_lr, rst_m=args.rst_m, ap=args.ap,
                                   n_aug=args.n_aug, noise_std=args.noise_std,
                                   steps=1, reset=True)
            wk[f'cotta_{order_name}'] = metrics(t, p)
            m = wk[f'cotta_{order_name}']
            print(f"  cotta-{order_name:10s} acc={m['acc']:.4f} mf1={m['macro_f1']:.4f}")

        results[wdir.name] = wk

    out = _Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(dict(source=args.train_week, seed=args.seed,
                       data_sample_frac=args.data_sample_frac,
                       batch_size=args.batch_size, results=results), f, indent=2)
    print(f"\nWROTE {out}")


if __name__ == '__main__':
    main()
