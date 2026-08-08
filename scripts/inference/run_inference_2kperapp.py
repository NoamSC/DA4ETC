#!/usr/bin/env python
"""
Dense per-app embedding cache for the frozen week-16 vanilla multimodal model.

This is a SAMPLING-ONLY variant of run_inference.py's `--method vanilla` path. It
reuses the SAME frozen checkpoint, the SAME input normalization, the SAME PPI +
flowstats preprocessing, and the SAME penultimate feature layer (`outputs['features']`)
that produced results/inference_auditfix/week_16_vanilla_bs64/. The ONLY change is the
per-week sampler: instead of a 10% fractional subsample, each week's flows are grouped
by application (class label) and UP TO --per_app_cap (default 2000) are drawn per app
(all if fewer than the cap), uniformly at random with a fixed seed. Every app present
that week is included.

Unlike run_inference.py (which stores only a 10% embedding subsample), this saves
embeddings for ALL sampled rows, so `embedding_indices == arange(N)`. Keys written per
week match the existing cache exactly:
    true_labels, pred_labels, softmax, embeddings, embedding_indices

Output: one WEEK-2022-XX.npz per week in --output_dir, for weeks with index >=
--min_week_index (default 16 -> weeks 16..52, including the week-16 reference).
"""

# --- repo path bootstrap (added during refactor: keeps flat cross-imports working) ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import argparse
import json
import os
import numpy as np
from pathlib import Path

import torch

from temporal_generalization import (
    load_model_from_checkpoint,
    get_available_weeks,
)
from train_per_week_cesnet import load_label_mapping
from data_utils.cesnet_dataloader import create_parquet_loader

# Reuse run_inference.py's exact frozen forward-eval (same features layer, same
# softmax/argmax) so embeddings are directly comparable to the existing cache.
from run_inference import run_vanilla


def build_week_loader(week_dir, label_mapping, batch_size, num_workers,
                      per_app_cap, seed, use_multimodal):
    """Same loader construction as temporal_generalization.create_week_loader for the
    multimodal path (deterministic seeded shuffle, drop_last=False, default z-score
    normalization_stats.npz honoring CESNET_NORM_STATS), but sampling by per-app cap
    instead of data_sample_frac."""
    test_path = week_dir / 'test.parquet'
    if not test_path.exists():
        return None
    assert use_multimodal, "per-app dense cache only supported for the multimodal backbone"
    _stats_name = os.environ.get('CESNET_NORM_STATS', 'normalization_stats.npz')
    normalization_stats_path = week_dir.parent / _stats_name
    gen = torch.Generator().manual_seed(seed)
    return create_parquet_loader(
        parquet_files=[test_path],
        label_mapping=label_mapping,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        data_sample_frac=None,          # disabled: per_app_cap takes over
        seed=seed,
        normalization_stats=normalization_stats_path,
        drop_last=False,
        generator=gen,
        per_app_cap=per_app_cap,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_dir', default='exps/cesnet_multimodal_each_week_train_v01')
    parser.add_argument('--dataset_root',   default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    parser.add_argument('--train_week',     default='week_16')
    parser.add_argument('--checkpoint_name', default='best_model.pth')
    parser.add_argument('--output_dir',     default='results/inference/w16_vanilla_2kperapp')
    parser.add_argument('--per_app_cap',    type=int, default=2000)
    parser.add_argument('--batch_size',     type=int, default=64)
    parser.add_argument('--num_workers',    type=int, default=0)
    parser.add_argument('--seed',           type=int, default=42,
                        help='Controls per-app sampling + deterministic batching')
    parser.add_argument('--device',         default='cuda:0')
    parser.add_argument('--min_week_index', type=int, default=16,
                        help='Only evaluate weeks with index >= this (default 16).')
    parser.add_argument('--max_week_index', type=int, default=52)
    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir)
    dataset_root   = Path(args.dataset_root)
    output_dir     = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = load_label_mapping(dataset_root)
    print(f"Classes: {num_classes}; per_app_cap={args.per_app_cap}; seed={args.seed}")

    ckpt = experiment_dir / args.train_week / 'weights' / args.checkpoint_name
    cfg  = experiment_dir / args.train_week / 'config.json'
    with open(cfg) as _fh:
        use_multimodal = json.load(_fh).get('USE_MULTIMODAL', True)
    model = load_model_from_checkpoint(ckpt, cfg, num_classes, args.device)
    print(f"Loaded frozen model from {ckpt}")

    for week_dir in get_available_weeks(dataset_root):
        week_name = week_dir.name
        wk_idx = int(week_name.rsplit('-', 1)[-1])
        if wk_idx < args.min_week_index or wk_idx > args.max_week_index:
            continue
        out_path = output_dir / f'{week_name}.npz'
        if out_path.exists():
            print(f"  {week_name}: exists, skipping")
            continue

        loader = build_week_loader(
            week_dir, label_mapping, args.batch_size, args.num_workers,
            args.per_app_cap, args.seed, use_multimodal)
        if loader is None:
            print(f"  {week_name}: no data, skipping")
            continue

        n_apps = loader.dataset.dfs[0]['APP'].nunique()
        print(f"  {week_name}: {len(loader.dataset)} flows across {n_apps} apps -> running vanilla...")
        true_labels, pred_labels, softmax, embeddings = run_vanilla(
            model, loader, args.device)

        # Dense cache: keep ALL embeddings; indices are the identity so downstream
        # code that maps embeddings back to true_labels[embedding_indices] still works.
        embedding_indices = np.arange(len(true_labels))

        tmp_path = out_path.with_name(out_path.name + '.tmp')
        with open(tmp_path, 'wb') as _fh:
            np.savez_compressed(
                _fh,
                true_labels=true_labels, pred_labels=pred_labels, softmax=softmax,
                embeddings=embeddings, embedding_indices=embedding_indices,
            )
        tmp_path.replace(out_path)
        print(f"    saved {len(true_labels)} samples, {len(embeddings)} embeddings -> {out_path}")

    print("\nDone.")


if __name__ == '__main__':
    main()
