"""
Train a Multimodal_CESNET model on ONE window of the Allot timeline (for the
maintenance-strategies figure: "retrain weekly" / mid-timeline retrain curves).

Mirrors scripts/train/train_allot_multimodal.py (the early_eq/quarter_eq source
config: 30 epochs, bs 256, Adam lr 3e-3 wd 1e-4, chronological 80/20 train/val
split within the window), with two differences:
  * label mapping is FIXED and given (--label-mapping, the union of the two
    source-slice mappings) so per-window models share one output space and can
    be compared to either panel by appId;
  * the per-window training set is CAPPED at --max-train-rows (default 2.4e6,
    ~= the early source slice budget) via data_sample_frac, so all retrain jobs
    have comparable (source-scale) budgets and bounded runtime.

Skip-existing: if <out>/DONE exists the script exits 0 immediately (requeue-safe).

Example:
  python scripts/train/train_allot_window.py --window 26 \
      --label-mapping results/allot_maintenance/retrain_models/label_mapping_union.json \
      --out-root exps/allot_retrain_windows
"""

# --- repo path bootstrap ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import json
import argparse

import numpy as np
import torch.nn as nn
import torch.optim as optim

from data_utils.allot_multimodal_dataloader import (
    create_allot_multimodal_loader, FLOWSTATS_DIM,
)
from data_utils.allot_timeline import list_chunks_sorted, make_windows, WINDOW_FRAC
from models.multimodal_cesnet import Multimodal_CESNET
from training.trainer import train_model
from training.utils import set_seed
from compute_allot_normalization_stats import compute_and_save_norm_stats
from config import Config


def estimate_window_rows(window_idx):
    """Full labeled rows in the window ~= 10 x n_total of the existing 10%-frac
    early_eq inference npz (union mapping keeps >= early-mapping rows)."""
    p = _root / f'exps/allot_multimodal/early_eq/inference/window_{window_idx:02d}.npz'
    if p.exists():
        return int(np.load(p, allow_pickle=True)['n_total']) * 10
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', type=int, required=True)
    ap.add_argument('--label-mapping', required=True)
    ap.add_argument('--out-root', default='exps/allot_retrain_windows')
    ap.add_argument('--window-frac', type=float, default=WINDOW_FRAC)
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--max-train-rows', type=float, default=2.4e6)
    ap.add_argument('--num-epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-3)
    args = ap.parse_args()

    out_dir = _root / args.out_root / f'window_{args.window:02d}'
    done = out_dir / 'DONE'
    if done.exists():
        print(f'{out_dir} already trained (DONE marker) - skipping')
        return

    cfg = Config()
    set_seed(cfg.SEED)
    cfg.NUM_EPOCHS = args.num_epochs
    cfg.BATCH_SIZE = args.batch_size
    cfg.LEARNING_RATE = args.lr

    windows = make_windows(list_chunks_sorted(), args.window_frac)
    win_files = [str(f) for f in windows[args.window]]
    assert win_files, f'window {args.window} is empty'
    n_val = max(1, round(len(win_files) * args.val_frac))
    if n_val >= len(win_files):
        n_val = len(win_files) - 1
    train_files = win_files[:len(win_files) - n_val]
    val_files = win_files[len(win_files) - n_val:]

    label_mapping = {int(k): int(v) for k, v in
                     json.load(open(args.label_mapping)).items()}
    num_classes = len(label_mapping)

    # cap the training budget at ~ the source-slice scale
    est = estimate_window_rows(args.window)
    train_frac = 1.0
    if est:
        est_train = est * (len(train_files) / len(win_files))
        train_frac = min(1.0, args.max_train_rows / max(est_train, 1))
    print(f'window {args.window}: {len(train_files)} train / {len(val_files)} val chunks, '
          f'est rows {est}, train_frac {train_frac:.3f}, {num_classes} classes')

    weights_dir = out_dir / 'weights'
    plots_dir = out_dir / 'plots'
    weights_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'label_mapping.json', 'w') as f:
        json.dump({str(k): v for k, v in label_mapping.items()}, f, indent=2)
    with open(out_dir / 'manifest.json', 'w') as f:
        json.dump(dict(window=args.window, window_frac=args.window_frac,
                       train_files=train_files, val_files=val_files,
                       train_frac=train_frac, num_epochs=args.num_epochs,
                       batch_size=args.batch_size, lr=args.lr,
                       num_classes=num_classes), f, indent=2)

    norm_stats_path = out_dir / 'normalization_stats.npz'
    if not norm_stats_path.exists():
        print('Computing normalization stats from window training chunks...')
        compute_and_save_norm_stats(train_files, label_mapping, norm_stats_path,
                                    sample_frac=0.2, num_workers=cfg.NUM_WORKERS)

    model = Multimodal_CESNET(
        num_classes=num_classes, flowstats_input_size=FLOWSTATS_DIM,
        ppi_input_channels=3, lambda_rgl=0.0, lambda_grl_gamma=10.0,
    ).to(cfg.DEVICE)

    train_loader = create_allot_multimodal_loader(
        files=train_files, label_mapping=label_mapping,
        batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=cfg.NUM_WORKERS,
        data_sample_frac=train_frac, seed=cfg.SEED,
        normalization_stats=norm_stats_path,
    )
    val_loader = create_allot_multimodal_loader(
        files=val_files, label_mapping=label_mapping,
        batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS,
        data_sample_frac=0.2, seed=cfg.SEED,
        normalization_stats=norm_stats_path, drop_last=False,
    )
    print(f'Train: {len(train_loader.dataset):,} samples; Val: {len(val_loader.dataset):,}')

    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE,
                           weight_decay=cfg.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    viz_label_mapping = {i: str(i) for i in range(num_classes)}

    train_model(
        model=model, train_loader=train_loader, test_loader=val_loader,
        criterion=criterion, optimizer=optimizer, num_epochs=cfg.NUM_EPOCHS,
        device=cfg.DEVICE, weights_save_dir=weights_dir, plots_save_dir=plots_dir,
        label_mapping=viz_label_mapping, lambda_mmd=0.0, mmd_bandwidths=cfg.MMD_BANDWIDTHS,
        lambda_dann=0.0, lambda_coral=0.0,
        train_per_epoch_data_frac=1.0, seed=cfg.SEED, enable_profiler=False,
    )
    done.write_text('ok\n')
    print(f'DONE window {args.window} -> {weights_dir}/best_model.pth')


if __name__ == '__main__':
    main()
