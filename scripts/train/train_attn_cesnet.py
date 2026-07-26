#!/usr/bin/env python
"""
Train the Attn_ETC Transformer-encoder backbone on ONE week of CESNET-TLS-Year22.

ATTENTION backbone family (the third, CITED mainstream ETC architecture) for the
model-agnostic MEDIC claim, sibling to FS-Net (RNN, fsnet_*) and DF (CNN, df_*).
Cites ARES (Deng et al., IEEE S&P 2023, `deng2023ares`) / the mainstream ETC
Transformer baseline. Consumes the SAME (ppi, flowstats), y batches as the
multimodal model via create_parquet_loader, using the shared normalization_stats.npz
so inputs match the rest of the benchmark. Packet-METADATA only (size/dir/IAT +
flowstats) -- no raw packet bytes/payload.

Saves best-on-val checkpoint to
  exps/<exp_name>/<week>/weights/best_model.pth   (keys: model_state_dict, epoch,
  val_acc, config). Also writes config.json (with USE_ATTN=True + arch hyperparams)
next to it. Early stops on val-accuracy plateau. Default source WEEK-2022-16, SEED 42.

Example:
  PY=/home/anatbr/students/noamshakedc/env/anaconda3/envs/ml2/bin/python
  $PY scripts/train/train_attn_cesnet.py --week 16 --train_data_frac 0.25 \
      --num_epochs 40 --patience 6
"""
# --- repo path bootstrap ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import os
import json
import argparse
from pathlib import Path

import numpy as np
import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data_utils.cesnet_dataloader import create_parquet_loader
from data_utils.cesnet_labels import load_label_mapping
from models.attn_etc import Attn_ETC
from training.utils import set_seed


def evaluate(model, loader, device, criterion):
    model.eval()
    tot, correct, loss_sum, nb = 0, 0, 0.0, 0
    with torch.no_grad():
        for (ppi, flowstats), labels in loader:
            ppi, flowstats = ppi.to(device), flowstats.to(device)
            labels = labels.to(device).long()
            out = model((ppi, flowstats))
            logits = out['class_preds']
            loss_sum += criterion(logits, labels).item(); nb += 1
            pred = logits.argmax(1)
            correct += (pred == labels).sum().item()
            tot += labels.numel()
    return (loss_sum / max(nb, 1)), (100.0 * correct / max(tot, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--week', type=int, default=16)
    ap.add_argument('--exp_name', default='cesnet_attn_src16')
    ap.add_argument('--train_data_frac', type=float, default=0.25)
    ap.add_argument('--val_data_frac', type=float, default=None,
                    help='default: min(train_data_frac, 0.1)')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--num_epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=6,
                    help='early-stop after this many epochs w/o val-acc improvement')
    ap.add_argument('--learning_rate', type=float, default=3e-4)
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0')
    # architecture
    ap.add_argument('--d_model', type=int, default=128)
    ap.add_argument('--nhead', type=int, default=4)
    ap.add_argument('--num_layers', type=int, default=4)
    ap.add_argument('--dim_feedforward', type=int, default=256)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--pool', default='cls', choices=['cls', 'mean'])
    ap.add_argument('--no_flowstats_token', action='store_true')
    ap.add_argument('--smoke', action='store_true',
                    help='1-epoch tiny GPU smoke: forces frac<=0.02, 1 epoch, 40 batches')
    ap.add_argument('--max_train_batches', type=int, default=None,
                    help='cap batches/epoch (1-epoch smoke test)')
    ap.add_argument('--override', action='store_true')
    args = ap.parse_args()

    set_seed(args.seed)
    device = args.device if torch.cuda.is_available() else 'cpu'
    dataset_root = Path(args.dataset_root)

    frac = min(args.train_data_frac, 0.02) if args.smoke else args.train_data_frac
    num_epochs = 1 if args.smoke else args.num_epochs
    max_train_batches = 40 if args.smoke else args.max_train_batches
    val_frac = args.val_data_frac if args.val_data_frac is not None else min(frac, 0.1)

    label_mapping, num_classes = load_label_mapping(dataset_root)
    print(f"Classes: {num_classes}")

    week_dir = dataset_root / f'WEEK-2022-{args.week:02d}'
    train_path = week_dir / 'train.parquet'
    test_path = week_dir / 'test.parquet'
    stats_path = dataset_root / os.environ.get('CESNET_NORM_STATS', 'normalization_stats.npz')
    assert train_path.exists() and test_path.exists(), f"missing parquet in {week_dir}"

    exp_path = _root / 'exps' / args.exp_name / f'week_{args.week}'
    if exp_path.exists() and args.override:
        import shutil; shutil.rmtree(exp_path)
    weights_dir = exp_path / 'weights'
    weights_dir.mkdir(parents=True, exist_ok=True)

    arch = dict(
        d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward, dropout=args.dropout, pool=args.pool,
        use_flowstats_token=not args.no_flowstats_token,
    )
    model = Attn_ETC(num_classes=num_classes, flowstats_input_size=44,
                     ppi_input_channels=3, seq_len=30, **arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Attn_ETC params: {n_params/1e6:.3f}M  arch={arch}")

    cfg = dict(USE_ATTN=True, USE_TRANSFORMER=True, USE_MULTIMODAL=False,
               BACKBONE='attn_etc', num_classes=num_classes,
               week=args.week, seed=args.seed, train_data_frac=frac,
               batch_size=args.batch_size, learning_rate=args.learning_rate,
               transformer_arch=arch, n_params=int(n_params),
               NORM_STATS='normalization_stats.npz',
               CITATION='deng2023ares (ARES, Deng et al., IEEE S&P 2023) / mainstream ETC Transformer')
    with open(exp_path / 'config.json', 'w') as fh:
        json.dump(cfg, fh, indent=2)

    print("Loading data...")
    train_loader = create_parquet_loader(
        parquet_files=[train_path], label_mapping=label_mapping,
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        data_sample_frac=frac, seed=args.seed,
        normalization_stats=stats_path, drop_last=True)
    val_loader = create_parquet_loader(
        parquet_files=[test_path], label_mapping=label_mapping,
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        data_sample_frac=val_frac, seed=args.seed,
        normalization_stats=stats_path, drop_last=False)
    print(f"train: {len(train_loader.dataset):,}  val: {len(val_loader.dataset):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate,
                            weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(num_epochs, 1))

    best_val_acc, best_epoch, bad = 0.0, 0, 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        run_loss, seen = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}", ncols=100)
        for bi, ((ppi, flowstats), labels) in enumerate(pbar):
            if max_train_batches is not None and bi >= max_train_batches:
                break
            ppi, flowstats = ppi.to(device), flowstats.to(device)
            labels = labels.to(device).long()
            optimizer.zero_grad()
            out = model((ppi, flowstats))
            loss = criterion(out['class_preds'], labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            run_loss += loss.item(); seen += 1
            pbar.set_postfix(loss=f"{run_loss/seen:.3f}")
        scheduler.step()

        val_loss, val_acc = evaluate(model, val_loader, device, criterion)
        print(f"[epoch {epoch}] train_loss={run_loss/max(seen,1):.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc, best_epoch, bad = val_acc, epoch, 0
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch,
                        'val_acc': best_val_acc, 'config': cfg},
                       weights_dir / 'best_model.pth')
            print(f"    *** new best val_acc={best_val_acc:.2f}% (saved) ***")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no val-acc gain for {args.patience} epochs "
                      f"(best {best_val_acc:.2f}% @ epoch {best_epoch})")
                break
        if max_train_batches is not None and args.smoke:
            break  # smoke: one epoch only

    print(f"\nDONE. best val_acc={best_val_acc:.2f}% @ epoch {best_epoch}")
    print(f"checkpoint: {weights_dir/'best_model.pth'}")


if __name__ == '__main__':
    main()
