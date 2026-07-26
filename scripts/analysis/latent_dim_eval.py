#!/usr/bin/env python
"""Evaluate one frozen multimodal source-week model (latent-dim search).

Reports, for a single trained variant (given its experiment dir):
  (a) IN-DISTRIBUTION: source-week (WEEK-2022-01) val macro-F1 (all-180) + accuracy,
      on the source week's test.parquet 10% subsample.
  (b) DRIFT ROBUSTNESS: frozen-forward all-180 macro-F1 on later weeks (Week-16 +
      far weeks), same P2 metric as scripts/analysis/fig_maintenance_p2.py.

Protocol (matches the frozen-source benchmark in CLAUDE.md):
  data_sample_frac=0.1, seed=42, shared normalization_stats.npz, deterministic
  seeded-shuffle loader (mirrors temporal_generalization.create_week_loader).
  Macro-F1 is over ALL 180 classes (absent class -> F1 0), so it is directly
  comparable across variants and to the P2 numbers used in the paper.

The latent (embedding) dim is read from the variant's own config.json
(MLP_SHARED_SIZE), so the model is rebuilt at the correct width before loading
best_model.pth. Emits one JSON line to --out (merged by the driver).

Run from repo root with the ml2 python.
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

from data_utils.cesnet_dataloader import create_parquet_loader
from data_utils.cesnet_labels import load_label_mapping
from models.multimodal_cesnet import Multimodal_CESNET

N_CLASSES = 180  # all-180 macro-F1 (paper protocol)


def macro_f1_all(true, pred, n=N_CLASSES):
    """All-N macro-F1, absent class -> 0 (identical to fig_maintenance_p2.p2)."""
    true = np.asarray(true); pred = np.asarray(pred)
    f1 = np.zeros(n)
    for c in range(n):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def load_model(exp_dir, num_classes, device):
    cfg = json.load(open(exp_dir / 'config.json'))
    latent = int(cfg.get('MLP_SHARED_SIZE', 600))
    model = Multimodal_CESNET(
        num_classes=num_classes,
        flowstats_input_size=44,
        ppi_input_channels=3,
        mlp_shared_size=latent,
        lambda_rgl=cfg['MODEL_PARAMS'].get('lambda_rgl', 0.0),
        lambda_grl_gamma=cfg['MODEL_PARAMS'].get('lambda_grl_gamma', 10.0),
    ).to(device)
    ckpt_path = exp_dir / 'weights' / 'best_model.pth'
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, latent, float(ckpt.get('val_acc', float('nan'))), int(ckpt.get('epoch', -1))


def week_loader(week_dir, label_mapping, batch_size, num_workers, seed=42, frac=0.1):
    test_path = week_dir / 'test.parquet'
    if not test_path.exists():
        return None
    gen = torch.Generator().manual_seed(seed)
    return create_parquet_loader(
        parquet_files=[test_path],
        label_mapping=label_mapping,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        data_sample_frac=frac,
        seed=seed,
        # CESNET_NORM_STATS env var overrides the shared-stats filename so the same
        # eval can score models trained with the clip+mask normfix stats. Default
        # unchanged ('normalization_stats.npz').
        normalization_stats=week_dir.parent / os.environ.get('CESNET_NORM_STATS', 'normalization_stats.npz'),
        drop_last=False,
        generator=gen,
    )


@torch.no_grad()
def infer(model, loader, device):
    trues, preds = [], []
    for inputs, labels in loader:
        inputs = [x.to(device) for x in inputs] if isinstance(inputs, (list, tuple)) else inputs.to(device)
        out = model(inputs)
        logits = out['class_preds']
        preds.append(logits.argmax(1).cpu().numpy())
        trues.append(labels.numpy())
    true = np.concatenate(trues); pred = np.concatenate(preds)
    acc = float((true == pred).mean())
    return macro_f1_all(true, pred), acc, len(true)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_dir', required=True, help='Experiment dir with weights/best_model.pth + config.json')
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--source_week', type=int, default=1)
    ap.add_argument('--eval_weeks', type=int, nargs='+', default=[16, 25, 40, 52])
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--frac', type=float, default=0.1)
    ap.add_argument('--out', required=True, help='JSON file to write this variant result to')
    args = ap.parse_args()

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    root = Path(args.dataset_root)
    exp_dir = Path(args.exp_dir)

    label_mapping, num_classes = load_label_mapping(root)
    print(f"num_classes={num_classes} (N_CLASSES metric={N_CLASSES})")
    assert num_classes == N_CLASSES, f"expected 180 classes, got {num_classes}"

    model, latent, ckpt_val_acc, best_epoch = load_model(exp_dir, num_classes, device)
    print(f"Loaded {exp_dir.name}: latent={latent}, best_epoch={best_epoch}, ckpt_val_acc(top1%)={ckpt_val_acc:.2f}")

    # (a) In-distribution: source-week test.parquet 10% subsample
    src_dir = root / f'WEEK-2022-{args.source_week:02d}'
    src_loader = week_loader(src_dir, label_mapping, args.batch_size, args.num_workers, args.seed, args.frac)
    src_f1, src_acc, src_n = infer(model, src_loader, device)
    print(f"[source W{args.source_week:02d}] macroF1={src_f1:.4f} acc={src_acc:.4f} n={src_n}")

    # (b) Drift robustness: frozen forward on later weeks
    fwd = {}
    for w in args.eval_weeks:
        wd = root / f'WEEK-2022-{w:02d}'
        ld = week_loader(wd, label_mapping, args.batch_size, args.num_workers, args.seed, args.frac)
        if ld is None:
            print(f"[fwd W{w:02d}] MISSING test.parquet, skipping")
            continue
        f1, acc, n = infer(model, ld, device)
        fwd[str(w)] = {'macro_f1': f1, 'acc': acc, 'n': n}
        print(f"[fwd W{w:02d}] macroF1={f1:.4f} acc={acc:.4f} n={n}")

    fwd_weeks = [v['macro_f1'] for v in fwd.values()]
    result = {
        'exp_dir': str(exp_dir),
        'latent_dim': latent,
        'best_epoch': best_epoch,
        'ckpt_val_top1_acc_pct': ckpt_val_acc,
        'source_week': args.source_week,
        'in_distribution': {'macro_f1': src_f1, 'acc': src_acc, 'n': src_n},
        'forward': fwd,
        'forward_mean_macro_f1': float(np.mean(fwd_weeks)) if fwd_weeks else None,
        'protocol': f'all-{N_CLASSES} macro-F1, data_sample_frac={args.frac}, seed={args.seed}, shared norm',
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.out, 'w'), indent=2)
    print(f"Wrote {args.out}")


if __name__ == '__main__':
    main()
