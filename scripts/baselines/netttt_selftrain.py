#!/usr/bin/env python
"""
Confidence-thresholded self-training baseline ("silver samples") for the
frozen-source weekly benchmark.

Method provenance
-----------------
The NetTTT paper (liu2026netttt) motivates label-free test-time adaptation for
ETC, but its literal mechanism (per-block adapters on a pretrained LLaMA-style
transformer, trained with a V-K residual-reconstruction MSE) is architecture-
specific and cannot be attached to the Multimodal_CESNET Conv1d+MLP backbone.
The confidence-based self-training variant benchmarked here follows
chen2025drift ("Drift-oriented Self-evolving Encrypted Traffic
Classification"), which prescribes:
  * "silver samples": unlabeled test flows whose max softmax confidence
    exceeds 0.997 (Laida 3-sigma criterion)  -> --conf_threshold 0.997
  * Fully Fine-Tuning (FFT): update the WHOLE model on the silver samples
    (they explicitly choose FFT over prefix/adapter methods)
  * their training recipe: 50 epochs, batch 500, lr fixed 0.0025
    (optimizer unstated). We keep batch 500 but default to Adam lr=1e-4,
    3 epochs — their 50x0.0025 recipe is a full LS-LSTM retrain schedule;
    applied verbatim to a converged backbone it is compute-prohibitive
    (x36 weeks) and amplifies pseudo-label confirmation. Both are CLI flags.

Protocol (identical to scripts/inference/run_inference.py)
----------------------------------------------------------
Episodic per week, matching how TENT/CoTTA are run here:
  1. reset model to the source checkpoint (strict state_dict load),
  2. predict the week's unlabeled sample (frac=0.1, seed=42, shared
     normalization stats, seeded shuffle generator -> identical per-week
     samples AND iteration order as every other method),
  3. keep predictions with confidence >= threshold as pseudo-labels,
  4. fine-tune the whole model on those pseudo-labels (zero real labels),
  5. re-evaluate on the SAME week's sample in eval mode.

Output: <output_dir>/WEEK-2022-XX.npz with true_labels / pred_labels /
softmax (same keys as run_inference.py; embeddings omitted), plus
vanilla_pred_labels and pseudo-label diagnostics for analysis.

Usage:
    python scripts/baselines/netttt_selftrain.py --weeks 20          # sanity
    python scripts/baselines/netttt_selftrain.py --num_jobs 4 --job_id 0
"""

# --- repo path bootstrap (same as other scripts) ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from temporal_generalization import (
    load_model_from_checkpoint,
    create_week_loader,
    get_available_weeks,
)
from train_per_week_cesnet import load_label_mapping


def _move(inputs, device):
    return [x.to(device) for x in inputs] if isinstance(inputs, list) else inputs.to(device)


@torch.no_grad()
def collect_week(model, loader, device):
    """Single eval-mode pass: cache the week's inputs (CPU) + source-model outputs.

    Caching the tensors means the slow parquet dataset is traversed exactly once;
    fine-tuning and re-evaluation reuse the cached tensors in the SAME order the
    protocol loader produced them (so saved arrays are row-aligned with the other
    methods' npz files)."""
    model.eval()
    ppis, fss, labels_l, logits_l = [], [], [], []
    for inputs, labels in tqdm(loader, desc="  pass1 (predict)", leave=False, ncols=100):
        out = model(_move(inputs, device))
        ppis.append(inputs[0].cpu())
        fss.append(inputs[1].cpu())
        labels_l.append(labels.cpu())
        logits_l.append(out['class_preds'].cpu())
    ppi = torch.cat(ppis)
    fs = torch.cat(fss)
    true = torch.cat(labels_l).long()
    logits = torch.cat(logits_l)
    return ppi, fs, true, logits


def finetune(model, ppi, fs, pseudo, device, lr, epochs, batch_size, seed):
    """FFT (whole model) on the pseudo-labeled subset, cross-entropy loss."""
    model.train()
    model.requires_grad_(True)
    ds = TensorDataset(ppi, fs, pseudo)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        generator=gen, drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        tot, n = 0.0, 0
        for xb_ppi, xb_fs, yb in tqdm(loader, desc=f"  finetune ep{ep + 1}/{epochs}",
                                      leave=False, ncols=100):
            if xb_ppi.shape[0] == 1:
                continue  # BatchNorm in train mode needs >1 sample
            out = model([xb_ppi.to(device), xb_fs.to(device)])
            loss = F.cross_entropy(out['class_preds'], yb.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot += loss.item() * xb_ppi.shape[0]
            n += xb_ppi.shape[0]
        print(f"    ft epoch {ep + 1}/{epochs}: mean CE {tot / max(n, 1):.4f}")


@torch.no_grad()
def evaluate_cached(model, ppi, fs, device, batch_size):
    model.eval()
    logits_l = []
    for i in tqdm(range(0, len(ppi), batch_size), desc="  pass2 (re-eval)",
                  leave=False, ncols=100):
        out = model([ppi[i:i + batch_size].to(device), fs[i:i + batch_size].to(device)])
        logits_l.append(out['class_preds'].cpu())
    return torch.cat(logits_l)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_dir', default='exps/cesnet_multimodal_each_week_train_v01')
    parser.add_argument('--dataset_root',   default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    parser.add_argument('--train_week',     default='week_16')
    parser.add_argument('--output_dir',     default='results/inference/baseline_netttt_st_w16')
    parser.add_argument('--batch_size',     type=int, default=64,
                        help='Eval batch size (protocol: 64)')
    parser.add_argument('--num_workers',    type=int, default=0)
    parser.add_argument('--data_sample_frac', type=float, default=0.1)
    parser.add_argument('--seed',           type=int, default=42)
    parser.add_argument('--device',         default='cuda:0')
    # week selection / sharding
    parser.add_argument('--min_week',       type=int, default=17,
                        help='First week index to evaluate (source=16 -> 17..52)')
    parser.add_argument('--max_week',       type=int, default=52)
    parser.add_argument('--weeks',          type=int, nargs='*', default=None,
                        help='Explicit week indices (overrides min/max), e.g. --weeks 20')
    parser.add_argument('--num_jobs',       type=int, default=1)
    parser.add_argument('--job_id',         type=int, default=0)
    # self-training hyperparameters
    parser.add_argument('--conf_threshold', type=float, default=0.997,
                        help='Silver-sample softmax threshold (chen2025drift, Laida 3-sigma)')
    parser.add_argument('--ft_lr',          type=float, default=1e-4)
    parser.add_argument('--control_source', action='store_true',
                        help='A5d matched control: same fine-tune and row count, on labeled rows of the train week (no target rows)')
    parser.add_argument('--ft_epochs',      type=int, default=3)
    parser.add_argument('--ft_batch_size',  type=int, default=500,
                        help='Fine-tuning batch size (chen2025drift: 500)')
    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir)
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Method: self-training on high-confidence pseudo-labels "
          f"(threshold={args.conf_threshold}, FFT lr={args.ft_lr}, "
          f"epochs={args.ft_epochs}, ft_bs={args.ft_batch_size})")

    label_mapping, num_classes = load_label_mapping(dataset_root)
    print(f"  {num_classes} classes")

    ckpt = experiment_dir / args.train_week / 'weights' / 'best_model.pth'
    cfg = experiment_dir / args.train_week / 'config.json'
    with open(cfg) as fh:
        _cfg = json.load(fh)
    backbone = _cfg.get('BACKBONE')
    use_multimodal = _cfg.get('USE_MULTIMODAL', True)
    # Supported backbones: the multimodal PPI+flowstats CESNET model, and the
    # FS-Net backbone (BACKBONE=fsnet_etc, USE_MULTIMODAL=false). Both consume
    # the same parquet PPI(+flowstats) loader (create_week_loader use_multimodal=True,
    # matching run_fsnet_inference.py) and both expose out['class_preds'] for the
    # self-training CE, so no code below needs to branch on the backbone.
    assert use_multimodal or backbone == 'fsnet_etc', \
        "This baseline supports the multimodal or fsnet_etc backbone only"
    model = load_model_from_checkpoint(ckpt, cfg, num_classes, args.device)
    source_state = deepcopy(model.state_dict())
    print(f"  Loaded source model from {ckpt}")

    all_week_dirs = get_available_weeks(dataset_root)
    if args.control_source:                      # labeled source-week rows (same loader / sample as every week)
        sdir = [d for d in all_week_dirs if d.name == args.train_week][0]
        sl = create_week_loader(sdir, label_mapping, batch_size=args.batch_size, num_workers=args.num_workers,
                                data_sample_frac=args.data_sample_frac, seed=args.seed, use_multimodal=True)
        ppi_s, fs_s, y_s, _ = collect_week(model, sl, args.device)
        print(f'  control: {len(y_s)} labeled rows of {sdir.name}')
    if args.weeks is not None:
        wanted = set(args.weeks)
    else:
        wanted = set(range(args.min_week, args.max_week + 1))
    week_dirs = [d for d in all_week_dirs if int(d.name.split('-')[-1]) in wanted]
    if args.num_jobs > 1:
        chunks = np.array_split(range(len(week_dirs)), args.num_jobs)
        week_dirs = [week_dirs[i] for i in list(chunks[args.job_id])]
    print(f"  Weeks this job: {[d.name for d in week_dirs]}")

    for week_dir in week_dirs:
        week_name = week_dir.name
        out_path = output_dir / f'{week_name}.npz'
        if out_path.exists():
            print(f"  {week_name}: exists, skipping")
            continue

        t0 = time.time()
        # (1) episodic reset — strict load restores every parameter AND BN buffer
        model.load_state_dict(source_state)

        loader = create_week_loader(
            week_dir, label_mapping,
            batch_size=args.batch_size, num_workers=args.num_workers,
            data_sample_frac=args.data_sample_frac, seed=args.seed,
            use_multimodal=True,
        )
        if loader is None:
            print(f"  {week_name}: no data, skipping")
            continue

        print(f"  {week_name}: predicting (source model)...")
        ppi, fs, true, logits0 = collect_week(model, loader, args.device)
        softmax0 = F.softmax(logits0, 1)
        conf, vanilla_pred = softmax0.max(1)
        vanilla_acc = (vanilla_pred == true).float().mean().item()

        # (3) silver samples
        mask = conf >= args.conf_threshold
        n_pseudo = int(mask.sum())
        pseudo = vanilla_pred[mask]
        # diagnostic only — true labels are NEVER used for training
        pl_prec = ((pseudo == true[mask]).float().mean().item()
                   if n_pseudo else float('nan'))
        print(f"    vanilla acc {vanilla_acc:.4f} | "
              f"pseudo-labels {n_pseudo}/{len(true)} "
              f"({n_pseudo / len(true):.1%}), precision {pl_prec:.4f}")

        # (4) fine-tune whole model on pseudo-labels
        if n_pseudo >= 2:
            week_seed = args.seed + int(week_name.split('-')[-1])
            torch.manual_seed(week_seed)
            if args.control_source:
                ii = torch.from_numpy(np.random.default_rng(week_seed).choice(len(y_s), n_pseudo, replace=n_pseudo > len(y_s)))
                finetune(model, ppi_s[ii], fs_s[ii], y_s[ii], args.device, lr=args.ft_lr, epochs=args.ft_epochs,
                         batch_size=args.ft_batch_size, seed=week_seed)
            else:
                finetune(model, ppi[mask], fs[mask], pseudo, args.device,
                         lr=args.ft_lr, epochs=args.ft_epochs,
                         batch_size=args.ft_batch_size, seed=week_seed)
        else:
            print("    <2 pseudo-labels — skipping fine-tune (predictions = vanilla)")

        # (5) re-evaluate on the SAME sample
        logits1 = evaluate_cached(model, ppi, fs, args.device, args.batch_size)
        softmax1 = F.softmax(logits1, 1)
        pred = softmax1.argmax(1)
        adapted_acc = (pred == true).float().mean().item()
        print(f"    adapted acc {adapted_acc:.4f} (delta {adapted_acc - vanilla_acc:+.4f}) "
              f"[{time.time() - t0:.0f}s]")

        # atomic write (same pattern as run_inference.py)
        tmp_path = out_path.with_name(out_path.name + '.tmp')
        with open(tmp_path, 'wb') as fh:
            np.savez_compressed(
                fh,
                true_labels=true.numpy(),
                pred_labels=pred.numpy(),
                softmax=softmax1.numpy(),
                vanilla_pred_labels=vanilla_pred.numpy(),
                pseudo_mask=mask.numpy(),
                conf_threshold=np.float64(args.conf_threshold),
                ft_lr=np.float64(args.ft_lr),
                ft_epochs=np.int64(args.ft_epochs),
            )
        tmp_path.replace(out_path)
        print(f"    saved {len(true)} samples -> {out_path}")

    print("\nDone.")


if __name__ == '__main__':
    main()
