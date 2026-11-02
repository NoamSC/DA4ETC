#!/usr/bin/env python
"""
Frozen forward-inference for the Attn_ETC Transformer-encoder backbone.

ATTENTION backbone family (third CITED mainstream ETC architecture; ARES /
mainstream ETC Transformer, `deng2023ares`), sibling to FS-Net (fsnet_*) and DF
(df_*). Loads the frozen source-week Attn checkpoint and evaluates it on every week
>= --min_week_index, writing per-week
  results/inference/attn_source16/WEEK-2022-XX.npz
with the CANONICAL keys used by the whole repair pipeline:
  true_labels (N,), pred_labels (N,), softmax (N,C),
  embeddings (N//10, D), embedding_indices (N//10,)
(same format as results/inference_auditfix/week_16_vanilla_bs64 and the sibling
backbones' inference).

Reuses the multimodal (PPI + flowstats) parquet loader with the shared
normalization_stats.npz, so per-week samples are identical to the multimodal /
CNN benchmark (data_sample_frac=0.1, seed=42).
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

import torch
import torch.nn.functional as F
from tqdm import tqdm

from temporal_generalization import create_week_loader, get_available_weeks
from data_utils.cesnet_labels import load_label_mapping
from models.attn_etc import Attn_ETC


def _subsample_embeddings(embeddings, n_total, embed_seed):
    n = max(1, n_total // 10)
    idx = np.sort(np.random.RandomState(embed_seed).choice(n_total, n, replace=False))
    return embeddings[idx], idx


def load_attn(ckpt_path, cfg_path, num_classes, device):
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    arch = cfg['transformer_arch']
    model = Attn_ETC(num_classes=num_classes, flowstats_input_size=44,
                     ppi_input_channels=3, seq_len=30, **arch).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    res = model.load_state_dict(state, strict=True)
    print(f"  loaded (val_acc={ckpt.get('val_acc','?')}) missing={list(res.missing_keys)} "
          f"unexpected={list(res.unexpected_keys)}")
    model.eval()
    return model


def run_vanilla(model, loader, device):
    all_true, all_pred, all_soft, all_emb = [], [], [], []
    with torch.no_grad():
        for (ppi, flowstats), labels in tqdm(loader, desc="  batches", leave=False, ncols=100):
            ppi, flowstats = ppi.to(device), flowstats.to(device)
            out = model((ppi, flowstats))
            logits, feats = out['class_preds'], out['features']
            all_true.append(labels.numpy())
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_soft.append(F.softmax(logits, 1).cpu().numpy())
            all_emb.append(feats.cpu().numpy())
    return (np.concatenate(all_true), np.concatenate(all_pred),
            np.concatenate(all_soft), np.concatenate(all_emb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment_dir', default='exps/cesnet_attn_src16')
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--train_week', default='week_16')
    ap.add_argument('--output_dir', default='results/inference/attn_source16')
    ap.add_argument('--checkpoint_name', default='best_model.pth')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--data_sample_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--embed_seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--min_week_index', type=int, default=16)
    ap.add_argument('--smoke', action='store_true', help='only first 2 forward weeks')
    ap.add_argument('--max_weeks', type=int, default=None, help='cap #weeks (smoke)')
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    experiment_dir = _root / args.experiment_dir
    dataset_root = _Path(args.dataset_root)
    output_dir = _root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = load_label_mapping(dataset_root)
    ckpt = experiment_dir / args.train_week / 'weights' / args.checkpoint_name
    cfg = experiment_dir / args.train_week / 'config.json'
    model = load_attn(ckpt, cfg, num_classes, device)
    print(f"  model from {ckpt}")

    max_weeks = 2 if args.smoke else args.max_weeks
    week_dirs = get_available_weeks(dataset_root)
    done = 0
    for week_dir in week_dirs:
        week_name = week_dir.name
        wk_idx = int(week_name.rsplit('-', 1)[-1])
        if wk_idx < args.min_week_index:
            continue
        if max_weeks is not None and done >= max_weeks:
            break
        out_path = output_dir / f'{week_name}.npz'
        if out_path.exists():
            print(f"  {week_name}: exists, skipping")
            done += 1
            continue
        loader = create_week_loader(
            week_dir, label_mapping, batch_size=args.batch_size,
            num_workers=args.num_workers, data_sample_frac=args.data_sample_frac,
            seed=args.seed, use_multimodal=True)
        if loader is None:
            print(f"  {week_name}: no data, skipping")
            continue
        print(f"  {week_name}: running...")
        true_labels, pred_labels, softmax, embeddings = run_vanilla(model, loader, device)
        emb, idx = _subsample_embeddings(embeddings, len(true_labels), args.embed_seed)
        tmp = out_path.with_name(out_path.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                softmax=softmax, embeddings=emb, embedding_indices=idx)
        tmp.replace(out_path)
        acc = float((true_labels == pred_labels).mean())
        print(f"    saved {len(true_labels)} samples acc={acc:.4f} -> {out_path}")
        done += 1
    print("\nDone.")


if __name__ == '__main__':
    main()
