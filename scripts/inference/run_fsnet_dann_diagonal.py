#!/usr/bin/env python
"""Diagonal frozen-forward inference for the FS-Net DANN forward-transfer sweep.

The DANN sweep (scripts/train/train_fsnet_cesnet.py --lambda_dann>0 --val_week N)
trains ONE FS-Net per target week, aligning fixed source week-16 to that target
week's unlabeled flows, at

    <experiment_dir>/week_<N>/weights/best_model.pth

The benchmark needs the DIAGONAL of that sweep: for each target week N, load THAT
week's DANN-adapted model and evaluate it frozen (plain forward through its class
head) on WEEK-2022-N's test split. This is the matched DANN comparator to the
frozen vanilla FS-Net run (results/inference/fsnet_source16) -- same protocol
loader (data_sample_frac=0.1, seed=42, shared normalization), but a DIFFERENT
model per week (the one DANN-aligned to that week).

Writes per week to <output_dir>/WEEK-2022-N.npz in the canonical FS-Net schema
(identical keys to results/inference/fsnet_source16):
    true_labels        (N,)      int64
    pred_labels        (N,)      int64
    softmax            (N, C)    float32
    embeddings         (N//10, D) float32   10% subsample, deterministic embed_seed
    embedding_indices  (N//10,)  int64
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from temporal_generalization import create_week_loader, get_available_weeks
from data_utils.cesnet_labels import load_label_mapping
from models.fsnet_etc import FSNet_ETC


def subsample_embeddings(emb, n_total, seed):
    n = max(1, n_total // 10)
    idx = np.sort(np.random.RandomState(seed).choice(n_total, n, replace=False))
    return emb[idx], idx


def run_vanilla(model, loader, device):
    model.eval()
    T, P, S, E = [], [], [], []
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='  batches', leave=False, ncols=100):
            inputs = [x.to(device) for x in inputs] if isinstance(inputs, (list, tuple)) else inputs.to(device)
            out = model(inputs)
            logits, feats = out['class_preds'], out['features']
            T.append(labels.numpy())
            P.append(logits.argmax(1).cpu().numpy())
            S.append(F.softmax(logits, 1).cpu().numpy())
            E.append(feats.cpu().numpy())
    return np.concatenate(T), np.concatenate(P), np.concatenate(S), np.concatenate(E)


def build_model(cfg, num_classes, device):
    # DANN checkpoint carries the domain head; build with the same lambda_rgl so the
    # state_dict loads strict=True. (The domain head is inert at eval / not read.)
    lambda_rgl = cfg.get('LAMBDA_RGL', 0.0) if cfg.get('DANN', False) else 0.0
    return FSNet_ETC(
        num_classes=num_classes, ppi_input_channels=3, seq_len=30,
        length_vocab=cfg.get('LENGTH_VOCAB', 256),
        length_embed_dim=cfg.get('LENGTH_EMBED_DIM', 128),
        gru_hidden=cfg.get('GRU_HIDDEN', 128),
        gru_layers=cfg.get('GRU_LAYERS', 2),
        embed_dim=cfg.get('EMBED_DIM', 256),
        recon_alpha=cfg.get('RECON_ALPHA', 1.0),
        use_iat=cfg.get('USE_IAT', False),
        use_flowstats=cfg.get('USE_FLOWSTATS', False),
        lambda_rgl=lambda_rgl,
        lambda_grl_gamma=cfg.get('LAMBDA_GRL_GAMMA', 10.0),
    ).to(device)


def main():
    ap = argparse.ArgumentParser(
        description='Diagonal frozen-forward inference for the FS-Net DANN sweep')
    ap.add_argument('--experiment_dir', default='exps/cesnet_fsnet_dann_fwd_w16_v01',
                    help='Sweep root holding per-target-week FS-Net DANN models '
                         '(week_<N>/weights/best_model.pth)')
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--output_dir', default='results/inference/fsnet_dann_fwd_w16_diagonal')
    ap.add_argument('--checkpoint_name', default='best_model.pth')
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--data_sample_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--embed_seed', type=int, default=0)
    ap.add_argument('--min_week_index', type=int, default=17)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--num_jobs', type=int, default=1)
    ap.add_argument('--job_id', type=int, default=0)
    ap.add_argument('--smoke', action='store_true', help='only first 2 target weeks')
    args = ap.parse_args()

    dataset_root = _Path(args.dataset_root)
    experiment_dir = _root / args.experiment_dir if not _Path(args.experiment_dir).is_absolute() else _Path(args.experiment_dir)
    label_map, num_classes = load_label_mapping(dataset_root)
    print(f"{num_classes} classes; experiment_dir={experiment_dir}")

    out_dir = _root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    weeks = [wd for wd in get_available_weeks(dataset_root)
             if int(wd.name.rsplit('-', 1)[-1]) >= args.min_week_index]
    if args.num_jobs > 1:
        chunks = np.array_split(range(len(weeks)), args.num_jobs)
        weeks = [weeks[i] for i in list(chunks[args.job_id])]
        print(f"Job {args.job_id}/{args.num_jobs}: {weeks[0].name} - {weeks[-1].name}")

    done = 0
    for wd in weeks:
        idx = int(wd.name.rsplit('-', 1)[-1])
        out_path = out_dir / f'{wd.name}.npz'
        if out_path.exists():
            print(f"  {wd.name}: exists, skip"); continue

        # DIAGONAL: load the model DANN-aligned source(16)->this week.
        model_dir = experiment_dir / f'week_{idx}'
        ckpt = model_dir / 'weights' / args.checkpoint_name
        cfg_path = model_dir / 'config.json'
        if not ckpt.exists() or not cfg_path.exists():
            print(f"  {wd.name}: no DANN checkpoint at {ckpt}, skip"); continue

        cfg = json.load(open(cfg_path))
        loader = create_week_loader(wd, label_map, batch_size=args.batch_size,
                                    num_workers=args.num_workers,
                                    data_sample_frac=args.data_sample_frac,
                                    seed=args.seed, use_multimodal=True)
        if loader is None:
            print(f"  {wd.name}: no data, skip"); continue

        model = build_model(cfg, num_classes, args.device)
        sd = torch.load(ckpt, map_location=args.device, weights_only=False)
        state = sd['model_state_dict'] if isinstance(sd, dict) and 'model_state_dict' in sd else sd
        model.load_state_dict(state, strict=True)
        print(f"  {wd.name}: model week_{idx} -> eval on {wd.name} test")

        true_labels, pred_labels, softmax, emb = run_vanilla(model, loader, args.device)
        emb_sub, emb_idx = subsample_embeddings(emb, len(true_labels), args.embed_seed)
        tmp = out_path.with_name(out_path.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                softmax=softmax, embeddings=emb_sub, embedding_indices=emb_idx)
        tmp.replace(out_path)
        acc = float((true_labels == pred_labels).mean())
        print(f"    saved {len(true_labels)} rows, {len(emb_idx)} emb, micro-acc {acc:.4f} -> {out_path}")
        del model, loader
        done += 1
        if args.smoke and done >= 2:
            break
    print('Done.')


if __name__ == '__main__':
    main()
