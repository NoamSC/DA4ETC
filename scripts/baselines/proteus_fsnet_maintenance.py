#!/usr/bin/env python
"""Proteus (Deng et al., NDSS 2026) "Continuous unsupervised fine-tuning"
maintenance baseline on the FS-Net (models/fsnet_etc.py) backbone.

This is a clone of scripts/baselines/proteus_cesnet_maintenance.py (multimodal
backbone). The five Proteus routines and the 100-epoch adapt_model() loop are
COPIED VERBATIM (math unchanged) from the official MIT-licensed reference
implementation:
    /home/anatbr/students/noamshakedc/Adaptive-WF-Attack/exp/proteus.py
    https://github.com/Xinhao-Deng/Adaptive-WF-Attack   cite: deng2026proteus

Verbatim-copied symbols:
    compute_gaussian_kernel, calculate_mmd_loss, compute_softmax_entropy,
    compute_gmm_probabilities, create_pseudo_labels, adapt_model

------------------------------------------------------------------------------
MIT License (Proteus / Adaptive-WF-Attack, Xinhao Deng et al.)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
------------------------------------------------------------------------------

Departures from the reference algorithm (per task spec, math unchanged):
  1. Their model returns (outputs, features) as a tuple; FS-Net returns a dict
     {'class_preds', 'features', ...}. We wrap it in ProteusAdapter whose forward
     returns (out['class_preds'], out['features']) so the verbatim functions run
     unchanged.
  2. FS-Net input is the SAME multimodal (ppi, flowstats) batch as the CESNET
     loader (FS-Net tokenizes ppi and ignores flowstats). We move both tensors to
     device and mask BOTH in create_pseudo_labels by clean_indices, exactly as the
     multimodal version does.
  3. WFlib data_processor.load_iter is replaced by a TensorDataset helper yielding
     ((ppi, flowstats), label); evaluator.measurement is replaced by sklearn
     macro-F1 for the progress print only.

FS-Net glue (frozen week-16 FS-Net source, reset-per-week protocol, eval+save
matching results/inference/fsnet_source16) is new. Model construction mirrors
scripts/inference/run_fsnet_inference.py (FSNet_ETC from the checkpoint), NOT
load_model_from_checkpoint (which builds the multimodal model). The data loader
uses use_multimodal=True because that IS the PPI+flowstats loader FS-Net consumes.
"""

# --- repo path bootstrap (matches the other scripts) ---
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
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from temporal_generalization import (
    create_week_loader,
    get_available_weeks,
)
from data_utils.cesnet_labels import load_label_mapping
from run_inference import run_vanilla, _subsample_embeddings
from models.fsnet_etc import FSNet_ETC


# ==========================================================================
# ==== VERBATIM Proteus code (from exp/proteus.py). DO NOT change math. ====
# ==========================================================================

def compute_gaussian_kernel(source, target):
    sample_count = int(source.size(0)) + int(target.size(0))
    combined = torch.cat([source, target], dim=0)
    l2_distance = ((combined.unsqueeze(0) - combined.unsqueeze(1)) ** 2).sum(2)
    bandwidth = torch.sum(l2_distance) / (sample_count ** 2 - sample_count)
    bandwidth = torch.clamp(bandwidth, min=1e-5)
    return torch.exp(-l2_distance / (bandwidth + 1e-5))

def calculate_mmd_loss(source_features, target_features):
    batch_size = min(source_features.size(0), target_features.size(0))
    source_features = source_features[:batch_size]
    target_features = target_features[:batch_size]
    kernels = compute_gaussian_kernel(source_features, target_features)
    xx = kernels[:batch_size, :batch_size]
    yy = kernels[batch_size:, batch_size:]
    xy = kernels[:batch_size, batch_size:]
    yx = kernels[batch_size:, :batch_size]
    return torch.mean(xx + yy - xy - yx)

def compute_softmax_entropy(logits):
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)

def compute_gmm_probabilities(model, data_loader, device):
    entropies = []
    predictions = []
    with torch.no_grad():
        model.eval()
        for batch in data_loader:
            inputs = _to_device(batch[0], device)  # ADAPTATION 2: (ppi, flowstats) tuple
            outputs, _ = model(inputs)
            preds = torch.argsort(outputs, dim=1, descending=True)[:, 0]
            entropies.append(compute_softmax_entropy(outputs).cpu().numpy())
            predictions.append(preds.cpu().numpy())
    entropies = np.concatenate(entropies).flatten()
    predictions = np.concatenate(predictions).flatten()
    entropies = (entropies - entropies.min()) / (entropies.max() - entropies.min())
    entropies = entropies.reshape(-1, 1)
    predictions = torch.tensor(predictions, dtype=torch.int64)
    gmm = GaussianMixture(n_components=2, tol=1e-6)
    gmm.fit(entropies)
    probabilities = gmm.predict_proba(entropies)
    low_uncertainty_index = np.argmin(gmm.means_.flatten())
    return probabilities[:, low_uncertainty_index], predictions

def create_pseudo_labels(clean_probs, inputs, labels, threshold, batch_size, num_workers):
    clean_indices = clean_probs >= threshold
    # ADAPTATION 2: our inputs are a (ppi, flowstats) tuple; mask BOTH tensors.
    pseudo_inputs = (inputs[0][clean_indices], inputs[1][clean_indices])
    pseudo_labels = labels[clean_indices]
    return _load_iter(pseudo_inputs, pseudo_labels, batch_size, True, num_workers)

def adapt_model(model, test_data, adapt_data_loader, origin_data_loader, test_data_loader, metrics, device, threshold):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    origin_data_iter = iter(origin_data_loader)
    loss_function = torch.nn.CrossEntropyLoss()
    best_f1_score = 0
    best_epoch = 0
    for epoch in range(EPOCHS):
        if epoch % 5 == 0:
            clean_probs, pseudo_labels = compute_gmm_probabilities(model, test_data_loader, device)
            pseudo_loader = create_pseudo_labels(clean_probs, test_data, pseudo_labels, threshold, args.batch_size, args.num_workers)
            pseudo_data_iter = iter(pseudo_loader)
        model.train()
        origin_loss_sum, mmd_loss_sum, entropy_loss_sum, pseudo_loss_sum, total_samples = 0, 0, 0, 0, 0
        for adapt_batch in adapt_data_loader:
            try:
                origin_batch = next(origin_data_iter)
            except StopIteration:
                origin_data_iter = iter(origin_data_loader)
                origin_batch = next(origin_data_iter)
            try:
                pseudo_batch = next(pseudo_data_iter)
            except StopIteration:
                pseudo_data_iter = iter(pseudo_loader)
                pseudo_batch = next(pseudo_data_iter)
            adapt_inputs, adapt_labels = _to_device(adapt_batch[0], device), adapt_batch[1].to(device)
            origin_inputs, origin_labels = _to_device(origin_batch[0], device), origin_batch[1].to(device)
            pseudo_inputs, pseudo_labels = _to_device(pseudo_batch[0], device), pseudo_batch[1].to(device)
            optimizer.zero_grad()
            origin_outputs, origin_features = model(origin_inputs)
            adapt_outputs, adapt_features = model(adapt_inputs)
            pseudo_outputs, pseudo_features = model(pseudo_inputs)
            softmax_out = F.softmax(adapt_outputs, dim=-1)
            mean_softmax = softmax_out.mean(dim=0)
            classification_loss = loss_function(origin_outputs, origin_labels)
            pseudo_loss = loss_function(pseudo_outputs, pseudo_labels)
            entropy_loss = compute_softmax_entropy(adapt_outputs).mean(0) + torch.sum(mean_softmax * torch.log(mean_softmax + 1e-5))
            mmd_loss = calculate_mmd_loss(origin_features, adapt_features)
            total_loss = classification_loss + pseudo_loss + entropy_loss + mmd_loss
            total_loss.backward()
            optimizer.step()
            origin_loss_sum += classification_loss.data.cpu().numpy() * origin_outputs.shape[0]
            mmd_loss_sum += mmd_loss.data.cpu().numpy() * origin_outputs.shape[0]
            entropy_loss_sum += entropy_loss.data.cpu().numpy() * origin_outputs.shape[0]
            pseudo_loss_sum += pseudo_loss.data.cpu().numpy() * origin_outputs.shape[0]
            total_samples += adapt_outputs.shape[0]
        epoch_result = _macro_f1(model, test_data_loader, device)  # ADAPTATION 3: sklearn macro-F1 for print only
        print(f"{epoch}: macro-F1={epoch_result['F1-score']:.4f}", flush=True)
        if epoch_result["F1-score"] > best_f1_score:
            best_f1_score = epoch_result["F1-score"]
            best_epoch = epoch
    return best_f1_score, best_epoch

# ==========================================================================
# ==== END VERBATIM Proteus code ===========================================
# ==========================================================================


# ---------------------------------------------------------------------------
# FS-Net GLUE (new)
# ---------------------------------------------------------------------------

class ProteusAdapter(nn.Module):
    """ADAPTATION 1: expose FS-Net's dict-returning model as the (outputs,
    features) tuple interface Proteus's verbatim functions expect. FS-Net returns
    the same dict keys as the multimodal model, so this is identical."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        out = self.model(inputs)
        return out['class_preds'], out['features']


def _to_device(inputs, device):
    """Move our (ppi, flowstats) tuple (or list) to device (ADAPTATION 2)."""
    return [x.to(device) for x in inputs]


def _load_iter(X, y, batch_size, is_train=True, num_workers=0):
    """ADAPTATION 3: replaces WFlib data_processor.load_iter. X is a (ppi,
    flowstats) tuple of tensors; yields ((ppi, flowstats), label)."""
    ppi, flowstats = X
    ds = TensorDataset(ppi, flowstats, y)

    def _collate(batch):
        p = torch.stack([b[0] for b in batch])
        f = torch.stack([b[1] for b in batch])
        l = torch.stack([b[2] for b in batch])
        return (p, f), l

    # drop_last only on training passes: a week whose size mod batch_size == 1
    # sends a size-1 final batch into BatchNorm (train mode) and crashes. Eval
    # loaders (is_train=False) keep drop_last=False so no scored samples are lost.
    return DataLoader(ds, batch_size=batch_size, shuffle=is_train,
                      num_workers=num_workers, collate_fn=_collate, drop_last=is_train)


def _macro_f1(model, data_loader, device):
    """ADAPTATION 3: sklearn macro-F1 replacing evaluator.measurement (print only)."""
    with torch.no_grad():
        model.eval()
        preds_all, truth_all = [], []
        for batch in data_loader:
            inputs, labels = _to_device(batch[0], device), batch[1].to(device)
            outputs, _ = model(inputs)
            preds = torch.argsort(outputs, dim=1, descending=True)[:, 0]
            preds_all.append(preds.cpu().numpy())
            truth_all.append(labels.cpu().numpy())
    preds_all = np.concatenate(preds_all)
    truth_all = np.concatenate(truth_all)
    return {"F1-score": f1_score(truth_all, preds_all, average='macro', zero_division=0)}


def build_fsnet(ckpt, cfg_path, num_classes, device):
    """Build FSNet_ETC from the source checkpoint, mirroring
    scripts/inference/run_fsnet_inference.py's model construction."""
    cfg = json.load(open(cfg_path))
    model = FSNet_ETC(num_classes=num_classes, ppi_input_channels=3, seq_len=30,
                      length_vocab=cfg.get('LENGTH_VOCAB', 256),
                      length_embed_dim=cfg.get('LENGTH_EMBED_DIM', 128),
                      gru_hidden=cfg.get('GRU_HIDDEN', 128),
                      gru_layers=cfg.get('GRU_LAYERS', 2),
                      embed_dim=cfg.get('EMBED_DIM', 256),
                      recon_alpha=cfg.get('RECON_ALPHA', 1.0),
                      use_iat=cfg.get('USE_IAT', False),
                      use_flowstats=cfg.get('USE_FLOWSTATS', False)).to(device)
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    state = sd['model_state_dict'] if isinstance(sd, dict) and 'model_state_dict' in sd else sd
    model.load_state_dict(state, strict=True)
    return model


def materialize_week(week_dir, label_mapping, use_multimodal, args, labeled):
    """Build a create_week_loader for a week and drain it into in-memory tensors.

    Returns (ppi[N,3,30], flowstats[N,44], labels[N]) or None if the week has no
    data. `labeled` only documents intent; the same tensors are used both as the
    unlabeled adapt stream (labels ignored in the loss) and the labeled GMM/eval
    stream (create_pseudo_labels uses model pseudo-labels, not these)."""
    loader = create_week_loader(
        week_dir, label_mapping,
        batch_size=args.batch_size, num_workers=args.num_workers,
        data_sample_frac=args.data_sample_frac, seed=args.seed,
        use_multimodal=use_multimodal,
    )
    if loader is None:
        return None
    ppis, fss, lbls = [], [], []
    for (ppi, flowstats), label in loader:
        ppis.append(ppi)
        fss.append(flowstats)
        lbls.append(label)
    return (torch.cat(ppis), torch.cat(fss), torch.cat(lbls).long())


def main():
    parser = argparse.ArgumentParser(description="Proteus maintenance baseline on FS-Net CESNET")
    parser.add_argument('--exp_dir',        default='exps/cesnet_fsnet_src16')
    parser.add_argument('--dataset_root',   default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    parser.add_argument('--train_week',     default='week_16')
    parser.add_argument('--source_week_dir', default='WEEK-2022-16')
    parser.add_argument('--checkpoint_name', default='best_model.pth')
    parser.add_argument('--output_dir',     default='results/inference/proteus_fsnet_w16')
    parser.add_argument('--batch_size',     type=int, default=256)
    parser.add_argument('--num_workers',    type=int, default=0)
    parser.add_argument('--data_sample_frac', type=float, default=0.1)
    parser.add_argument('--seed',           type=int, default=42)
    parser.add_argument('--embed_seed',     type=int, default=0)
    parser.add_argument('--gmm_threshold',  type=float, default=0.6)
    parser.add_argument('--device',         default='cuda:0')
    parser.add_argument('--epochs',         type=int, default=100)
    # week selection / sharding
    parser.add_argument('--weeks', type=int, nargs='+', default=None,
                        help='Explicit target week indices (overrides shard/range)')
    parser.add_argument('--week_start', type=int, default=17)
    parser.add_argument('--week_end',   type=int, default=52)
    parser.add_argument('--num_shards', type=int, default=1)
    parser.add_argument('--shard',      type=int, default=0)
    parser.add_argument('--smoke', action='store_true',
                        help='One-week (17) smoke; cut epochs unless --epochs given')
    global args, EPOCHS
    args = parser.parse_args()

    fix_seed = 2024
    random.seed(fix_seed); torch.manual_seed(fix_seed); np.random.seed(fix_seed)

    if args.smoke and '--epochs' not in _sys.argv and args.epochs == 100:
        args.epochs = 6
    EPOCHS = args.epochs

    device = torch.device(args.device if torch.cuda.is_available() or 'cpu' in args.device else 'cpu')

    exp_dir = _Path(args.exp_dir)
    dataset_root = _Path(args.dataset_root)
    output_dir = _Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = load_label_mapping(dataset_root)
    print(f"{num_classes} classes", flush=True)

    ckpt = exp_dir / args.train_week / 'weights' / args.checkpoint_name
    cfg = exp_dir / args.train_week / 'config.json'
    # FS-Net consumes the multimodal (ppi, flowstats) parquet loader (use_multimodal=True);
    # it tokenizes ppi and ignores flowstats. The config's USE_MULTIMODAL=false refers to
    # the CNN/FlowPic training distinction, NOT the inference loader choice.
    use_multimodal = True

    # frozen source weights (reloaded per week for reset-per-week protocol)
    source_model = build_fsnet(ckpt, cfg, num_classes, device)
    frozen_state = deepcopy(source_model.state_dict())
    print(f"Loaded frozen FS-Net source from {ckpt}", flush=True)

    # ORIGIN stream: source week-16 data, materialized once as in-memory tensors.
    src_dir = dataset_root / args.source_week_dir
    origin = materialize_week(src_dir, label_mapping, use_multimodal, args, labeled=True)
    assert origin is not None, f"no source data at {src_dir}"
    print(f"Origin (source {args.source_week_dir}): {origin[0].shape[0]} samples", flush=True)
    origin_loader = _load_iter((origin[0], origin[1]), origin[2], args.batch_size, True, args.num_workers)

    # week selection
    all_week_dirs = get_available_weeks(dataset_root)
    idx_of = {int(d.name.rsplit('-', 1)[-1]): d for d in all_week_dirs}
    if args.smoke:
        target_weeks = [17]
    elif args.weeks is not None:
        target_weeks = args.weeks
    else:
        target_weeks = list(range(args.week_start, args.week_end + 1))
        if args.num_shards > 1:
            target_weeks = target_weeks[args.shard::args.num_shards]
    print(f"Target weeks: {target_weeks}", flush=True)

    for w in target_weeks:
        if w not in idx_of:
            print(f"WEEK-2022-{w:02d}: not available, skipping", flush=True)
            continue
        week_dir = idx_of[w]
        out_path = output_dir / f'{week_dir.name}.npz'
        if out_path.exists():
            print(f"{week_dir.name}: exists, skipping", flush=True)
            continue

        # RESET-PER-WEEK: reload frozen source weights, independent adaptation.
        source_model.load_state_dict(frozen_state)
        adapter = ProteusAdapter(source_model).to(device)

        # week-w data as in-memory tensors (adapt=unlabeled stream, test=GMM+eval)
        wk = materialize_week(week_dir, label_mapping, use_multimodal, args, labeled=True)
        if wk is None:
            print(f"{week_dir.name}: no data, skipping", flush=True)
            continue
        ppi_w, fs_w, lbl_w = wk
        test_data = (ppi_w, fs_w)  # inputs tuple used by create_pseudo_labels masking
        adapt_loader = _load_iter((ppi_w, fs_w), torch.zeros_like(lbl_w),
                                  args.batch_size, True, args.num_workers)
        test_loader = _load_iter((ppi_w, fs_w), lbl_w, args.batch_size, False, args.num_workers)

        print(f"{week_dir.name}: adapting {EPOCHS} epochs on {ppi_w.shape[0]} samples", flush=True)
        best_f1, best_epoch = adapt_model(
            adapter, test_data, adapt_loader, origin_loader, test_loader,
            None, device, args.gmm_threshold)
        print(f"{week_dir.name}: best macro-F1 during adapt={best_f1:.4f} @ epoch {best_epoch}", flush=True)

        # EVAL + SAVE on the FINAL adapted model, reusing run_inference logic. Use a
        # FRESH create_week_loader (same frac/seed/embed_seed) so schema +
        # embedding_indices match the fsnet_source16 vanilla NPZ the p2 protocol
        # scores against.
        eval_loader = create_week_loader(
            week_dir, label_mapping,
            batch_size=args.batch_size, num_workers=args.num_workers,
            data_sample_frac=args.data_sample_frac, seed=args.seed,
            use_multimodal=use_multimodal,
        )
        true_labels, pred_labels, softmax, embeddings = run_vanilla(
            source_model, eval_loader, device)
        emb, emb_idx = _subsample_embeddings(embeddings, len(true_labels), args.embed_seed)

        final_f1 = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
        print(f"{week_dir.name}: FINAL adapted macro-F1={final_f1:.4f} "
              f"on {len(true_labels)} eval samples", flush=True)

        tmp_path = out_path.with_name(out_path.name + '.tmp')
        with open(tmp_path, 'wb') as fh:
            np.savez_compressed(
                fh,
                true_labels=true_labels, pred_labels=pred_labels, softmax=softmax,
                embeddings=emb, embedding_indices=emb_idx,
            )
        tmp_path.replace(out_path)
        print(f"{week_dir.name}: saved {len(true_labels)} samples, "
              f"{len(emb_idx)} embeddings -> {out_path}", flush=True)

    print("Done.", flush=True)


if __name__ == '__main__':
    main()
