"""Frozen forward inference for faithful FS-Net (models/fsnet_etc.py).

Loads the source-week FS-Net checkpoint and runs it FROZEN over every forward
week, writing per-week NPZ in the canonical maintenance format (identical
keys/schema to results/inference_auditfix/week_16_vanilla_bs64):
    true_labels        (N,)
    pred_labels        (N,)
    softmax            (N, C)
    embeddings         (N//10, D)   10% subsample, deterministic embed_seed
    embedding_indices  (N//10,)

Shared input normalization (normalization_stats.npz) and the protocol loader
(data_sample_frac=0.1, seed=42) come from create_week_loader, so per-week samples
match every other frozen-source run.

Usage:
  python scripts/inference/run_fsnet_inference.py \
     --exp_dir exps/cesnet_fsnet_src16 --train_week week_16 \
     --output_dir results/inference/fsnet_source16 --min_week_index 16
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from temporal_generalization import create_week_loader, get_available_weeks
from data_utils.cesnet_labels import load_label_mapping
from models.fsnet_etc import FSNet_ETC


def subsample_embeddings(emb, n_total, seed):
    n = max(1, n_total // 10)
    idx = np.sort(np.random.RandomState(seed).choice(n_total, n, replace=False))
    return emb[idx], idx


def _move(inputs, device):
    return ([x.to(device) for x in inputs]
            if isinstance(inputs, (list, tuple)) else inputs.to(device))


def _pad_singleton(inputs):
    """Adapting methods (AdaBN/TENT/CoTTA) run BatchNorm in train mode, which raises
    `Expected more than 1 value per channel` on a size-1 batch — exactly what happens
    on a week whose sample count leaves a trailing batch of 1 (drop_last is False by
    protocol). Duplicate the lone sample to size 2 so batch-variance is defined;
    callers slice outputs back to the original count, so the duplicate never reaches
    the saved predictions."""
    if isinstance(inputs, (list, tuple)):
        if inputs[0].shape[0] == 1:
            return [torch.cat([t, t], 0) for t in inputs]
        return inputs
    if inputs.shape[0] == 1:
        return torch.cat([inputs, inputs], 0)
    return inputs


def run_vanilla(model, loader, device):
    model.eval()
    T, P, S, E = [], [], [], []
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='  batches', leave=False, ncols=100):
            inputs = _move(inputs, device)
            out = model(inputs)
            logits, feats = out['class_preds'], out['features']
            T.append(labels.numpy())
            P.append(logits.argmax(1).cpu().numpy())
            S.append(F.softmax(logits, 1).cpu().numpy())
            E.append(feats.cpu().numpy())
    return np.concatenate(T), np.concatenate(P), np.concatenate(S), np.concatenate(E)


# ── BN-stats / AdaBN diagnostic (no adaptation) ───────────────────────────────

def _configure_bnstats(model):
    """Use test-batch BN statistics but perform NO adaptation. eval() keeps dropout
    OFF; nulling running_mean/var forces BN to use batch stats (PyTorch BN uses batch
    stats whenever running_mean/var is None)."""
    model.eval()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.track_running_stats = False
            m.running_mean = m.running_var = None
    return model


def run_bnstats(model, loader, device, original_state):
    model.load_state_dict(original_state, strict=False)
    _configure_bnstats(model)
    T, P, S, E = [], [], [], []
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='  batches', leave=False, ncols=100):
            n = labels.shape[0]
            out = model(_pad_singleton(_move(inputs, device)))
            logits, feats = out['class_preds'][:n], out['features'][:n]
            T.append(labels.numpy())
            P.append(logits.argmax(1).cpu().numpy())
            S.append(F.softmax(logits, 1).cpu().numpy())
            E.append(feats.cpu().numpy())
    return np.concatenate(T), np.concatenate(P), np.concatenate(S), np.concatenate(E)


# ── TENT ───────────────────────────────────────────────────────────────────────

def _configure_tent(model):
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = m.running_var = None
    # train() turns dropout ON; TENT reads predictions from this same model, so
    # leaving dropout active would noise both the entropy gradient and the saved
    # predictions. Disable dropout while keeping BN on batch stats.
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    return model


@torch.enable_grad()
def _tent_step(inputs, model, optimizer):
    out = model(inputs)
    logits = out['class_preds']
    (-(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()).backward()
    optimizer.step(); optimizer.zero_grad()
    return out


def run_tent(model, loader, device, original_state, lr, steps):
    model.load_state_dict(original_state, strict=False)
    _configure_tent(model)
    bn_params = [p for m in model.modules()
                 if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
                 for p in m.parameters() if p.requires_grad]
    assert bn_params, "TENT: no BatchNorm parameters found"
    optimizer = torch.optim.Adam(bn_params, lr=lr)
    T, P, S, E = [], [], [], []
    for inputs, labels in tqdm(loader, desc='  batches', leave=False, ncols=100):
        n = labels.shape[0]
        inputs = _pad_singleton(_move(inputs, device))
        for _ in range(steps):
            out = _tent_step(inputs, model, optimizer)
        logits, feats = out['class_preds'][:n], out['features'][:n]
        T.append(labels.numpy())
        P.append(logits.argmax(1).detach().cpu().numpy())
        S.append(F.softmax(logits, 1).detach().cpu().numpy())
        E.append(feats.detach().cpu().numpy())
    return np.concatenate(T), np.concatenate(P), np.concatenate(S), np.concatenate(E)


# ── CoTTA ──────────────────────────────────────────────────────────────────────

def _configure_cotta(model):
    model.train()
    model.requires_grad_(True)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.track_running_stats = False
            m.running_mean = m.running_var = None
    # train() turns dropout ON for the student; saved embeddings come from this
    # student forward, so with dropout active they would be noise-corrupted and
    # non-reproducible. CoTTA's stochasticity comes from augmentation + stochastic
    # restore, not dropout, so disable dropout here.
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    return model


def _restore_bn_buffers(model):
    """Re-register BN running buffers that a previous week's _configure_cotta() set to
    None (PyTorch removes the buffer when set to None, so a later load_state_dict
    silently skips the source running_mean/var). Re-registering lets load_state_dict
    repopulate the source stats the CoTTA anchor requires."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) and m.running_mean is None:
            dev = m.weight.device
            m.register_buffer('running_mean', torch.zeros(m.num_features, device=dev))
            m.register_buffer('running_var', torch.ones(m.num_features, device=dev))
            m.register_buffer('num_batches_tracked',
                              torch.tensor(0, dtype=torch.long, device=dev))
            m.track_running_stats = True
    return model


def _ema_update(teacher, student, alpha):
    for tp, sp in zip(teacher.parameters(), student.parameters()):
        tp.data.mul_(alpha).add_(sp.data, alpha=1.0 - alpha)


def _augment(inputs, std):
    if isinstance(inputs, (list, tuple)):
        ppi, fs = inputs
        return [ppi + torch.randn_like(ppi) * std, fs + torch.randn_like(fs) * std]
    return inputs + torch.randn_like(inputs) * std


@torch.enable_grad()
def _cotta_step(inputs, student, teacher, anchor, optimizer,
                src_state, rst_m, ap, n_aug, noise_std):
    with torch.no_grad():
        anchor_conf = anchor(inputs)['class_preds'].softmax(1).max(1)[0].mean()
        std_ema = teacher(inputs)['class_preds'].detach()
    if anchor_conf < ap:
        aug_logits = torch.stack([
            teacher(_augment(inputs, noise_std))['class_preds'].detach()
            for _ in range(n_aug)
        ]).mean(0)
        ema_logits = aug_logits
    else:
        ema_logits = std_ema
    out = student(inputs)
    (-(ema_logits.softmax(1) * out['class_preds'].log_softmax(1)).sum(1).mean()).backward()
    optimizer.step(); optimizer.zero_grad()
    _ema_update(teacher, student, alpha=0.99)
    for nm, m in student.named_modules():
        for pn, p in m.named_parameters(recurse=False):
            if p.requires_grad:
                key = f"{nm}.{pn}" if nm else pn
                if key in src_state:
                    mask = (torch.rand(p.shape) < rst_m).to(p.device)
                    with torch.no_grad():
                        p.data.copy_(src_state[key] * mask + p.data * (~mask))
    # SAVE the clean (un-augmented) teacher prediction std_ema, NOT ema_logits.
    return {'class_preds': std_ema, 'features': out['features']}


def run_cotta(model, loader, device, original_state,
              lr, rst_m, ap, n_aug, noise_std, steps, reset):
    if reset:
        model.load_state_dict(original_state, strict=False)
    anchor = deepcopy(model)
    _restore_bn_buffers(anchor)
    anchor.load_state_dict(original_state, strict=False)
    anchor = anchor.to(device).eval()
    for p in anchor.parameters(): p.requires_grad_(False)
    _configure_cotta(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    teacher = deepcopy(model).to(device).eval()
    for p in teacher.parameters(): p.detach_()
    src_state = {k: v.to(device) for k, v in original_state.items()
                 if not any(s in k for s in ('running_mean', 'running_var', 'num_batches'))}
    T, P, S, E = [], [], [], []
    for inputs, labels in tqdm(loader, desc='  batches', leave=False, ncols=100):
        n = labels.shape[0]
        inputs = _pad_singleton(_move(inputs, device))
        for _ in range(steps):
            out = _cotta_step(inputs, model, teacher, anchor, optimizer,
                              src_state, rst_m, ap, n_aug, noise_std)
        logits, feats = out['class_preds'][:n], out['features'][:n]
        T.append(labels.numpy())
        P.append(logits.argmax(1).detach().cpu().numpy())
        S.append(F.softmax(logits, 1).detach().cpu().numpy())
        E.append(feats.detach().cpu().numpy())
    return np.concatenate(T), np.concatenate(P), np.concatenate(S), np.concatenate(E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_dir', default='exps/cesnet_fsnet_src16')
    ap.add_argument('--train_week', default='week_16')
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--output_dir', default='results/inference/fsnet_source16')
    ap.add_argument('--checkpoint_name', default='best_model.pth')
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--data_sample_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--embed_seed', type=int, default=0)
    ap.add_argument('--min_week_index', type=int, default=16)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--smoke', action='store_true', help='only first 2 forward weeks')
    ap.add_argument('--method', default='vanilla',
                    choices=['vanilla', 'bnstats', 'tent', 'cotta'])
    # TENT
    ap.add_argument('--tent_lr', type=float, default=1e-3)
    ap.add_argument('--tent_steps', type=int, default=1)
    # CoTTA
    ap.add_argument('--cotta_lr', type=float, default=1e-3)
    ap.add_argument('--cotta_steps', type=int, default=1)
    ap.add_argument('--rst_m', type=float, default=0.01)
    ap.add_argument('--ap', type=float, default=0.9)
    ap.add_argument('--n_aug', type=int, default=32)
    ap.add_argument('--noise_std', type=float, default=0.02)
    ap.add_argument('--no_reset', action='store_true',
                    help='CoTTA continual mode: keep adapted state between weeks')
    ap.add_argument('--only_week', type=int, default=None,
                    help='if set, only run this single week index (smoke testing)')
    args = ap.parse_args()

    dataset_root = _Path(args.dataset_root)
    label_map, num_classes = load_label_mapping(dataset_root)

    exp = _root / args.exp_dir / args.train_week
    cfg = json.load(open(exp / 'config.json'))
    ckpt = exp / 'weights' / args.checkpoint_name
    model = FSNet_ETC(num_classes=num_classes, ppi_input_channels=3, seq_len=30,
                      length_vocab=cfg.get('LENGTH_VOCAB', 256),
                      length_embed_dim=cfg.get('LENGTH_EMBED_DIM', 128),
                      gru_hidden=cfg.get('GRU_HIDDEN', 128),
                      gru_layers=cfg.get('GRU_LAYERS', 2),
                      embed_dim=cfg.get('EMBED_DIM', 256),
                      recon_alpha=cfg.get('RECON_ALPHA', 1.0),
                      use_iat=cfg.get('USE_IAT', False),
                      use_flowstats=cfg.get('USE_FLOWSTATS', False)).to(args.device)
    sd = torch.load(ckpt, map_location=args.device, weights_only=False)
    state = sd['model_state_dict'] if isinstance(sd, dict) and 'model_state_dict' in sd else sd
    model.load_state_dict(state, strict=True)
    print(f"loaded {ckpt}  method={args.method}")
    model.eval()
    original_state = deepcopy(model.state_dict())

    out_dir = _root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    weeks = get_available_weeks(dataset_root)
    done = 0
    cotta_reset = not args.no_reset
    for wd in weeks:
        idx = int(wd.name.rsplit('-', 1)[-1])
        if idx < args.min_week_index:
            continue
        if args.only_week is not None and idx != args.only_week:
            continue
        out_path = out_dir / f'{wd.name}.npz'
        if out_path.exists():
            print(f"  {wd.name}: exists, skip"); continue
        loader = create_week_loader(wd, label_map, batch_size=args.batch_size,
                                    num_workers=args.num_workers,
                                    data_sample_frac=args.data_sample_frac,
                                    seed=args.seed, use_multimodal=True)
        if loader is None:
            print(f"  {wd.name}: no data, skip"); continue
        print(f"  {wd.name}: inferring ({args.method})...")
        if args.method == 'vanilla':
            true_labels, pred_labels, softmax, emb = run_vanilla(model, loader, args.device)
        elif args.method == 'bnstats':
            true_labels, pred_labels, softmax, emb = run_bnstats(
                model, loader, args.device, original_state)
        elif args.method == 'tent':
            true_labels, pred_labels, softmax, emb = run_tent(
                model, loader, args.device, original_state,
                lr=args.tent_lr, steps=args.tent_steps)
        else:  # cotta
            true_labels, pred_labels, softmax, emb = run_cotta(
                model, loader, args.device, original_state,
                lr=args.cotta_lr, rst_m=args.rst_m, ap=args.ap,
                n_aug=args.n_aug, noise_std=args.noise_std,
                steps=args.cotta_steps, reset=cotta_reset)
        emb_sub, emb_idx = subsample_embeddings(emb, len(true_labels), args.embed_seed)
        tmp = out_path.with_name(out_path.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                softmax=softmax, embeddings=emb_sub, embedding_indices=emb_idx)
        tmp.replace(out_path)
        acc = float((true_labels == pred_labels).mean())
        print(f"    saved {len(true_labels)} rows, {len(emb_idx)} emb, micro-acc {acc:.4f} -> {out_path}")
        done += 1
        if args.smoke and done >= 2:
            break
    print('Done.')


if __name__ == '__main__':
    main()
