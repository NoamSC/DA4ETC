#!/usr/bin/env python
"""
LP-FT (linear-probe-then-fine-tune) CONTINUOUS TRAINING on the FS-NET backbone.
================================================================================

WHY (cross-architecture robustness check for efficient-FT-vs-MEDIC).
  On the multimodal (1D-CNN) backbone, plain full-net fine-tune loses to MEDIC on
  severe-drift (final-quarter) weeks and LP-FT (kumar2022lpft) is the principled
  efficient continuous-training arm being tested. FS-Net (Liu et al., INFOCOM
  2019) is the MOST DIFFERENT cited backbone -- a bi-GRU recurrent encoder-decoder
  -- and its MEDIC verdict is OPPOSITE the others (narrow 0.664 > wide 0.647). If
  LP-FT also loses to MEDIC on FS-Net, "efficient continuous training doesn't beat
  head-only" holds across architectures.

WHAT (per forward week w, mirroring the leak-free balanced FT pattern of
      budget_matched_finetune_bal.py, but for the FS-Net net + its inference):
  (1) start from the FS-Net W16 source checkpoint
      (exps/cesnet_fsnet_src16/week_16/weights/best_model.pth);
  (2) LINEAR-PROBE: freeze the whole backbone, warm ONLY the classifier head for a
      few epochs on the class-BALANCED weekly bank (WeightedRandomSampler,
      weight ~ 1/bank_class_count -> uniform training prior, no current-week prior
      leak, exactly like MEDIC's balanced head);
  (3) FINE-TUNE: unfreeze the whole net and briefly fine-tune from that probed head
      with a SMALL LR (1e-5), early-stop on a bank-val split;
  (4) FROZEN-INFER on week w under the benchmark protocol (data_sample_frac=0.1,
      seed=42) with the FS-Net loader.

BANK: the SAME MEDIC-wide bank the FS-Net maintenance uses -- source-capped W16
  rows (150/class) + B=900 flat-random current-week buys/week accumulated -- but
  reconstructed as RAW (ppi, flowstats) rows via the FS-Net vanilla npz's
  embedding_indices + reproduced DataLoader shuffle order (identical row-identity
  trick to budget_matched_finetune, retargeted at results/inference/fsnet_source16).

SCORING (downstream, lpft_fsnet_score.py): all-180 macro-F1 (P2) on the FS-Net
  inference's aligned 10% subsample (the same subsample the FS-Net MEDIC arms score
  on), FQ = weeks 41..52. Anchors (backbone_fsnet_maintenance_bootstrap.json):
  deployed 0.534 / MEDIC-narrow 0.664 / MEDIC-wide 0.647 / oracle 0.817.

OUT: results/critics/lpft_fsnet/WEEK-2022-<w>.npz
     (true_labels, pred_labels, softmax float16, model_week, source).
  Skip-existing + atomic writes (killable-preemption safe).

RUN (GPU, slurm killable + --gres=gpu:1):
  python scripts/critics/lpft_fsnet.py --weeks 41 --device cuda:0 \
      --lp_epochs 6 --ft_epochs 8 --ft_patience 3 --lp_lr 1e-3 --ft_lr 1e-5 \
      --batch_size 64 --budget 900
"""
# --- repo path bootstrap ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path('/home/anatbr/students/noamshakedc/da4etc')
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import argparse
import copy
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from data_utils.cesnet_dataloader import ParquetCESNETDataset
from data_utils.cesnet_labels import load_label_mapping
from temporal_generalization import create_week_loader
from run_inference import run_vanilla
from models.fsnet_etc import FSNet_ETC

ROOT = _root
DATASET_ROOT = _Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
# FS-Net frozen-source inference dir = the "vanilla" reference (row identity + subsample).
VAN_DIR = ROOT / 'results/inference/fsnet_source16'
SRC_EXP = ROOT / 'exps/cesnet_fsnet_src16/week_16'
SRC_CKPT = SRC_EXP / 'weights' / 'best_model.pth'
SRC_CFG = SRC_EXP / 'config.json'

REF_WEEK = 16
BUDGET = 900          # per-week flat-random buys (MEDIC-wide budget)
HEAD_CAP = 150        # source rows / class in the bank
SEL_SEED = 42
HEAD_SEED = 1
N_CLASSES = 180


# --------------------------------------------------------------------------- #
# FS-Net model loader (temporal_generalization.load_model_from_checkpoint only
# knows multimodal/CNN; FS-Net is built directly, exactly like run_fsnet_inference).
# --------------------------------------------------------------------------- #
def load_fsnet(device):
    cfg = json.load(open(SRC_CFG))
    model = FSNet_ETC(
        num_classes=N_CLASSES, ppi_input_channels=3, seq_len=30,
        length_vocab=cfg.get('LENGTH_VOCAB', 256),
        length_embed_dim=cfg.get('LENGTH_EMBED_DIM', 128),
        gru_hidden=cfg.get('GRU_HIDDEN', 128),
        gru_layers=cfg.get('GRU_LAYERS', 2),
        embed_dim=cfg.get('EMBED_DIM', 256),
        recon_alpha=cfg.get('RECON_ALPHA', 1.0),
        use_iat=cfg.get('USE_IAT', False),
        use_flowstats=cfg.get('USE_FLOWSTATS', False)).to(device)
    sd = torch.load(SRC_CKPT, map_location=device, weights_only=False)
    state = sd['model_state_dict'] if isinstance(sd, dict) and 'model_state_dict' in sd else sd
    model.load_state_dict(state, strict=True)
    return model


# --------------------------------------------------------------------------- #
# Row-identity reconstruction: subsample-position -> dataset-row (FS-Net vanilla).
# Identical logic to budget_matched_finetune, retargeted at VAN_DIR (fsnet).
# --------------------------------------------------------------------------- #
def build_dataset(week, label_mapping):
    wd = DATASET_ROOT / f'WEEK-2022-{week:02d}'
    stats = wd.parent / 'normalization_stats.npz'
    return ParquetCESNETDataset([wd / 'test.parquet'], label_mapping,
                                data_sample_frac=0.1, seed=42,
                                normalization_stats=stats)


def dataset_labels(ds, label_mapping):
    """The dataset's own per-row labels (matches what ParquetCESNETDataset[row]
    returns as _lab), from the same 10%-subsampled parquet frame the loader uses."""
    return np.array([label_mapping[a] for a in ds.dfs[0]['APP']], dtype=np.int64)


def build_bank_rows(week, label_mapping, budget):
    """MEDIC-wide bank at `week`: source-capped W16 rows + accumulated flat-random
    buys, as (week, dataset_row) specs. Budget match (NOT exact-flow identity):
    buys are `budget` uniform-random DATASET rows/week and the source cap is
    HEAD_CAP/class -- the SAME counts/policy prep_flat uses -- drawn directly over
    the dataset's own 10%-subsample rows.

    Why dataset-native rows (not the vanilla-npz subsample positions): FS-Net's
    frozen inference did NOT preserve the manual_seed(42) RandomSampler permutation
    (verified: recon order != vanilla true_labels), so a subsample-position ->
    dataset-row map via emb_idx would be WRONG. Drawing dataset rows directly and
    reading labels from the dataset guarantees each served (ppi,fs) matches its
    label -- a valid, self-consistent budget match. Selection seeds mirror
    budget_matched_finetune (SEL_SEED/HEAD_SEED) so the draw is deterministic."""
    specs, labels = [], []

    # 1) source cap from week 16 (dataset-native labels, HEAD_CAP/class).
    ds16 = build_dataset(REF_WEEK, label_mapping)
    lab16 = dataset_labels(ds16, label_mapping)
    rng = np.random.default_rng(HEAD_SEED)
    for cc in np.unique(lab16):
        ii = np.where(lab16 == cc)[0]
        pick = ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)]
        for r in pick:
            specs.append((REF_WEEK, int(r)))
            labels.append(int(cc))
    ds_cache = {REF_WEEK: ds16}

    # 2) accumulated buys weeks REF+1..week: `budget` uniform-random dataset rows/wk.
    for u in range(REF_WEEK + 1, week + 1):
        dsu = build_dataset(u, label_mapping)
        labu = dataset_labels(dsu, label_mapping)
        ds_cache[u] = dsu
        srng = np.random.default_rng(SEL_SEED * 100000 + u)
        buy = srng.choice(len(labu), min(budget, len(labu)), replace=False)
        for r in buy:
            specs.append((u, int(r)))
            labels.append(int(labu[r]))
    return ds_cache, specs, np.array(labels, dtype=np.int64)


class BankDataset(torch.utils.data.Dataset):
    def __init__(self, ds_cache, specs):
        self.ds_cache = ds_cache
        self.specs = specs

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, i):
        wk, row = self.specs[i]
        (ppi, fs), _lab = self.ds_cache[wk][row]
        return (ppi, fs), _lab


# --------------------------------------------------------------------------- #
# LP-FT for one forward week.
# --------------------------------------------------------------------------- #
def _classifier_params(model):
    return list(model.classifier.parameters())


def _backbone_params(model):
    cls_ids = {id(p) for p in model.classifier.parameters()}
    return [p for p in model.parameters() if id(p) not in cls_ids]


def _run_train_epoch(model, loader, opt, crit, device, recon=False):
    model.train()
    tl, tn = 0.0, 0
    for (ppi, fs), lab in loader:
        ppi, fs, lab = ppi.to(device), fs.to(device), lab.to(device).long()
        opt.zero_grad()
        out = model([ppi, fs])
        if recon:
            loss, _, _ = model.compute_loss(out, lab, crit)
        else:
            loss = crit(out['class_preds'], lab)
        loss.backward()
        opt.step()
        tl += loss.item() * lab.size(0); tn += lab.size(0)
    return tl / max(tn, 1)


def _eval_ce(model, loader, crit, device):
    model.eval()
    tot, cor, ls = 0, 0, 0.0
    with torch.no_grad():
        for (ppi, fs), lab in loader:
            ppi, fs, lab = ppi.to(device), fs.to(device), lab.to(device).long()
            out = model([ppi, fs])['class_preds']
            ls += crit(out, lab).item() * lab.size(0)
            cor += (out.argmax(1) == lab).sum().item()
            tot += lab.size(0)
    return ls / max(tot, 1), 100.0 * cor / max(tot, 1)


def lpft_week(week, label_mapping, args):
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    ds_cache, specs, bank_labels = build_bank_rows(week, label_mapping, args.budget)
    print(f"  [bank] week {week}: {len(specs)} rows "
          f"({(bank_labels >= 0).sum()} labeled), classes present "
          f"{len(np.unique(bank_labels))}", flush=True)

    # buy-count verification (per contributing week must equal budget B)
    spec_weeks = np.array([s[0] for s in specs], dtype=np.int64)
    buy_weeks = spec_weeks[spec_weeks > REF_WEEK]
    per_buy = {int(u): int((buy_weeks == u).sum()) for u in sorted(np.unique(buy_weeks))}
    ok = all(c == args.budget for c in per_buy.values())
    print(f"  [buy-verify] B={args.budget}; per-week buys={per_buy}; ALL==B? {ok}", flush=True)

    bank_ds = BankDataset(ds_cache, specs)
    n = len(bank_ds)
    rng = np.random.default_rng(args.train_seed)
    perm = rng.permutation(n)
    n_val = max(200, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # class-balanced sampling over TRAIN rows (weight ~ 1/count -> uniform prior).
    tr_labels = bank_labels[tr_idx]
    cls_count = np.bincount(tr_labels, minlength=N_CLASSES).astype(np.float64)
    inv = np.zeros(N_CLASSES, dtype=np.float64)
    nz = cls_count > 0
    inv[nz] = 1.0 / cls_count[nz]
    sample_w = inv[tr_labels]
    sample_w = sample_w / sample_w.sum()
    print(f"  [balanced] train rows={len(tr_idx)} present classes={int(nz.sum())} "
          f"rarest={int(cls_count[nz].min())} commonest={int(cls_count[nz].max())}",
          flush=True)
    gen = torch.Generator().manual_seed(args.train_seed)
    sampler = WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double),
                                    num_samples=len(tr_idx), replacement=True, generator=gen)
    # drop_last=True: guard against a size-1 tail crashing BatchNorm in train mode.
    tr_loader = DataLoader(Subset(bank_ds, tr_idx.tolist()), batch_size=args.batch_size,
                           sampler=sampler, num_workers=0, drop_last=True)
    val_loader = DataLoader(Subset(bank_ds, val_idx.tolist()), batch_size=256,
                            shuffle=False, num_workers=0)

    model = load_fsnet(args.device)
    crit = nn.CrossEntropyLoss()

    # ---------- (2) LINEAR PROBE: freeze backbone, warm head only -------------
    for p in _backbone_params(model):
        p.requires_grad = False
    for p in _classifier_params(model):
        p.requires_grad = True
    # backbone frozen -> put whole model in eval so GRU/BN/dropout are deterministic;
    # only the linear head trains (it has no BN/dropout, so eval-mode is correct).
    model.eval()
    lp_opt = torch.optim.Adam(_classifier_params(model), lr=args.lp_lr, weight_decay=1e-4)
    for ep in range(args.lp_epochs):
        tl, tn = 0.0, 0
        for (ppi, fs), lab in tr_loader:
            ppi, fs, lab = ppi.to(args.device), fs.to(args.device), lab.to(args.device).long()
            lp_opt.zero_grad()
            logits = model([ppi, fs])['class_preds']
            loss = crit(logits, lab)
            loss.backward()
            lp_opt.step()
            tl += loss.item() * lab.size(0); tn += lab.size(0)
        vl, va = _eval_ce(model, val_loader, crit, args.device)
        print(f"    [LP] ep{ep+1}/{args.lp_epochs} train_loss={tl/max(tn,1):.4f} "
              f"val_loss={vl:.4f} val_acc={va:.2f}%", flush=True)

    # ---------- (3) FINE-TUNE: unfreeze whole net, small LR, early-stop --------
    for p in model.parameters():
        p.requires_grad = True
    ft_opt = torch.optim.Adam(model.parameters(), lr=args.ft_lr, weight_decay=1e-4)
    best_val, best_state, bad = float('inf'), None, 0
    # capture the LP solution as the fallback best (in case FT never improves val).
    best_state = copy.deepcopy(model.state_dict())
    vl0, va0 = _eval_ce(model, val_loader, crit, args.device)
    best_val = vl0
    print(f"    [FT] post-LP val_loss={vl0:.4f} val_acc={va0:.2f}% (init best)", flush=True)
    for ep in range(args.ft_epochs):
        tr_loss = _run_train_epoch(model, tr_loader, ft_opt, crit, args.device,
                                   recon=args.ft_recon)
        vl, va = _eval_ce(model, val_loader, crit, args.device)
        print(f"    [FT] ep{ep+1}/{args.ft_epochs} train_loss={tr_loss:.4f} "
              f"val_loss={vl:.4f} val_acc={va:.2f}%", flush=True)
        if vl < best_val - 1e-4:
            best_val = vl; best_state = copy.deepcopy(model.state_dict()); bad = 0
        else:
            bad += 1
            if bad >= args.ft_patience:
                print(f"    [FT] early-stop at ep{ep+1} (best val_loss {best_val:.4f})",
                      flush=True)
                break
    model.load_state_dict(best_state)

    # ---------- (4) frozen-inference on week w, benchmark protocol ------------
    wd = DATASET_ROOT / f'WEEK-2022-{week:02d}'
    loader = create_week_loader(wd, label_mapping, batch_size=64, num_workers=0,
                                data_sample_frac=0.1, seed=42, use_multimodal=True)
    true_labels, pred_labels, softmax, _ = run_vanilla(model, loader, args.device)
    return true_labels, pred_labels, softmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', type=str, default='41-52')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--lp_epochs', type=int, default=6)
    ap.add_argument('--ft_epochs', type=int, default=8)
    ap.add_argument('--ft_patience', type=int, default=3)
    ap.add_argument('--lp_lr', type=float, default=1e-3)
    ap.add_argument('--ft_lr', type=float, default=1e-5)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--budget', type=int, default=900)
    ap.add_argument('--train_seed', type=int, default=42)
    ap.add_argument('--ft_recon', action='store_true',
                    help='include FS-Net reconstruction aux loss during FT (default: CE only)')
    ap.add_argument('--out_dir', default='results/critics/lpft_fsnet')
    args = ap.parse_args()

    if '-' in args.weeks and ',' not in args.weeks:
        a, b = args.weeks.split('-'); weeks = list(range(int(a), int(b) + 1))
    else:
        weeks = [int(x) for x in args.weeks.split(',')]

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = load_label_mapping(DATASET_ROOT)
    assert num_classes == N_CLASSES, f"expected {N_CLASSES} classes, got {num_classes}"
    print(f"[cfg] LP-FT FS-Net weeks={weeks} lp_epochs={args.lp_epochs} "
          f"ft_epochs={args.ft_epochs} lp_lr={args.lp_lr} ft_lr={args.ft_lr} "
          f"B={args.budget} out={out_dir}", flush=True)

    for w in weeks:
        out = out_dir / f'WEEK-2022-{w:02d}.npz'
        if out.exists():
            print(f"[week {w}] exists, skipping", flush=True)
            continue
        print(f"\n===== LP-FT -> week {w} =====", flush=True)
        true_labels, pred_labels, softmax = lpft_week(w, label_mapping, args)
        acc = float((true_labels == pred_labels).mean())
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                softmax=softmax.astype(np.float16),
                                model_week=w, source='fsnet_w16_lpft')
        tmp.replace(out)
        print(f"[week {w}] n={len(true_labels)} acc={acc:.4f} "
              f"softmax={softmax.shape} -> {out}", flush=True)

    print("Done.", flush=True)


if __name__ == '__main__':
    main()
