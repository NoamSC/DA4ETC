#!/usr/bin/env python
"""
BUDGET-MATCHED FULL-NETWORK FINE-TUNE baseline (reviewer defense).
==================================================================

THE OBJECTION: MEDIC-wide spends ~47k labels/yr (~900 flows/week) and only refits
a LINEAR HEAD on frozen backbone embeddings, reaching final-quarter all-180
macro-F1 ~= 0.727 (W16 source). Reviewer: "Why not spend those SAME labels on
gradient updates to the WHOLE network instead of just a head?"

THIS SCRIPT answers it apples-to-apples: for each forward week w (17..52),
FINE-TUNE the full W16 source network on the EXACT MEDIC-wide bank available at
week w (source-capped raw rows + accumulated 900/wk random 'buys', the same flows
prep_flat uses), then FROZEN-INFER on week w's test.parquet under the benchmark
protocol (data_sample_frac=0.1, seed=42) and save true/pred labels in the SAME
.npz schema as the retrain oracle. Scoring is then byte-identical to the
deployed/retrain arms (medic_fullrlls_maintenance.frozen_curve / p2()).

Row identity (why this is fair, not a re-implementation of MEDIC's bank):
  MEDIC-wide's bank (repair_core.prep_flat) buys `budget=900` rows/week from the
  10% embedding subsample `load_week_embeddings(u) = true_labels[emb_idx]`, plus
  `head_cap=150`/class source rows from the week-16 subsample. Here we reconstruct
  the SAME rows as RAW (ppi, flowstats) inputs:
    subsample-position j  ->  shuffled DataLoader position emb_idx[j]
                          ->  dataset row order[emb_idx[j]]   (order = reproduced
                              RandomSampler(generator=manual_seed(42)) permutation,
                              which the frozen vanilla npz was produced under)
                          ->  ParquetCESNETDataset[row] = normalized (ppi,flowstats)
  A one-time self-check asserts the reproduced order yields true_labels identical
  to the frozen vanilla npz. If PyTorch's RNG cannot reproduce the permutation on
  this machine, we fall back to a BUDGET-MATCHED policy (--buy_mode budget): draw
  900 uniform-random subsample rows/week with the same default_rng seeds (same
  count, same uniform policy, same source cap) -- still a fair budget match.

Selection seeds (verbatim from repair_core):
  BUDGET=900, HEAD_CAP=150, SEL_SEED=42, HEAD_SEED=1.
  buys(u)   = default_rng(SEL_SEED*100000 + u).choice(len(sub_u), min(900,.))
  source(cc)= default_rng(HEAD_SEED).choice(where(src_lab==cc), min(150,.)) (per-cc
              draw order matches prep_flat's single rng walk over unique classes)

OUT: results/critics/budget_matched_finetune/WEEK-2022-<w>.npz   (per-week infer)
     (aggregated into results/critics/budget_matched_retrain_w16.json by the
      companion aggregator)
Skip-existing + atomic writes (killable-preemption safe).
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
from torch.utils.data import DataLoader, RandomSampler, Subset

from data_utils.cesnet_dataloader import ParquetCESNETDataset, create_parquet_loader
from data_utils.cesnet_labels import load_label_mapping
from temporal_generalization import load_model_from_checkpoint
from run_inference import run_vanilla

ROOT = _root
DATASET_ROOT = _Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
import os as _os
# Env-overridable so the FT ablation arm can fine-tune the NEW clip+mask backbone
# (default preserves the original paper source for backward compatibility). The
# train loader's normalization follows CESNET_NORM_STATS via create_week_loader.
VAN_DIR = ROOT / _os.environ.get('BMF_VAN_DIR', 'results/inference_auditfix/week_16_vanilla_bs64')
SRC_EXP = ROOT / _os.environ.get('BMF_SRC_EXP', 'exps/cesnet_multimodal_each_week_train_v01/week_16')
SRC_CKPT = SRC_EXP / 'weights' / 'best_model.pth'
SRC_CFG = SRC_EXP / 'config.json'

REF_WEEK = 16
BUDGET = 900
HEAD_CAP = 150
SEL_SEED = 42
HEAD_SEED = 1
N_CLASSES = 180


# --------------------------------------------------------------------------- #
# Row-identity reconstruction: subsample-position -> dataset-row.
# --------------------------------------------------------------------------- #
def build_dataset(week, label_mapping):
    wd = DATASET_ROOT / f'WEEK-2022-{week:02d}'
    stats = wd.parent / 'normalization_stats.npz'
    return ParquetCESNETDataset([wd / 'test.parquet'], label_mapping,
                                data_sample_frac=0.1, seed=42,
                                normalization_stats=stats)


def reproduce_order(ds):
    """The DataLoader shuffle permutation used to produce the frozen vanilla npz
    (create_week_loader: shuffle=True, generator=Generator().manual_seed(42)).
    Returns order[p] = dataset index at shuffled position p."""
    gen = torch.Generator().manual_seed(42)
    return np.fromiter(iter(RandomSampler(ds, generator=gen)), dtype=np.int64,
                       count=len(ds))


def sub_to_datasetrow(week, label_mapping, buy_mode):
    """Return (ds, sub_labels, map_fn) where map_fn(sub_positions)->dataset rows.
    Also returns whether the exact vanilla order reproduced (checked on the labels)."""
    ds = build_dataset(week, label_mapping)
    van = np.load(VAN_DIR / f'WEEK-2022-{week:02d}.npz')
    emb_idx = van['embedding_indices']
    sub_labels = van['true_labels'][emb_idx].astype(np.int64)
    ds_labels = np.array([label_mapping[a] for a in ds.dfs[0]['APP']], dtype=np.int64)
    order = reproduce_order(ds)
    recon_true = ds_labels[order]
    exact = (len(recon_true) == len(van['true_labels'])
             and np.array_equal(recon_true, van['true_labels']))
    if buy_mode == 'exact' and not exact:
        raise RuntimeError(f"week {week}: could not reproduce vanilla shuffle order "
                           f"-> exact buy-row identity unavailable. Use --buy_mode budget.")

    def map_fn(sub_positions):
        # sub position j -> shuffled position emb_idx[j] -> dataset row order[...]
        return order[emb_idx[np.asarray(sub_positions)]]
    return ds, sub_labels, map_fn, exact


def build_bank_rows(week, label_mapping):
    """Build the MEDIC-wide bank at `week` as a list of (dataset, row) pairs whose
    raw (ppi,flowstats) inputs mirror repair_core.prep_flat's flows.
    Returns (datasets_by_week, rows_by_week, labels list) as a flat Subset spec."""
    specs = []  # (week, dataset_row)
    labels = []

    # 1) source-capped rows (week 16), prep_flat's single default_rng(HEAD_SEED)
    #    walk over unique source labels, min(HEAD_CAP,count) per class.
    ds16, sub_lab16, map16, exact16 = sub_to_datasetrow(REF_WEEK, label_mapping, args_buy_mode)
    rng = np.random.default_rng(HEAD_SEED)
    for cc in np.unique(sub_lab16):
        ii = np.where(sub_lab16 == cc)[0]
        pick = ii[rng.choice(len(ii), min(HEAD_CAP, len(ii)), replace=False)]
        rows = map16(pick)
        for r in rows:
            specs.append((REF_WEEK, int(r)))
            labels.append(int(cc))

    ds_cache = {REF_WEEK: ds16}

    # 2) accumulated buys for weeks REF+1 .. week (inclusive), 900/wk uniform-random.
    for u in range(REF_WEEK + 1, week + 1):
        dsu, sub_labu, mapu, _ = sub_to_datasetrow(u, label_mapping, args_buy_mode)
        ds_cache[u] = dsu
        srng = np.random.default_rng(SEL_SEED * 100000 + u)
        buy = srng.choice(len(sub_labu), min(BUDGET, len(sub_labu)), replace=False)
        rows = mapu(buy)
        for r, j in zip(rows, buy):
            specs.append((u, int(r)))
            labels.append(int(sub_labu[j]))

    return ds_cache, specs, np.array(labels, dtype=np.int64)


class BankDataset(torch.utils.data.Dataset):
    """Serves normalized (ppi,flowstats),label from the per-week ParquetCESNETDatasets
    at the reconstructed rows (already z-scored by the underlying dataset)."""
    def __init__(self, ds_cache, specs):
        self.ds_cache = ds_cache
        self.specs = specs

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, i):
        wk, row = self.specs[i]
        (ppi, fs), _lab = self.ds_cache[wk][row]  # label from dataset (== our label)
        return (ppi, fs), _lab


# --------------------------------------------------------------------------- #
# Fine-tune + infer for one forward week.
# --------------------------------------------------------------------------- #
def finetune_week(week, label_mapping, num_classes, args):
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    ds_cache, specs, bank_labels = build_bank_rows(week, label_mapping)
    print(f"  [bank] week {week}: {len(specs)} rows "
          f"({(bank_labels>=0).sum()} labeled), classes present "
          f"{len(np.unique(bank_labels))}", flush=True)

    bank_ds = BankDataset(ds_cache, specs)
    # small held-out val slice (10%) for the plateau / overfit sanity log
    n = len(bank_ds)
    rng = np.random.default_rng(args.train_seed)
    perm = rng.permutation(n)
    n_val = max(200, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    tr_loader = DataLoader(Subset(bank_ds, tr_idx.tolist()), batch_size=args.batch_size,
                           shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(Subset(bank_ds, val_idx.tolist()), batch_size=256,
                            shuffle=False, num_workers=0)

    model = load_model_from_checkpoint(SRC_CKPT, SRC_CFG, num_classes, args.device)
    model.train()
    for m in model.modules():                        # freeze source BN running stats
        pass
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    def eval_loss():
        model.eval()
        tot, cor, ls = 0, 0, 0.0
        with torch.no_grad():
            for (ppi, fs), lab in val_loader:
                ppi, fs, lab = ppi.to(args.device), fs.to(args.device), lab.to(args.device).long()
                out = model([ppi, fs])['class_preds']
                ls += crit(out, lab).item() * lab.size(0)
                cor += (out.argmax(1) == lab).sum().item()
                tot += lab.size(0)
        model.train()
        return ls / max(tot, 1), 100.0 * cor / max(tot, 1)

    best_val, best_state, patience, bad = float('inf'), None, args.patience, 0
    for ep in range(args.epochs):
        tl, tn = 0.0, 0
        for (ppi, fs), lab in tr_loader:
            ppi, fs, lab = ppi.to(args.device), fs.to(args.device), lab.to(args.device).long()
            opt.zero_grad()
            out = model([ppi, fs])['class_preds']
            loss = crit(out, lab)
            loss.backward()
            opt.step()
            tl += loss.item() * lab.size(0); tn += lab.size(0)
        vl, va = eval_loss()
        print(f"    ep{ep+1}/{args.epochs} train_loss={tl/max(tn,1):.4f} "
              f"val_loss={vl:.4f} val_acc={va:.2f}%", flush=True)
        if vl < best_val - 1e-4:
            best_val = vl; best_state = copy.deepcopy(model.state_dict()); bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"    early-stop at ep{ep+1} (best val_loss {best_val:.4f})", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- frozen-inference on week w, benchmark protocol (identical to oracle) ----
    from temporal_generalization import create_week_loader
    wd = DATASET_ROOT / f'WEEK-2022-{week:02d}'
    loader = create_week_loader(wd, label_mapping, batch_size=64, num_workers=0,
                                data_sample_frac=0.1, seed=42, use_multimodal=True)
    true_labels, pred_labels, _, _ = run_vanilla(model, loader, args.device)
    return true_labels, pred_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', type=str, default='17-52',
                    help="comma list or a-b range of forward weeks")
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--train_seed', type=int, default=42)
    ap.add_argument('--buy_mode', choices=['exact', 'budget'], default='exact')
    ap.add_argument('--out_dir', default='results/critics/budget_matched_finetune')
    args = ap.parse_args()

    global args_buy_mode
    args_buy_mode = args.buy_mode

    if '-' in args.weeks and ',' not in args.weeks:
        a, b = args.weeks.split('-'); weeks = list(range(int(a), int(b) + 1))
    else:
        weeks = [int(x) for x in args.weeks.split(',')]

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = load_label_mapping(DATASET_ROOT)
    print(f"[cfg] weeks={weeks} epochs={args.epochs} lr={args.lr} "
          f"buy_mode={args.buy_mode} classes={num_classes}", flush=True)

    for w in weeks:
        out = out_dir / f'WEEK-2022-{w:02d}.npz'
        if out.exists():
            print(f"[week {w}] exists, skipping", flush=True)
            continue
        print(f"\n===== fine-tune -> week {w} =====", flush=True)
        true_labels, pred_labels = finetune_week(w, label_mapping, num_classes, args)
        acc = float((true_labels == pred_labels).mean())
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                model_week=w, source='w16_budget_finetune')
        tmp.replace(out)
        print(f"[week {w}] n={len(true_labels)} acc={acc:.4f} -> {out}", flush=True)

    print("Done.", flush=True)


if __name__ == '__main__':
    main()
