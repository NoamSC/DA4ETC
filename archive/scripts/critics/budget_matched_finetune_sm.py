#!/usr/bin/env python
"""
BUDGET-MATCHED FULL-NETWORK FINE-TUNE + SOFTMAX (prior-comparison variant).
==========================================================================

Thin wrapper over budget_matched_finetune.py that is BYTE-IDENTICAL in the
fine-tune + inference path (same seed/bank/finetune/model, same benchmark
protocol), but ALSO persists the fine-tuned model's per-week SOFTMAX (float16
to save disk) so a downstream CPU scorer can compare, on the SAME fine-tuned
softmax:
  (0) RAW           = argmax(softmax)                         -> plain verdict
  (A) OUR-BBSE/RLLS = current-week estimated-prior correction
  (B) FROZEN-SOURCE = week-16 source-prior correction

argmax of the saved softmax reproduces the plain (true,pred) verdict exactly.

Output dir is DISTINCT (results/critics/budget_matched_finetune_sm/) so it does
not collide with the running main sweep's budget_matched_finetune/.

RUN (GPU, slurm killable + --gres=gpu:1):
  python scripts/critics/budget_matched_finetune_sm.py --weeks 41-43 \
      --buy_mode budget --device cuda:0 --epochs 8 --patience 3 --lr 1e-4 \
      --batch_size 64
"""
# --- repo path bootstrap (identical to the parent) ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path('/home/anatbr/students/noamshakedc/da4etc')
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import copy
import torch.nn as nn

import budget_matched_finetune as B          # reuse the exact bank/finetune logic
from temporal_generalization import (load_model_from_checkpoint,
                                      create_week_loader)
from run_inference import run_vanilla

ROOT = B.ROOT
DATASET_ROOT = B.DATASET_ROOT
SRC_CKPT = B.SRC_CKPT
SRC_CFG = B.SRC_CFG


def finetune_week_sm(week, label_mapping, num_classes, args):
    """Verbatim copy of B.finetune_week, but returns the softmax too.

    The ONLY difference vs B.finetune_week is that run_vanilla's 3rd return
    (softmax) is kept and returned. Everything upstream (seed, bank, optimizer,
    early-stop, model) is identical so argmax(softmax) == pred_labels of the
    parent script for the same (week, args)."""
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    ds_cache, specs, bank_labels = B.build_bank_rows(week, label_mapping)
    print(f"  [bank] week {week}: {len(specs)} rows "
          f"({(bank_labels >= 0).sum()} labeled), classes present "
          f"{len(np.unique(bank_labels))}", flush=True)

    bank_ds = B.BankDataset(ds_cache, specs)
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

    wd = DATASET_ROOT / f'WEEK-2022-{week:02d}'
    loader = create_week_loader(wd, label_mapping, batch_size=64, num_workers=0,
                                data_sample_frac=0.1, seed=42, use_multimodal=True)
    true_labels, pred_labels, softmax, _ = run_vanilla(model, loader, args.device)
    return true_labels, pred_labels, softmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weeks', type=str, default='41-52')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--train_seed', type=int, default=42)
    ap.add_argument('--buy_mode', choices=['exact', 'budget'], default='budget')
    ap.add_argument('--out_dir', default='results/critics/budget_matched_finetune_sm')
    args = ap.parse_args()

    # propagate the buy_mode global that build_bank_rows/sub_to_datasetrow read
    B.args_buy_mode = args.buy_mode

    if '-' in args.weeks and ',' not in args.weeks:
        a, b = args.weeks.split('-'); weeks = list(range(int(a), int(b) + 1))
    else:
        weeks = [int(x) for x in args.weeks.split(',')]

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = B.load_label_mapping(DATASET_ROOT)
    print(f"[cfg] weeks={weeks} epochs={args.epochs} lr={args.lr} "
          f"buy_mode={args.buy_mode} classes={num_classes} out={out_dir}", flush=True)

    for w in weeks:
        out = out_dir / f'WEEK-2022-{w:02d}.npz'
        if out.exists():
            print(f"[week {w}] exists, skipping", flush=True)
            continue
        print(f"\n===== fine-tune -> week {w} =====", flush=True)
        true_labels, pred_labels, softmax = finetune_week_sm(w, label_mapping,
                                                             num_classes, args)
        acc = float((true_labels == pred_labels).mean())
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                softmax=softmax.astype(np.float16),
                                model_week=w, source='w16_budget_finetune_sm')
        tmp.replace(out)
        print(f"[week {w}] n={len(true_labels)} acc={acc:.4f} "
              f"softmax={softmax.shape} -> {out}", flush=True)

    print("Done.", flush=True)


if __name__ == '__main__':
    main()
