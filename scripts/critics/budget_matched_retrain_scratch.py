#!/usr/bin/env python
"""
BUDGET-MATCHED FULL *RETRAIN* (from-scratch), CLASS-BALANCED (leak-free) + SOFTMAX.
==================================================================================
The missing Table-III row. The FT sweep (budget_matched_finetune_bal.py) answers
"spend MEDIC-wide's ~47k labels/yr on FINE-TUNING the W16-source net"; the oracle
answers "retrain on the FULL week data (~8.28M/yr)". Neither answers the reviewer's
"what does 47k labels buy under a REAL retrain FROM SCRATCH?".

This script IS the budget-matched full retrain: for each forward week w, build the
SAME MEDIC-wide bank available at w (source-cap 150/class from W16 + accumulated
~900 buys/wk => ~47-58k labelled rows), then train a FRESH RANDOM-INIT
Multimodal_CESNET (NOT the source checkpoint) with the SAME class-BALANCED,
leak-free protocol as budget_matched_finetune_bal.py, and frozen-infer under the
benchmark protocol. So the ONLY difference vs the FT row is random-init vs
source-init -> it isolates the value of the pretrained backbone on the 47k budget.

More epochs than the FT run (from-scratch needs them; early-stop on the bank-val
split decides). Everything else (bank, balanced sampler, seed, inference) identical
to _bal.py; imports its helper VERBATIM and only swaps the model init.

OUT: results/critics/budget_matched_retrain_scratch/WEEK-2022-<w>.npz
     (true_labels, pred_labels, softmax float16). buy_mode=budget, B=900.
RUN (GPU, slurm killable + --gres=gpu:1):
  python scripts/critics/budget_matched_retrain_scratch.py --weeks 41,44,47,50,52 \
      --buy_mode budget --device cuda:0 --epochs 60 --patience 8 --lr 1e-3
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path('/home/anatbr/students/noamshakedc/da4etc')
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

import budget_matched_finetune as B
import budget_matched_finetune_bal as BAL     # reuse bank/sampler/inference verbatim
from temporal_generalization import load_model_from_checkpoint, create_week_loader
from run_inference import run_vanilla

ROOT = B.ROOT
DATASET_ROOT = B.DATASET_ROOT
SRC_CKPT = B.SRC_CKPT
SRC_CFG = B.SRC_CFG
N_CLASSES = B.N_CLASSES


def _reinit(module):
    """Recursively re-initialise every submodule that exposes reset_parameters().
    Covers Conv1d / Linear / BatchNorm1d / GRU etc. -> a FRESH random-init model of
    the identical architecture (no source weights)."""
    n = 0
    for m in module.modules():
        if m is module:
            continue
        if hasattr(m, 'reset_parameters') and callable(m.reset_parameters):
            m.reset_parameters(); n += 1
    return n


def retrain_week_scratch(week, label_mapping, num_classes, args):
    """Identical to BAL.finetune_week_bal EXCEPT the model is RANDOM-INIT (retrain
    from scratch) instead of loaded from the W16 source checkpoint. We reuse the
    bank build + balanced sampler + train loop + inference by cloning the tested
    body and swapping only the two model-init lines."""
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    ds_cache, specs, bank_labels = B.build_bank_rows(week, label_mapping)
    print(f"  [bank] week {week}: {len(specs)} rows "
          f"({(bank_labels >= 0).sum()} labeled) -- this IS the ~47k budget",
          flush=True)
    from budget_matched_finetune import REF_WEEK as _RW
    spec_weeks = np.array([s[0] for s in specs], dtype=np.int64)
    buy_weeks = spec_weeks[spec_weeks > _RW]
    per_buy = {int(u): int((buy_weeks == u).sum()) for u in sorted(np.unique(buy_weeks))}
    print(f"  [buy-verify] B={B.BUDGET}; total_buys={int((spec_weeks>_RW).sum())}; "
          f"ALL==B? {all(c==B.BUDGET for c in per_buy.values())}", flush=True)

    bank_ds = B.BankDataset(ds_cache, specs)
    n = len(bank_ds)
    rng = np.random.default_rng(args.train_seed)
    perm = rng.permutation(n)
    n_val = max(200, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_labels = bank_labels[tr_idx]
    cls_count = np.bincount(tr_labels, minlength=N_CLASSES).astype(np.float64)
    inv = np.zeros(N_CLASSES, dtype=np.float64)
    nz = cls_count > 0
    inv[nz] = 1.0 / cls_count[nz]
    sample_w = inv[tr_labels]; sample_w = sample_w / sample_w.sum()
    print(f"  [balanced] train rows={len(tr_idx)} present classes={int(nz.sum())}",
          flush=True)
    gen = torch.Generator().manual_seed(args.train_seed)
    sampler = WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double),
                                    num_samples=len(tr_idx), replacement=True, generator=gen)
    tr_loader = DataLoader(Subset(bank_ds, tr_idx.tolist()), batch_size=args.batch_size,
                           sampler=sampler, num_workers=0, drop_last=True)
    val_loader = DataLoader(Subset(bank_ds, val_idx.tolist()), batch_size=256,
                            shuffle=False, num_workers=0)

    # ==== THE ONLY CHANGE vs _bal.py: fresh random init, not source weights ====
    model = load_model_from_checkpoint(SRC_CKPT, SRC_CFG, num_classes, args.device)
    n_reset = _reinit(model)
    print(f"  [scratch] re-initialised {n_reset} submodules (random init; source "
          f"weights discarded)", flush=True)
    # ===========================================================================
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    def eval_loss():
        model.eval(); tot = cor = 0; ls = 0.0
        with torch.no_grad():
            for (ppi, fs), lab in val_loader:
                ppi, fs, lab = ppi.to(args.device), fs.to(args.device), lab.to(args.device).long()
                out = model([ppi, fs])['class_preds']
                ls += crit(out, lab).item() * lab.size(0)
                cor += (out.argmax(1) == lab).sum().item(); tot += lab.size(0)
        model.train(); return ls / max(tot, 1), 100.0 * cor / max(tot, 1)

    best_val, best_state, bad = float('inf'), None, 0
    for ep in range(args.epochs):
        tl, tn = 0.0, 0
        for (ppi, fs), lab in tr_loader:
            ppi, fs, lab = ppi.to(args.device), fs.to(args.device), lab.to(args.device).long()
            opt.zero_grad()
            out = model([ppi, fs])['class_preds']
            loss = crit(out, lab); loss.backward(); opt.step()
            tl += loss.item() * lab.size(0); tn += lab.size(0)
        vl, va = eval_loss()
        print(f"    ep{ep+1}/{args.epochs} train_loss={tl/max(tn,1):.4f} "
              f"val_loss={vl:.4f} val_acc={va:.2f}%", flush=True)
        if vl < best_val - 1e-4:
            best_val = vl; best_state = copy.deepcopy(model.state_dict()); bad = 0
        else:
            bad += 1
            if bad >= args.patience:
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
    ap.add_argument('--weeks', type=str, default='41,44,47,50,52')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)     # higher LR for from-scratch
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--train_seed', type=int, default=42)
    ap.add_argument('--buy_mode', choices=['exact', 'budget'], default='budget')
    ap.add_argument('--budget', type=int, default=None)
    ap.add_argument('--out_dir', default='results/critics/budget_matched_retrain_scratch')
    args = ap.parse_args()

    B.args_buy_mode = args.buy_mode
    if args.budget is not None:
        B.BUDGET = int(args.budget)
        print(f"[budget] per-week buys B={B.BUDGET}", flush=True)

    if '-' in args.weeks and ',' not in args.weeks:
        a, b = args.weeks.split('-'); weeks = list(range(int(a), int(b) + 1))
    else:
        weeks = [int(x) for x in args.weeks.split(',')]

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    label_mapping, num_classes = B.load_label_mapping(DATASET_ROOT)
    print(f"[cfg] SCRATCH-RETRAIN weeks={weeks} epochs={args.epochs} lr={args.lr} "
          f"buy_mode={args.buy_mode} classes={num_classes} out={out_dir}", flush=True)

    for w in weeks:
        out = out_dir / f'WEEK-2022-{w:02d}.npz'
        if out.exists():
            print(f"[week {w}] exists, skipping", flush=True); continue
        print(f"\n===== FROM-SCRATCH retrain -> week {w} =====", flush=True)
        true_labels, pred_labels, softmax = retrain_week_scratch(
            w, label_mapping, num_classes, args)
        acc = float((true_labels == pred_labels).mean())
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                softmax=softmax.astype(np.float16),
                                model_week=w, source='w16_budget_retrain_scratch')
        tmp.replace(out)
        print(f"[week {w}] n={len(true_labels)} acc={acc:.4f} -> {out}", flush=True)
    print("Done.", flush=True)


if __name__ == '__main__':
    main()
