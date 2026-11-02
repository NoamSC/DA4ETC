#!/usr/bin/env python
"""
BUDGET-MATCHED FULL-NETWORK FINE-TUNE, CLASS-BALANCED (leak-free) + SOFTMAX.
============================================================================

WHY THIS EXISTS (the leak it fixes).
  budget_matched_finetune.finetune_week trains the full net with a PLAIN
  nn.CrossEntropyLoss() over a shuffle=True DataLoader on the weekly bank. That
  bank includes ~900 UNIFORM-RANDOM current-week "buys" whose class frequencies
  ~= the TRUE current-week label distribution. So the fine-tuned model implicitly
  LEARNS the true current-week prior -- an oracle it would NOT have in deployment.
  That inflated the earlier numbers and made it UNFAIR vs MEDIC (whose head trains
  BALANCED, fit_lr balanced=True, and injects the prior POST-HOC).

THE FIX (this script).  Train class-BALANCED so the effective training prior is
  UNIFORM over the 180 classes (no leak), exactly like MEDIC's balanced head. All
  180 classes are present via the balanced source-cap rows (150/class), so balanced
  sampling is well-defined. We use a WeightedRandomSampler with weight proportional
  to 1 / bank_class_count. Everything else (seed/optimizer/epochs/patience/
  early-stop/bank/inference protocol) is IDENTICAL to the parent so the ONLY change
  is the training prior. We also persist the per-week SOFTMAX (float16) so a
  downstream CPU scorer can compare three LEGITIMATE inference priors on the SAME
  balanced softmax (pi_source = UNIFORM because trained balanced):
    (1) UNIFORM : pi_target = uniform  -> raw argmax = HONEST plain verdict.
    (2) SOURCE  : pi_target = week-16 source label distribution.
    (3) OURS    : pi_target = BBSE / RLLS estimate of the current-week prior.
  The TRUE current-week prior is NEVER accessible here.

  Based on budget_matched_finetune_sm.py (softmax-saving), but does NOT edit it
  (another agent owns _sm.py + its output dir). Reuses budget_matched_finetune's
  build_bank_rows / BankDataset / model-load verbatim.

OUT: results/critics/budget_matched_finetune_bal/WEEK-2022-<w>.npz
     (true_labels, pred_labels, softmax float16). buy_mode=budget.

RUN (GPU, slurm killable + --gres=gpu:1):
  python scripts/critics/budget_matched_finetune_bal.py --weeks 41-43 \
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
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

import budget_matched_finetune as B          # reuse the exact bank/finetune logic
from temporal_generalization import (load_model_from_checkpoint,
                                      create_week_loader)
from run_inference import run_vanilla

ROOT = B.ROOT
DATASET_ROOT = B.DATASET_ROOT
SRC_CKPT = B.SRC_CKPT
SRC_CFG = B.SRC_CFG
N_CLASSES = B.N_CLASSES


def finetune_week_bal(week, label_mapping, num_classes, args):
    """Class-BALANCED variant of B.finetune_week that also returns the softmax.

    ONLY difference vs B.finetune_week: the training DataLoader draws with a
    WeightedRandomSampler (weight ~ 1/bank_class_count) so the effective training
    prior is UNIFORM over the classes present -- no current-week prior leak. Seed,
    bank, optimizer, epochs, patience, early-stop and inference protocol are
    identical. run_vanilla's softmax return is kept."""
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    ds_cache, specs, bank_labels = B.build_bank_rows(week, label_mapping)
    print(f"  [bank] week {week}: {len(specs)} rows "
          f"({(bank_labels >= 0).sum()} labeled), classes present "
          f"{len(np.unique(bank_labels))}", flush=True)

    # ---- VERIFY the actual per-week buy count == B (the budget knob). specs are
    # (spec_week, row); source-cap rows carry spec_week==REF_WEEK, current-week
    # buys carry spec_week in REF+1..week. Count buys per contributing week and
    # confirm each equals min(B, subsample_size) == B (subsample >> B always). ---
    from budget_matched_finetune import REF_WEEK as _RW
    spec_weeks = np.array([s[0] for s in specs], dtype=np.int64)
    buy_weeks = spec_weeks[spec_weeks > _RW]
    per_buy = {int(u): int((buy_weeks == u).sum())
               for u in sorted(np.unique(buy_weeks))}
    exp_B = B.BUDGET
    ok = all(c == exp_B for c in per_buy.values())
    print(f"  [buy-verify] budget B={exp_B}; per-week buys={per_buy}; "
          f"total_buys={int((spec_weeks > _RW).sum())}; ALL==B? {ok}", flush=True)

    bank_ds = B.BankDataset(ds_cache, specs)
    n = len(bank_ds)
    rng = np.random.default_rng(args.train_seed)
    perm = rng.permutation(n)
    n_val = max(200, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # ---- class-balanced sampling weights over the TRAIN rows -------------- #
    # weight_i ~ 1 / (count of class(i) among the train rows). This makes the
    # expected class frequency in each drawn batch uniform over present classes,
    # i.e. an implicit UNIFORM training prior (== MEDIC balanced head). The rare
    # source-cap classes (150/class) guarantee all 180 classes are represented,
    # so the balanced draw is well-defined for every class in the bank.
    tr_labels = bank_labels[tr_idx]
    cls_count = np.bincount(tr_labels, minlength=N_CLASSES).astype(np.float64)
    inv = np.zeros(N_CLASSES, dtype=np.float64)
    nz = cls_count > 0
    inv[nz] = 1.0 / cls_count[nz]
    sample_w = inv[tr_labels]
    sample_w = sample_w / sample_w.sum()        # normalize (not required, tidy)
    n_present = int(nz.sum())
    print(f"  [balanced] train rows={len(tr_idx)} present classes={n_present} "
          f"rarest count={int(cls_count[nz].min())} commonest count="
          f"{int(cls_count[nz].max())}", flush=True)
    gen = torch.Generator().manual_seed(args.train_seed)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_w, dtype=torch.double),
        num_samples=len(tr_idx), replacement=True, generator=gen)

    # drop_last=True: a trailing size-1 training batch crashes BatchNorm in train
    # mode ("Expected more than 1 value per channel"). Dropping it costs <=B-1 of
    # ~22k balanced-resampled rows/epoch (negligible) and matches the successful
    # runs (which simply never landed a size-1 tail). Fixes the B300/w52 crash.
    tr_loader = DataLoader(Subset(bank_ds, tr_idx.tolist()),
                           batch_size=args.batch_size, sampler=sampler,
                           num_workers=0, drop_last=True)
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

    # ---- frozen-inference on week w, benchmark protocol (identical to oracle) ----
    wd = DATASET_ROOT / f'WEEK-2022-{week:02d}'
    loader = create_week_loader(wd, label_mapping, batch_size=64, num_workers=0,
                                data_sample_frac=0.1, seed=42, use_multimodal=True)
    true_labels, pred_labels, softmax, _ = run_vanilla(model, loader, args.device)

    # ---- reference pass on the WEEK-16 SOURCE test split (labeled) so a CPU
    # scorer can build THIS balanced model's confusion matrix for BBSE/RLLS
    # estimation of the current-week label prior. Same benchmark protocol; we
    # store (true, softmax) over the week-16 vanilla subsample indices to keep it
    # small (the scorer only needs a labeled ref for C). ----
    from budget_matched_finetune import REF_WEEK, VAN_DIR
    rwd = DATASET_ROOT / f'WEEK-2022-{REF_WEEK:02d}'
    rloader = create_week_loader(rwd, label_mapping, batch_size=64, num_workers=0,
                                 data_sample_frac=0.1, seed=42, use_multimodal=True)
    ref_true, _, ref_softmax, _ = run_vanilla(model, rloader, args.device)
    van16 = np.load(VAN_DIR / f'WEEK-2022-{REF_WEEK:02d}.npz')
    ref_sub = van16['embedding_indices']
    # guard: same full-week order as the vanilla npz (alignment sanity)
    if len(ref_true) == len(van16['true_labels']) and np.array_equal(
            ref_true, van16['true_labels']):
        ref_true = ref_true[ref_sub]
        ref_softmax = ref_softmax[ref_sub]
    return true_labels, pred_labels, softmax, ref_true, ref_softmax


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
    ap.add_argument('--budget', type=int, default=None,
                    help='per-week flat-random buy count (labels/week). Overrides '
                         'the repair_core BUDGET=900 default so build_bank_rows draws '
                         'B buys/week instead of 900. Everything else (balanced '
                         'training, softmax save, seed, source-cap) is identical. '
                         'When unset, the honest B=900 default is used.')
    ap.add_argument('--out_dir', default='results/critics/budget_matched_finetune_bal')
    args = ap.parse_args()

    # propagate the buy_mode global that build_bank_rows/sub_to_datasetrow read
    B.args_buy_mode = args.buy_mode

    # ---- per-week budget knob: override the module-level BUDGET that
    # build_bank_rows reads (min(BUDGET, len(sub_labu)) buys/week). Setting it on
    # the imported module `B` changes the constant build_bank_rows closes over. ---
    if args.budget is not None:
        B.BUDGET = int(args.budget)
        print(f"[budget] per-week flat-random buys set to B={B.BUDGET} "
              f"(default was 900)", flush=True)

    if '-' in args.weeks and ',' not in args.weeks:
        a, b = args.weeks.split('-'); weeks = list(range(int(a), int(b) + 1))
    else:
        weeks = [int(x) for x in args.weeks.split(',')]

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = B.load_label_mapping(DATASET_ROOT)
    print(f"[cfg] BALANCED weeks={weeks} epochs={args.epochs} lr={args.lr} "
          f"buy_mode={args.buy_mode} classes={num_classes} out={out_dir}", flush=True)

    for w in weeks:
        out = out_dir / f'WEEK-2022-{w:02d}.npz'
        if out.exists():
            print(f"[week {w}] exists, skipping", flush=True)
            continue
        print(f"\n===== balanced fine-tune -> week {w} =====", flush=True)
        (true_labels, pred_labels, softmax,
         ref_true, ref_softmax) = finetune_week_bal(w, label_mapping,
                                                    num_classes, args)
        acc = float((true_labels == pred_labels).mean())
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                softmax=softmax.astype(np.float16),
                                ref16_true=ref_true.astype(np.int64),
                                ref16_softmax=ref_softmax.astype(np.float16),
                                model_week=w, source='w16_budget_finetune_bal')
        tmp.replace(out)
        print(f"[week {w}] n={len(true_labels)} acc={acc:.4f} "
              f"softmax={softmax.shape} -> {out}", flush=True)

    print("Done.", flush=True)


if __name__ == '__main__':
    main()
