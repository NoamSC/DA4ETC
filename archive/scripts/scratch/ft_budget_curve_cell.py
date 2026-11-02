#!/usr/bin/env python
"""
FULL-NETWORK FINE-TUNE vs LABEL-BUDGET curve -- ONE (N, week) CELL.
===================================================================
Companion to scripts/critics/retrain_budget_curve.py (from-scratch retrain). This
is the SAME diagonal train-w / eval-w budget protocol, but instead of a fresh
random init we FINE-TUNE THE WHOLE wk16 SOURCE NETWORK at budget N. Everything
else -- N-per-app stratified subsample, class-balanced sampler, leak-free 70/30
split, benchmark eval loader (data_sample_frac=0.1, seed=42), all-180 macro-F1 --
is byte-identical to the retrain script so the FT curve and the retrain curve are
directly comparable on one axis.

Why a per-CELL runner: the sweep is (budget N) x (eval week) = a 2-D grid. One
SLURM array task handles ONE (N, week) cell so the whole grid runs in parallel on
`killable`. Each cell fine-tunes the full net at budget N for its week, frozen-
infers on that week's test, and writes a small per-cell json:
  results/critics_repro/ft_budget_curve/cell_N<N>_w<week>.json
Skip-existing + atomic writes => resumable / preemption-safe.

Difference from retrain_budget_curve.py:
  * NO _reinit(): we KEEP the source weights (this is fine-tuning, not scratch).
  * SRC_CKPT weights ARE loaded (env BMF_SRC_EXP / RETRAIN_SRC_EXP), the source
    the other repro jobs use (exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16).
  * fine-tune LR default 1e-4 (vs scratch 1e-3), matching the budget-matched FT
    machinery (budget_matched_finetune.py).
  * TRAIN + EVAL normalization both honor CESNET_NORM_STATS (clip+mask repro).

OUT (per cell): results/critics_repro/ft_budget_curve/cell_N<N>_w<week>.json
  { budget_per_app, model_week, macro_f1, total_train_rows, acc, source }
Aggregate with scripts/scratch/aggregate_ft_budget_curve.py.

RUN (GPU, killable + --gres=gpu:1), one array task per (N, week) cell:
  python scripts/scratch/ft_budget_curve_cell.py --week 41 --budget 500 \
     --device cuda:0 --epochs 8 --patience 3 --lr 1e-4
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path('/home/anatbr/students/noamshakedc/da4etc')
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import copy
import json
import os
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from data_utils.cesnet_dataloader import ParquetCESNETDataset
from data_utils.cesnet_labels import load_label_mapping
from temporal_generalization import load_model_from_checkpoint, create_week_loader
from run_inference import run_vanilla

ROOT = _root
DATASET_ROOT = _Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
# Source model to FINE-TUNE (its weights ARE used, unlike the from-scratch curve).
# Env-overridable; default = the NEW clip+mask wk16 repro source.
SRC_EXP = ROOT / os.environ.get('BMF_SRC_EXP',
                                os.environ.get('RETRAIN_SRC_EXP',
                                               'exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16'))
SRC_CKPT = SRC_EXP / 'weights' / 'best_model.pth'
SRC_CFG = SRC_EXP / 'config.json'
# TRAIN loader must use the SAME normalization as eval (create_week_loader honors
# CESNET_NORM_STATS) or the budget curve is corrupted by a normalization mismatch.
NORM_STATS = DATASET_ROOT / os.environ.get('CESNET_NORM_STATS', 'normalization_stats.npz')

N_CLASSES = 180


def macro_f1(true, pred, n_classes=N_CLASSES):
    """all-180 macro-F1 (per-class F1 mean, 0 for absent) -- byte-identical to
    scripts/scratch/build_kchoice_repro_jsons.macro_f1 (the retrain aggregator)."""
    true = np.asarray(true); pred = np.asarray(pred)
    f1s = []
    for c in range(n_classes):
        tp = np.count_nonzero((pred == c) & (true == c))
        fp = np.count_nonzero((pred == c) & (true != c))
        fn = np.count_nonzero((pred != c) & (true == c))
        if tp + fp + fn == 0:
            f1s.append(0.0); continue
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * p * r / (p + r) if (p + r) else 0.0)
    return float(np.mean(f1s))


def build_nperapp_parquet(week, label_mapping, n_max, seed, tmp_dir):
    """Stream WEEK-w train.parquet by row group; write a temp parquet with up to
    n_max rows PER APP (stratified, seeded). Verbatim protocol from
    retrain_budget_curve.build_nperapp_parquet (nested first-N subsets)."""
    train_path = DATASET_ROOT / f'WEEK-2022-{week:02d}' / 'train.parquet'
    pf = pq.ParquetFile(train_path)
    apps = np.asarray(pf.read(columns=['APP']).column('APP').to_pylist(), dtype=object)
    valid = np.array([a in label_mapping for a in apps])
    idx_all = np.nonzero(valid)[0]
    lab_all = np.array([label_mapping[apps[i]] for i in idx_all], dtype=np.int64)

    rng = np.random.default_rng(seed)
    selected = []
    for c in np.unique(lab_all):
        rows_c = idx_all[lab_all == c]
        take = min(n_max, len(rows_c))
        pick = rng.choice(len(rows_c), take, replace=False)
        selected.extend(rows_c[np.sort(pick)].tolist())
    selected = np.sort(np.array(selected, dtype=np.int64))
    sel_set = set(selected.tolist())
    print(f"  [subset] week {week}: {len(selected)} rows (<= {n_max}/app)", flush=True)

    import pyarrow as pa
    batches, base = [], 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        local = [i - base for i in range(base, base + n) if i in sel_set]
        if local:
            batches.append(pf.read_row_group(rg).take(local))
        base += n
    filtered = pa.concat_tables(batches)
    tmp_path = _Path(tmp_dir) / f'ft_nperapp_w{week}_N{n_max}_s{seed}.parquet'
    pq.write_table(filtered, tmp_path)
    print(f"  [subset] wrote {tmp_path} ({filtered.num_rows} rows)", flush=True)
    return tmp_path


def finetune(train_ds, sub_idx, sub_labels, num_classes, args):
    """Class-balanced FULL-NETWORK fine-tune from the wk16 source (weights KEPT).
    Same sampler / val-split / early-stop as retrain_budget_curve._train_wrapper,
    minus the _reinit() -- so this is genuine fine-tuning, not from-scratch."""
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    sub_idx = np.asarray(sub_idx, dtype=np.int64)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(sub_idx))
    n_val = max(200, len(sub_idx) // 10)
    val_pos, tr_pos = perm[:n_val], perm[n_val:]
    tr_idx = sub_idx[tr_pos]; val_idx = sub_idx[val_pos]; tr_lab = sub_labels[tr_pos]

    cls_count = np.bincount(tr_lab, minlength=num_classes).astype(np.float64)
    inv = np.zeros(num_classes); nz = cls_count > 0; inv[nz] = 1.0 / cls_count[nz]
    sample_w = inv[tr_lab]; sample_w = sample_w / sample_w.sum()
    gen = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double),
                                    num_samples=len(tr_idx), replacement=True, generator=gen)
    tr_loader = DataLoader(Subset(train_ds, tr_idx.tolist()), batch_size=args.batch_size,
                           sampler=sampler, num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(Subset(train_ds, val_idx.tolist()), batch_size=256,
                            shuffle=False, num_workers=args.num_workers)
    print(f"    [ft] rows={len(tr_idx)} val={len(val_idx)} present={int(nz.sum())}", flush=True)

    # KEEP source weights (fine-tune the whole net) -- the one line that differs
    # from the from-scratch retrain (which calls _reinit here).
    model = load_model_from_checkpoint(SRC_CKPT, SRC_CFG, num_classes, args.device)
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
        print(f"      ep{ep+1}/{args.epochs} tl={tl/max(tn,1):.4f} vl={vl:.4f} va={va:.2f}%", flush=True)
        if vl < best_val - 1e-4:
            best_val = vl; best_state = copy.deepcopy(model.state_dict()); bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"      early-stop ep{ep+1} (best {best_val:.4f})", flush=True); break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', type=int, required=True)
    ap.add_argument('--budget', type=int, required=True, help='N labels per app')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--tmp_dir', default=os.environ.get('CLAUDE_JOB_DIR', '/tmp') + '/tmp')
    ap.add_argument('--out_dir', default='results/critics_repro/ft_budget_curve')
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir; out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'cell_N{args.budget}_w{args.week}.json'
    if out.exists():
        print(f"[cell N={args.budget} w={args.week}] exists, skipping -> {out}", flush=True)
        return

    _Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)
    label_mapping, num_classes = load_label_mapping(DATASET_ROOT)
    print(f"[cfg] week={args.week} budget={args.budget} classes={num_classes} "
          f"epochs={args.epochs} lr={args.lr} seed={args.seed} "
          f"src={SRC_EXP} norm={NORM_STATS.name}", flush=True)

    tmp_path = build_nperapp_parquet(args.week, label_mapping, args.budget,
                                     args.seed, args.tmp_dir)
    train_ds = ParquetCESNETDataset([tmp_path], label_mapping, normalization_stats=NORM_STATS)
    labarr = np.concatenate([
        np.array([label_mapping[a] for a in df['APP'].tolist()], dtype=np.int64)
        for df in train_ds.dfs])
    assert len(labarr) == len(train_ds)
    sub = np.arange(len(labarr), dtype=np.int64)  # temp parquet already <= N/app
    total = int(len(sub))
    print(f"===== FT week {args.week}  N={args.budget}/app  ({total} train rows) =====", flush=True)

    model = finetune(train_ds, sub, labarr, num_classes, args)

    wd = DATASET_ROOT / f'WEEK-2022-{args.week:02d}'
    eval_loader = create_week_loader(wd, label_mapping, batch_size=64,
                                     num_workers=args.num_workers,
                                     data_sample_frac=0.1, seed=42, use_multimodal=True)
    true_labels, pred_labels, _softmax, _ = run_vanilla(model, eval_loader, args.device)
    f1 = macro_f1(true_labels, pred_labels)
    acc = float((true_labels == pred_labels).mean())

    rec = dict(budget_per_app=args.budget, model_week=args.week,
               macro_f1=f1, total_train_rows=total, acc=acc,
               n_eval=int(len(true_labels)),
               source='w16_full_network_finetune_nperapp',
               src_exp=str(SRC_EXP.relative_to(ROOT)), norm=NORM_STATS.name,
               lr=args.lr, epochs=args.epochs, seed=args.seed)
    tmp = out.with_name(out.name + '.tmp')
    json.dump(rec, open(tmp, 'w'), indent=2)
    tmp.replace(out)
    print(f"[cell N={args.budget} w={args.week}] macro_f1={f1:.4f} acc={acc:.4f} "
          f"rows={total} -> {out}", flush=True)


if __name__ == '__main__':
    main()
