#!/usr/bin/env python
"""
RETRAIN-vs-LABEL-BUDGET SCALING CURVE (the missing common-cost axis).
=====================================================================
Counter-argument this addresses (reviewer / paper critique):

  "The headline '0.3% of the labels' compares MEDIC's ~27,800 testbed labels to
   the FULL reference week's 8.28M -- but those 8.28M were FREE SNI auto-labels.
   Under ECH (the paper's own premise) nobody retrains on 8.28M testbed flows
   either. The honest comparison is MEDIC's testbed flows vs. however many
   TESTBED flows a retrain actually needs -- and that number is never
   established; there is no retraining-vs-label-budget scaling curve anywhere.
   180 apps x 500 flows = 90k (~3x MEDIC) would plausibly win."

THIS SCRIPT builds that curve. It is a BUDGET-SCALED version of the paper's
"retrain weekly (oracle)" arm (results/inference/weekly_retrain_diagonal): the
oracle trains a fresh model on a week's FULL data (~8.28M/yr equivalent) and
evaluates it on that same week (the diagonal). Here we do the IDENTICAL diagonal
protocol but train the fresh model on only N labeled flows PER APPLICATION
(N in {100,250,500,1000,2000}), so we can read off how many testbed flows a
from-scratch retrain needs to reach MEDIC-narrow (FQ 5-wk subset 0.710) and
MEDIC-wide (0.717); the N->full point is the existing oracle (0.790, 5-wk).

Protocol match (leak-free by construction):
  * TRAIN on WEEK-w train.parquet (a stratified N-per-app subsample).
  * EVAL  on WEEK-w test.parquet, benchmark protocol data_sample_frac=0.1,
    seed=42 (create_week_loader) -> byte-identical scoring to every other arm
    via repair_core.macro_f1_all / medic_fullrlls_maintenance.p2().
  * train/test are the dataset's own 70/30 disjoint splits -> no leakage.
  * SAME normalization_stats.npz as eval (upstream parity).
  * Fresh RANDOM init (retrain from scratch), same optimizer/epochs/patience as
    budget_matched_retrain_scratch.py (the accepted, critic-passed retrain code).

Nesting: one heavy read per week builds a temp parquet with <=N_max/app rows;
smaller budgets take the first N per class from it (deterministic, nested), so
the whole per-week budget sweep costs ONE parquet read + one fresh train per N.

OUT: results/critics/retrain_budget_curve/WEEK-<w>_N<N>.npz  (true/pred/softmax)
     aggregate with score_retrain_budget_curve.py -> retrain_budget_curve.json
RUN (GPU, killable + --gres=gpu:1), one array task per week:
  python scripts/critics/retrain_budget_curve.py --week 41 \
     --budgets 100,250,500,1000,2000 --device cuda:0 --epochs 60 --patience 8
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
import os as _os
# Env-overridable so the repro run trains on the NEW clip+mask backbone. Default
# preserves the original paper source (old z-score) for backward compatibility.
SRC_EXP = ROOT / _os.environ.get('RETRAIN_SRC_EXP', 'exps/cesnet_multimodal_each_week_train_v01/week_16')
SRC_CKPT = SRC_EXP / 'weights' / 'best_model.pth'
SRC_CFG = SRC_EXP / 'config.json'
# CRITICAL: the TRAIN loader must use the SAME normalization as eval (which honors
# CESNET_NORM_STATS via create_week_loader) or the from-scratch budget curve is
# corrupted by a train/eval normalization mismatch.
NORM_STATS = DATASET_ROOT / _os.environ.get('CESNET_NORM_STATS', 'normalization_stats.npz')


def _reinit(module):
    """Fresh random init of every submodule exposing reset_parameters()
    (Conv1d/Linear/BatchNorm1d/GRU/...). Verbatim from
    budget_matched_retrain_scratch._reinit -> a genuine from-scratch model."""
    n = 0
    for m in module.modules():
        if m is module:
            continue
        if hasattr(m, 'reset_parameters') and callable(m.reset_parameters):
            m.reset_parameters(); n += 1
    return n


def build_nperapp_parquet(week, label_mapping, n_max, seed, tmp_dir):
    """Stream WEEK-w train.parquet by row group and write a temp parquet holding
    up to n_max rows PER APPLICATION (stratified, seeded). Returns temp path +
    per-class available counts. Memory-bounded to one row group at a time."""
    train_path = DATASET_ROOT / f'WEEK-2022-{week:02d}' / 'train.parquet'
    pf = pq.ParquetFile(train_path)
    # pass 1: APP labels for every row (one cheap column read)
    apps = pf.read(columns=['APP']).column('APP').to_pylist()
    apps = np.asarray(apps, dtype=object)
    valid = np.array([a in label_mapping for a in apps])
    idx_all = np.nonzero(valid)[0]
    lab_all = np.array([label_mapping[apps[i]] for i in idx_all], dtype=np.int64)

    rng = np.random.default_rng(seed)
    selected = []
    avail = {}
    for c in np.unique(lab_all):
        rows_c = idx_all[lab_all == c]
        avail[int(c)] = int(len(rows_c))
        take = min(n_max, len(rows_c))
        pick = rng.choice(len(rows_c), take, replace=False)
        selected.extend(rows_c[np.sort(pick)].tolist())
    selected = np.sort(np.array(selected, dtype=np.int64))
    sel_set = set(selected.tolist())
    print(f"  [subset] week {week}: {len(selected)} rows across "
          f"{len(avail)} apps (<= {n_max}/app)", flush=True)

    # pass 2: stream row groups, take selected rows, concat, write temp parquet
    import pyarrow as pa
    batches, base = [], 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        local = [i - base for i in range(base, base + n) if i in sel_set]
        if local:
            tbl = pf.read_row_group(rg)
            batches.append(tbl.take(local))
        base += n
    filtered = pa.concat_tables(batches)
    tmp_path = _Path(tmp_dir) / f'retrain_nperapp_w{week}_N{n_max}_s{seed}.parquet'
    pq.write_table(filtered, tmp_path)
    print(f"  [subset] wrote {tmp_path} ({filtered.num_rows} rows)", flush=True)
    return tmp_path, avail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', type=int, required=True)
    ap.add_argument('--budgets', type=str, default='100,250,500,1000,2000')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--tmp_dir', default=os.environ.get('CLAUDE_JOB_DIR', '/tmp') + '/tmp')
    ap.add_argument('--out_dir', default='results/critics/retrain_budget_curve')
    args = ap.parse_args()

    budgets = sorted(int(x) for x in args.budgets.split(','))
    n_max = max(budgets)
    _Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / args.out_dir; out_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = load_label_mapping(DATASET_ROOT)
    print(f"[cfg] week={args.week} budgets={budgets} classes={num_classes} "
          f"epochs={args.epochs} lr={args.lr} seed={args.seed}", flush=True)

    # skip if all outputs exist
    need = [b for b in budgets
            if not (out_dir / f'WEEK-{args.week:02d}_N{b}.npz').exists()]
    if not need:
        print(f"[week {args.week}] all budgets present, skipping", flush=True); return

    tmp_path, avail = build_nperapp_parquet(args.week, label_mapping, n_max,
                                            args.seed, args.tmp_dir)
    train_ds = ParquetCESNETDataset([tmp_path], label_mapping,
                                    normalization_stats=NORM_STATS)
    # per-row labels in temp-dataset order (single pass over the small temp df)
    labarr = np.concatenate([
        np.array([label_mapping[a] for a in df['APP'].tolist()], dtype=np.int64)
        for df in train_ds.dfs])
    assert len(labarr) == len(train_ds)
    # per-class index lists (temp order) -> nested first-N subsets
    per_class = {c: np.nonzero(labarr == c)[0] for c in np.unique(labarr)}

    # eval loader for this week (benchmark protocol) built once
    wd = DATASET_ROOT / f'WEEK-2022-{args.week:02d}'
    eval_loader = create_week_loader(wd, label_mapping, batch_size=64,
                                     num_workers=args.num_workers,
                                     data_sample_frac=0.1, seed=42, use_multimodal=True)

    for N in budgets:
        out = out_dir / f'WEEK-{args.week:02d}_N{N}.npz'
        if out.exists():
            print(f"[N={N}] exists, skip", flush=True); continue
        sub = np.concatenate([per_class[c][:N] for c in per_class])
        total = int(len(sub))
        print(f"\n===== week {args.week}  N={N}/app  ({total} train rows) =====", flush=True)
        # precompute labels for the balanced sampler without re-reading the ds
        sub_labels = labarr[sub]
        model = _train_wrapper(train_ds, sub, sub_labels, num_classes, args)
        true_labels, pred_labels, softmax, _ = run_vanilla(model, eval_loader, args.device)
        acc = float((true_labels == pred_labels).mean())
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                softmax=softmax.astype(np.float16),
                                model_week=args.week, budget_per_app=N,
                                total_train_rows=total,
                                source='retrain_from_scratch_nperapp')
        tmp.replace(out)
        print(f"[N={N}] n={len(true_labels)} acc={acc:.4f} rows={total} -> {out}", flush=True)
    print("Done.", flush=True)


def _train_wrapper(train_ds, sub_idx, sub_labels, num_classes, args):
    """Balanced-sampler from-scratch train, labels precomputed (avoids re-reading
    the dataset per row inside train_from_scratch)."""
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
    print(f"    [train] rows={len(tr_idx)} val={len(val_idx)} present={int(nz.sum())}", flush=True)

    model = load_model_from_checkpoint(SRC_CKPT, SRC_CFG, num_classes, args.device)
    nr = _reinit(model); print(f"    [scratch] re-init {nr} submodules", flush=True)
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


if __name__ == '__main__':
    main()
