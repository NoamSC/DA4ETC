#!/usr/bin/env python
"""
SPARSE-CADENCE budget retrain (the "retrain every ~6 months on a testbed budget").
==================================================================================
retrain_budget_curve.py measures the DIAGONAL retrain (train week-w, eval week-w) =
the WEEKLY-cadence upper bound: its FQ assumes you retrain EVERY week. But the paper's
Table III "retrain every 6 months" row lands ONE retrain near the FQ and holds it,
and the critique leans on it (0.733 > MEDIC 0.718) -- using the FULL 8.28M labels.

This script puts that row on the SAME testbed-flow axis as MEDIC: train ONE fresh
from-scratch model on N flows/app from the FQ-onset week (41), FREEZE it, and
frozen-infer FORWARD across the FQ weeks {41,44,47,50,52}. The FQ mean then INCLUDES
the between-retrain degradation that the weekly diagonal hides -- the honest
"one budget-limited retrain, held for the quarter" number.

Reuses the validated builder + from-scratch trainer + inference from
retrain_budget_curve.py verbatim; the only change is decoupling train-week (41)
from the forward eval-weeks. Leak-free: train on week-41 train.parquet, eval on
each week's disjoint test.parquet benchmark subsample.

OUT: results/critics/retrain_sparse_cadence/EVAL-<w>_N<N>_from41.npz
     score with score_retrain_sparse_cadence.py.
RUN (GPU, killable + --gres=gpu:1):
  python scripts/critics/retrain_sparse_cadence.py --train_week 41 \
     --eval_weeks 41,44,47,50,52 --budgets 100,250,500,1000,2000 --device cuda:0
"""
import sys as _sys
from pathlib import Path as _Path
_root = _Path('/home/anatbr/students/noamshakedc/da4etc')
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse, os
import numpy as np
import torch

import retrain_budget_curve as RB
from data_utils.cesnet_labels import load_label_mapping
from data_utils.cesnet_dataloader import ParquetCESNETDataset
from temporal_generalization import create_week_loader
from run_inference import run_vanilla


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_week', type=int, default=41)
    ap.add_argument('--eval_weeks', type=str, default='41,44,47,50,52')
    ap.add_argument('--budgets', type=str, default='100,250,500,1000,2000')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--num_workers', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--tmp_dir', default=os.environ.get('CLAUDE_JOB_DIR', '/tmp') + '/tmp')
    ap.add_argument('--out_dir', default='results/critics/retrain_sparse_cadence')
    args = ap.parse_args()

    budgets = sorted(int(x) for x in args.budgets.split(','))
    eval_weeks = [int(x) for x in args.eval_weeks.split(',')]
    n_max = max(budgets)
    _Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)
    out_dir = RB.ROOT / args.out_dir; out_dir.mkdir(parents=True, exist_ok=True)

    label_mapping, num_classes = load_label_mapping(RB.DATASET_ROOT)
    tw = args.train_week
    print(f"[cfg] SPARSE-CADENCE train_week={tw} eval_weeks={eval_weeks} "
          f"budgets={budgets} classes={num_classes}", flush=True)

    # need any output missing?
    need = any(not (out_dir / f'EVAL-{w:02d}_N{b}_from{tw}.npz').exists()
               for b in budgets for w in eval_weeks)
    if not need:
        print("[skip] all outputs present", flush=True); return

    # build the N_max/app train subset from the FQ-onset week ONCE
    tmp_path, avail = RB.build_nperapp_parquet(tw, label_mapping, n_max, args.seed, args.tmp_dir)
    train_ds = ParquetCESNETDataset([tmp_path], label_mapping, normalization_stats=RB.NORM_STATS)
    labarr = np.concatenate([
        np.array([label_mapping[a] for a in df['APP'].tolist()], dtype=np.int64)
        for df in train_ds.dfs])
    per_class = {c: np.nonzero(labarr == c)[0] for c in np.unique(labarr)}

    # eval loaders for each forward week (benchmark protocol) built once
    eval_loaders = {}
    for w in eval_weeks:
        wd = RB.DATASET_ROOT / f'WEEK-2022-{w:02d}'
        eval_loaders[w] = create_week_loader(wd, label_mapping, batch_size=64,
                                             num_workers=args.num_workers,
                                             data_sample_frac=0.1, seed=42, use_multimodal=True)

    for N in budgets:
        # skip if this budget fully done
        if all((out_dir / f'EVAL-{w:02d}_N{N}_from{tw}.npz').exists() for w in eval_weeks):
            print(f"[N={N}] all eval weeks present, skip train", flush=True); continue
        sub = np.concatenate([per_class[c][:N] for c in per_class])
        total = int(len(sub)); sub_labels = labarr[sub]
        print(f"\n===== train_week {tw}  N={N}/app  ({total} rows) -> forward eval =====", flush=True)
        model = RB._train_wrapper(train_ds, sub, sub_labels, num_classes, args)
        for w in eval_weeks:
            out = out_dir / f'EVAL-{w:02d}_N{N}_from{tw}.npz'
            if out.exists():
                print(f"  [eval {w}] exists, skip", flush=True); continue
            true_labels, pred_labels, softmax, _ = run_vanilla(model, eval_loaders[w], args.device)
            acc = float((true_labels == pred_labels).mean())
            tmp = out.with_name(out.name + '.tmp')
            with open(tmp, 'wb') as fh:
                np.savez_compressed(fh, true_labels=true_labels, pred_labels=pred_labels,
                                    softmax=softmax.astype(np.float16),
                                    train_week=tw, eval_week=w, budget_per_app=N,
                                    total_train_rows=total,
                                    source='retrain_sparse_cadence_from_fqonset')
            tmp.replace(out)
            print(f"  [eval {w}] n={len(true_labels)} acc={acc:.4f} -> {out.name}", flush=True)
    print("Done.", flush=True)


if __name__ == '__main__':
    main()
