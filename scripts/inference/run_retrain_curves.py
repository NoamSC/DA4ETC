#!/usr/bin/env python
"""
REAL retrain curves for the maintenance-strategies figure.
==========================================================

The per-week supervised models in exps/cesnet_multimodal_each_week_train_v01
are 180-class (config.json's LABEL_WHITELIST is dead legacy — checkpoints have a
(180, 600) classifier) and week_1/week_16 of this experiment ARE the deployed
benchmark sources, so protocol parity is exact by construction.

Evaluates, under the benchmark protocol (data_sample_frac=0.1, seed=42):
  - weekly-retrain diagonal: model week_w on WEEK-2022-w, all weeks
  - 6-month retrain, Week-1 panel:  model week_27 on weeks 28..52
  - 6-month retrain, Week-16 panel: model week_42 on weeks 43..52

Saves true_labels + pred_labels per (model, week) — enough for macro-F1.
Shard with --num-shards/--shard-id. Skip-existing + atomic writes (preemption-safe).
"""

# --- repo path bootstrap ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import argparse
from pathlib import Path
import numpy as np

from run_inference import run_vanilla
from temporal_generalization import load_model_from_checkpoint, create_week_loader
from train_per_week_cesnet import load_label_mapping

DATASET_ROOT = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')


def build_pairs(out_root):
    """[(model_week, eval_week, out_dir)] — diagonal + the two 6-month forwards."""
    pairs = []
    for w in range(53):
        pairs.append((w, w, f'{out_root}/weekly_retrain_diagonal'))
    for w in range(28, 53):
        pairs.append((27, w, f'{out_root}/retrain_w27_fwd'))
    for w in range(43, 53):
        pairs.append((42, w, f'{out_root}/retrain_w42_fwd'))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--experiment_dir', default='exps/cesnet_multimodal_each_week_train_v01',
                    help='Per-week training experiment root')
    ap.add_argument('--week_dir_format', default='week_{w}',
                    help="Per-week subdir name inside experiment_dir; '{w}' is the week "
                         "number (e.g. 'week_{w}' for the multimodal exp, "
                         "'WEEK-2022-{w:02d}' for exps/cesnet_cnn)")
    ap.add_argument('--out_root', default='results/inference',
                    help='Root for the three output dirs (weekly_retrain_diagonal, '
                         'retrain_w27_fwd, retrain_w42_fwd)')
    args = ap.parse_args()

    EXP = Path(args.experiment_dir)

    pairs = build_pairs(args.out_root)[args.shard_id::args.num_shards]
    label_mapping, num_classes = load_label_mapping(DATASET_ROOT)
    print(f"shard {args.shard_id}/{args.num_shards}: {len(pairs)} pairs, "
          f"{num_classes} classes")

    model_cache = {}
    for mw, ew, out_dir in pairs:
        out = Path(out_dir) / f'WEEK-2022-{ew:02d}.npz'
        if out.exists():
            print(f"  m{mw:02d}->w{ew:02d}: exists, skipping")
            continue
        mdir = EXP / args.week_dir_format.format(w=mw)
        ckpt = mdir / 'weights' / 'best_model.pth'
        if not ckpt.exists() or ckpt.stat().st_size == 0:
            print(f"  m{mw:02d}->w{ew:02d}: MISSING/CORRUPT CHECKPOINT {ckpt}, skipping")
            continue
        import json as _json
        with open(mdir / 'config.json') as _fh:
            use_multimodal = _json.load(_fh).get('USE_MULTIMODAL', True)
        if mw not in model_cache:
            model_cache.clear()          # keep one model resident
            model_cache[mw] = load_model_from_checkpoint(
                ckpt, mdir / 'config.json', num_classes, args.device)
        model = model_cache[mw]

        week_dir = DATASET_ROOT / f'WEEK-2022-{ew:02d}'
        loader = create_week_loader(week_dir, label_mapping,
                                    batch_size=args.batch_size, num_workers=0,
                                    data_sample_frac=0.1, seed=42,
                                    use_multimodal=use_multimodal)
        if loader is None:
            print(f"  m{mw:02d}->w{ew:02d}: no data, skipping")
            continue
        true_labels, pred_labels, _, _ = run_vanilla(model, loader, args.device)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels,
                                pred_labels=pred_labels, model_week=mw)
        tmp.replace(out)
        acc = float((true_labels == pred_labels).mean())
        print(f"  m{mw:02d}->w{ew:02d}: n={len(true_labels)} acc={acc:.4f} -> {out}")

    print("Done.")


if __name__ == '__main__':
    main()
