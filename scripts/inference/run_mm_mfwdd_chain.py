#!/usr/bin/env python
"""REAL held-forward MULTIMODAL MFWDD full-retrain chain for tab:maint Row 2.

The MM MFWDD detector fires at weeks [17, 19, 24, 27, 29] (17 = initial deploy).
At each fire week M the model retrained on week M (from
exps/cesnet_multimodal_each_week_train_v01/week_M) becomes the inference model and
is applied to every real week from M until the next fire (held forward):
  model@17 -> weeks 17,18
  model@19 -> weeks 19..23
  model@24 -> weeks 24..26
  model@27 -> weeks 27,28
  model@29 -> weeks 29..52

The fire-week diagonal (model@w on week w) already exists in
results/inference/weekly_retrain_diagonal, so this script only produces the
FORWARD (held) pairs, written to results/inference/mm_mfwdd_chain_m{M}/.

Identical machinery to run_retrain_curves.py: same checkpoint loader, same
create_week_loader(data_sample_frac=0.1, seed=42), same run_vanilla, same npz
(true_labels, pred_labels, model_week). Skip-existing + atomic writes.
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
import json as _json
from pathlib import Path
import numpy as np

from run_inference import run_vanilla
from temporal_generalization import load_model_from_checkpoint, create_week_loader
from train_per_week_cesnet import load_label_mapping

DATASET_ROOT = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
EXP = Path('exps/cesnet_multimodal_each_week_train_v01')
FIRES = [17, 19, 24, 27, 29]
WEEKS = list(range(17, 53))


def build_pairs(out_root):
    """(model_week, eval_week, out_dir) held-forward FORWARD pairs only.

    The fire week itself (model@M on week M) is skipped because the diagonal
    already covers it in results/inference/weekly_retrain_diagonal."""
    pairs = []
    for w in WEEKS:
        m = max(f for f in FIRES if f <= w)
        if w == m:
            continue  # diagonal already has model@m on week m
        pairs.append((m, w, f'{out_root}/mm_mfwdd_chain_m{m}'))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--out_root', default='results/inference')
    args = ap.parse_args()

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
        mdir = EXP / f'week_{mw}'
        ckpt = mdir / 'weights' / 'best_model.pth'
        if not ckpt.exists() or ckpt.stat().st_size == 0:
            print(f"  m{mw:02d}->w{ew:02d}: MISSING/CORRUPT CHECKPOINT {ckpt}, skipping")
            continue
        with open(mdir / 'config.json') as _fh:
            use_multimodal = _json.load(_fh).get('USE_MULTIMODAL', True)
        if mw not in model_cache:
            model_cache.clear()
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
