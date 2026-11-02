#!/usr/bin/env python
"""Forward inference for the retrain-week-shift figure study (Fig. 1 variant).

Same protocol as scripts/inference/run_retrain_curves.py (data_sample_frac=0.1,
seed=42), but for shifted 6-month-retrain weeks:
  - model week_41 on weeks 42..52 -> results/inference/retrain_w41_fwd
  - model week_43 on weeks 44..52 -> results/inference/retrain_w43_fwd
Skip-existing + atomic writes. Does NOT touch retrain_w42_fwd.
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
import json
from pathlib import Path
import numpy as np

from run_inference import run_vanilla
from temporal_generalization import load_model_from_checkpoint, create_week_loader
from train_per_week_cesnet import load_label_mapping

DATASET_ROOT = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
EXP = Path('exps/cesnet_multimodal_each_week_train_v01')
OUT_ROOT = 'results/inference'


def build_pairs():
    pairs = []
    for w in range(42, 53):
        pairs.append((41, w, f'{OUT_ROOT}/retrain_w41_fwd'))
    for w in range(44, 53):
        pairs.append((43, w, f'{OUT_ROOT}/retrain_w43_fwd'))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=64)
    args = ap.parse_args()

    pairs = build_pairs()
    label_mapping, num_classes = load_label_mapping(DATASET_ROOT)
    print(f"{len(pairs)} pairs, {num_classes} classes", flush=True)

    model_cache = {}
    for mw, ew, out_dir in pairs:
        out = Path(out_dir) / f'WEEK-2022-{ew:02d}.npz'
        if out.exists():
            print(f"  m{mw:02d}->w{ew:02d}: exists, skipping", flush=True)
            continue
        mdir = EXP / f'week_{mw}'
        ckpt = mdir / 'weights' / 'best_model.pth'
        if not ckpt.exists() or ckpt.stat().st_size == 0:
            print(f"  m{mw:02d}->w{ew:02d}: MISSING CHECKPOINT {ckpt}, skipping", flush=True)
            continue
        with open(mdir / 'config.json') as fh:
            use_multimodal = json.load(fh).get('USE_MULTIMODAL', True)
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
            print(f"  m{mw:02d}->w{ew:02d}: no data, skipping", flush=True)
            continue
        true_labels, pred_labels, _, _ = run_vanilla(model, loader, args.device)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=true_labels,
                                pred_labels=pred_labels, model_week=mw)
        tmp.replace(out)
        acc = float((true_labels == pred_labels).mean())
        print(f"  m{mw:02d}->w{ew:02d}: n={len(true_labels)} acc={acc:.4f} -> {out}",
              flush=True)

    print("Done.", flush=True)


if __name__ == '__main__':
    main()
