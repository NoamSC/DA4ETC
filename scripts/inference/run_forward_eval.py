#!/usr/bin/env python
"""Evaluate weekly-trained models on given weeks (diagonal or held forward), saving preds only.

For the item 4 weekly-retrain / MFWDD rows: a model trained on week M (exps/<exp>/WEEK-2022-MM)
is scored on week w's test sample with the exact inference loader of the benchmark
(temporal_generalization.create_week_loader: 10% sample, seed 42, clip+mask stats), so its rows
match every other number. --diag scores each model on its own week; --model_week M scores one
model on all --eval_weeks (MFWDD holds the last fired model forward).

OUT: <out_dir>/m<MM>_w<WW>.npz with true_labels, pred_labels
RUN: CESNET_NORM_STATS=normalization_stats_clipmask.npz python scripts/inference/run_forward_eval.py \
       --experiment_dir exps/repro/lablabels_retrain_K1000 --diag --eval_weeks 41-52 --out_dir ...
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/inference'))
import run_inference as RI                      # noqa: E402 (its own path bootstrap)
import numpy as np                              # noqa: E402


def weeks_arg(s):
    a, b = s.split('-') if '-' in s else (s, s)
    return list(range(int(a), int(b) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment_dir', required=True)
    ap.add_argument('--eval_weeks', default='41-52')
    ap.add_argument('--model_week', type=int, default=None)
    ap.add_argument('--diag', action='store_true')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--save_softmax', action='store_true', help='also store float16 softmax (prior diagnostics)')
    a = ap.parse_args()
    assert os.environ.get('CESNET_NORM_STATS') == 'normalization_stats_clipmask.npz'
    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.dataset_root)
    lm, nc = RI.load_label_mapping(root)
    pairs = [(w, w) if a.diag else (a.model_week, w) for w in weeks_arg(a.eval_weeks)]
    cache = {}
    for mw, ew in pairs:
        f = out / f'm{mw:02d}_w{ew:02d}.npz'
        if f.exists():
            continue
        mdir = ROOT / a.experiment_dir / f'WEEK-2022-{mw:02d}'
        ckpt = mdir / 'weights' / 'best_model.pth'
        if not ckpt.exists():
            print(f'm{mw} -> w{ew}: missing {ckpt}, skip', flush=True)
            continue
        if mw not in cache:
            cache.clear()
            cache[mw] = RI.load_model_from_checkpoint(ckpt, mdir / 'config.json', nc, a.device)
        use_mm = json.load(open(mdir / 'config.json')).get('USE_MULTIMODAL', True)
        loader = RI.create_week_loader(root / f'WEEK-2022-{ew:02d}', lm, batch_size=64, num_workers=2,
                                       data_sample_frac=0.1, seed=42, use_multimodal=use_mm)
        true, pred, soft, _ = RI.run_vanilla(cache[mw], loader, a.device)
        extra = {'softmax': soft.astype(np.float16)} if a.save_softmax else {}
        np.savez_compressed(f, true_labels=true, pred_labels=pred, **extra)
        print(f'm{mw} -> w{ew}: acc {float((true == pred).mean()):.4f}', flush=True)


if __name__ == '__main__':
    main()
