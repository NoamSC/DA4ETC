#!/usr/bin/env python
"""Compare the clip+mask normfix source model vs the legacy 600-d baseline.

Runs latent_dim_eval's protocol (all-180 macro-F1, data_sample_frac=0.1, seed=42,
shared norm stats) TWICE:
  - baseline : exps/cesnet_multimodal_each_week_train_v01/week_1  with the LEGACY
               normalization_stats.npz  (default CESNET_NORM_STATS)
  - normfix  : exps/cesnet_multimodal_normfix_v01/week_1          with the clip+mask
               normalization_stats_clipmask.npz

Each model is evaluated with ITS OWN training-time normalization (a model must be
scored under the transform it was trained on). Reports in-dist W01 macro-F1 + acc and
frozen-forward all-180 macro-F1 on weeks 16/25/40/52, plus deltas.

Writes results/critics/normfix_eval.json and results/critics/normfix_eval.md.
Run from repo root with the ml2 python. GPU used if available.
"""

# --- repo path bootstrap ---
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parents[2]
for _p in [_root, *sorted((_root / 'scripts').glob('*'))]:
    if _p.is_dir() and str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
# --- end bootstrap ---

import os
import json
import argparse
from pathlib import Path

import numpy as np
import torch

from data_utils.cesnet_dataloader import create_parquet_loader
from data_utils.cesnet_labels import load_label_mapping
from models.multimodal_cesnet import Multimodal_CESNET

N_CLASSES = 180


def macro_f1_all(true, pred, n=N_CLASSES):
    true = np.asarray(true); pred = np.asarray(pred)
    f1 = np.zeros(n)
    for c in range(n):
        tm, pm = true == c, pred == c
        tp = int(np.sum(tm & pm)); fp = int(np.sum(~tm & pm)); fn = int(np.sum(tm & ~pm))
        d = 2 * tp + fp + fn
        f1[c] = 2 * tp / d if d > 0 else 0.0
    return float(np.mean(f1))


def load_model(exp_dir, num_classes, device):
    cfg = json.load(open(exp_dir / 'config.json'))
    latent = int(cfg.get('MLP_SHARED_SIZE', 600))
    model = Multimodal_CESNET(
        num_classes=num_classes, flowstats_input_size=44, ppi_input_channels=3,
        mlp_shared_size=latent,
        lambda_rgl=cfg['MODEL_PARAMS'].get('lambda_rgl', 0.0),
        lambda_grl_gamma=cfg['MODEL_PARAMS'].get('lambda_grl_gamma', 10.0),
    ).to(device)
    ckpt = torch.load(exp_dir / 'weights' / 'best_model.pth', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, latent, float(ckpt.get('val_acc', float('nan'))), int(ckpt.get('epoch', -1))


def week_loader(week_dir, label_mapping, stats_name, batch_size, num_workers, seed=42, frac=0.1):
    test_path = week_dir / 'test.parquet'
    if not test_path.exists():
        return None
    gen = torch.Generator().manual_seed(seed)
    return create_parquet_loader(
        parquet_files=[test_path], label_mapping=label_mapping, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, data_sample_frac=frac, seed=seed,
        normalization_stats=week_dir.parent / stats_name, drop_last=False, generator=gen,
    )


@torch.no_grad()
def infer(model, loader, device):
    trues, preds = [], []
    for inputs, labels in loader:
        inputs = [x.to(device) for x in inputs] if isinstance(inputs, (list, tuple)) else inputs.to(device)
        logits = model(inputs)['class_preds']
        preds.append(logits.argmax(1).cpu().numpy()); trues.append(labels.numpy())
    true = np.concatenate(trues); pred = np.concatenate(preds)
    return macro_f1_all(true, pred), float((true == pred).mean()), len(true)


def eval_model(exp_dir, stats_name, label_mapping, num_classes, root, device, weeks, src_week, bs, nw, frac):
    model, latent, ckpt_acc, ep = load_model(exp_dir, num_classes, device)
    src_dir = root / f'WEEK-2022-{src_week:02d}'
    sl = week_loader(src_dir, label_mapping, stats_name, bs, nw, 42, frac)
    sf1, sacc, sn = infer(model, sl, device)
    fwd = {}
    for w in weeks:
        ld = week_loader(root / f'WEEK-2022-{w:02d}', label_mapping, stats_name, bs, nw, 42, frac)
        if ld is None:
            continue
        f1, acc, n = infer(model, ld, device)
        fwd[str(w)] = {'macro_f1': f1, 'acc': acc, 'n': n}
    fwd_vals = [v['macro_f1'] for v in fwd.values()]
    return {
        'exp_dir': str(exp_dir), 'stats': stats_name, 'latent_dim': latent,
        'best_epoch': ep, 'ckpt_val_top1_acc_pct': ckpt_acc,
        'in_distribution': {'macro_f1': sf1, 'acc': sacc, 'n': sn},
        'forward': fwd,
        'forward_mean_macro_f1': float(np.mean(fwd_vals)) if fwd_vals else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--baseline_dir', default='exps/cesnet_multimodal_each_week_train_v01/week_1')
    ap.add_argument('--baseline_stats', default='normalization_stats.npz')
    ap.add_argument('--normfix_dir', default='exps/cesnet_multimodal_normfix_v01/week_1')
    ap.add_argument('--normfix_stats', default='normalization_stats_clipmask.npz')
    ap.add_argument('--source_week', type=int, default=1)
    ap.add_argument('--eval_weeks', type=int, nargs='+', default=[16, 25, 40, 52])
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--frac', type=float, default=0.1)
    ap.add_argument('--out_json', default='results/critics/normfix_eval.json')
    ap.add_argument('--out_md', default='results/critics/normfix_eval.md')
    args = ap.parse_args()

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    root = Path(args.dataset_root)
    label_mapping, num_classes = load_label_mapping(root)
    assert num_classes == N_CLASSES, f"expected 180, got {num_classes}"

    print("Evaluating BASELINE (legacy z-score stats)...")
    base = eval_model(Path(args.baseline_dir), args.baseline_stats, label_mapping, num_classes,
                      root, device, args.eval_weeks, args.source_week, args.batch_size,
                      args.num_workers, args.frac)
    print("Evaluating NORMFIX (clip+mask stats)...")
    nf = eval_model(Path(args.normfix_dir), args.normfix_stats, label_mapping, num_classes,
                    root, device, args.eval_weeks, args.source_week, args.batch_size,
                    args.num_workers, args.frac)

    d_indist_f1 = nf['in_distribution']['macro_f1'] - base['in_distribution']['macro_f1']
    d_indist_acc = nf['in_distribution']['acc'] - base['in_distribution']['acc']
    d_fwd = ((nf['forward_mean_macro_f1'] or 0) - (base['forward_mean_macro_f1'] or 0))

    result = {
        'protocol': f'all-{N_CLASSES} macro-F1, data_sample_frac={args.frac}, seed=42, '
                    f'each model scored under its own training-time normalization',
        'source_week': args.source_week, 'eval_weeks': args.eval_weeks,
        'baseline': base, 'normfix': nf,
        'deltas': {
            'in_distribution_macro_f1': d_indist_f1,
            'in_distribution_acc': d_indist_acc,
            'forward_mean_macro_f1': d_fwd,
            'per_week_forward_macro_f1': {
                w: (nf['forward'].get(w, {}).get('macro_f1', float('nan'))
                    - base['forward'].get(w, {}).get('macro_f1', float('nan')))
                for w in nf['forward']
            },
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.out_json, 'w'), indent=2)
    print(f"Wrote {args.out_json}")

    def fmt(x):
        return f"{x:.4f}" if isinstance(x, (int, float)) and np.isfinite(x) else "n/a"

    lines = []
    lines.append("# Normalization clip+mask fix — evaluation\n")
    lines.append("Does upstream-parity clip+mask normalization raise in-distribution accuracy "
                 "and/or drift macro-F1 vs the legacy plain per-cell z-score baseline?\n")
    lines.append(f"Protocol: {result['protocol']}. Source week WEEK-2022-{args.source_week:02d}; "
                 f"frozen-forward weeks {args.eval_weeks}.\n")
    lines.append("| Metric | Baseline (legacy z-score) | Normfix (clip+mask) | Delta |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| In-dist W{args.source_week:02d} macro-F1 (all-180) | {fmt(base['in_distribution']['macro_f1'])} | {fmt(nf['in_distribution']['macro_f1'])} | {d_indist_f1:+.4f} |")
    lines.append(f"| In-dist W{args.source_week:02d} micro-acc | {fmt(base['in_distribution']['acc'])} | {fmt(nf['in_distribution']['acc'])} | {d_indist_acc:+.4f} |")
    for w in [str(x) for x in args.eval_weeks]:
        b = base['forward'].get(w, {}).get('macro_f1', float('nan'))
        n = nf['forward'].get(w, {}).get('macro_f1', float('nan'))
        dd = (n - b) if (np.isfinite(b) and np.isfinite(n)) else float('nan')
        lines.append(f"| fwd W{w} macro-F1 (all-180) | {fmt(b)} | {fmt(n)} | {dd:+.4f} |")
    lines.append(f"| fwd mean macro-F1 | {fmt(base['forward_mean_macro_f1'])} | {fmt(nf['forward_mean_macro_f1'])} | {d_fwd:+.4f} |")
    lines.append("")
    lines.append(f"- Baseline: `{base['exp_dir']}` (latent {base['latent_dim']}, best epoch {base['best_epoch']}, ckpt top1 {fmt(base['ckpt_val_top1_acc_pct'])}%), stats `{base['stats']}`.")
    lines.append(f"- Normfix:  `{nf['exp_dir']}` (latent {nf['latent_dim']}, best epoch {nf['best_epoch']}, ckpt top1 {fmt(nf['ckpt_val_top1_acc_pct'])}%), stats `{nf['stats']}`.")
    lines.append("")
    verdict_indist = "RAISES" if d_indist_acc > 0.005 else ("no meaningful change in" if abs(d_indist_acc) <= 0.005 else "LOWERS")
    verdict_fwd = "RAISES" if d_fwd > 0.005 else ("no meaningful change in" if abs(d_fwd) <= 0.005 else "LOWERS")
    lines.append(f"**Verdict:** clip+mask normalization {verdict_indist} in-distribution micro-acc "
                 f"({d_indist_acc:+.4f}, macro-F1 {d_indist_f1:+.4f}) and {verdict_fwd} frozen-forward "
                 f"mean macro-F1 ({d_fwd:+.4f}) vs the legacy z-score baseline.")
    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.out_md}")
    print("\n".join(lines))


if __name__ == '__main__':
    main()
