"""
Evaluate per-window retrained Allot models for the maintenance-strategies figure.

Two modes, both writing panel-space {true_labels, pred_labels} npz per window:

  --mode weekly : "retrain every window" — eval window w is scored by the model
                  trained on the LATEST available window u < w (normally u=w-1;
                  windows 21/22/36 are empty, and a failed training job simply
                  means the operator keeps the previous model — logged per window).
  --mode fixed  : one mid-timeline retrain — the model of --fixed-window scores
                  every window AFTER it (curve: deployed until then, this after).
  --mode pairs  : SPARSE retrain points (the approved budgeted design) — an
                  explicit comma list of train:eval window pairs (e.g.
                  "1:2,5:6,9:10"); each eval window w is scored by the model
                  trained on window u=w-1 only. Missing models are skipped with
                  a message (rerun later; skip-existing makes that safe).

Protocol guarantees:
  * The eval loader uses the PANEL's label_mapping (+ data_sample_frac 0.1,
    seed 42), so the eval rows AND their order are bit-identical to the panel's
    existing inference npz (the loader's per-file sampling is deterministic in
    (mapping, frac, seed)). true_labels are saved in PANEL space for a hard
    identity check downstream.
  * Normalization uses the RETRAIN model's own stats (that is what retraining
    means); normalization affects values only, never row selection.
  * Retrain models live in a 116-class union label space; predictions are mapped
    union->panel via appId (a prediction outside the panel mapping becomes -1 =
    always wrong; it cannot be a masked class's true label).

Skip-existing + atomic writes (.tmp -> rename): requeue-safe.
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

import numpy as np
import torch

from data_utils.allot_multimodal_dataloader import (
    create_allot_multimodal_loader, FLOWSTATS_DIM,
)
from data_utils.allot_timeline import list_chunks_sorted, make_windows, WINDOW_FRAC
from models.multimodal_cesnet import Multimodal_CESNET

PANEL_REF = {'early_eq': 1, 'quarter_eq': 13}


def load_retrain_model(model_dir, device):
    lm = {int(k): int(v) for k, v in
          json.load(open(model_dir / 'label_mapping.json')).items()}
    model = Multimodal_CESNET(num_classes=len(lm), flowstats_input_size=FLOWSTATS_DIM,
                              ppi_input_channels=3).to(device)
    state = torch.load(model_dir / 'weights' / 'best_model.pth',
                       map_location=device, weights_only=False)
    sd = state['model_state_dict'] if isinstance(state, dict) and 'model_state_dict' in state else state
    sd = {k: v for k, v in sd.items() if not k.startswith('domain_classifier.')}
    model.load_state_dict(sd)
    model.eval()
    return model, lm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', choices=list(PANEL_REF), required=True)
    ap.add_argument('--mode', choices=['weekly', 'fixed', 'pairs'], required=True)
    ap.add_argument('--fixed-window', type=int, default=None)
    ap.add_argument('--pairs', default=None,
                    help='comma list of train:eval window pairs for --mode pairs')
    ap.add_argument('--models-root', default='exps/allot_retrain_windows')
    ap.add_argument('--out-root', default=None,
                    help='default: results/allot_maintenance/retrain_{weekly|mid}/<panel>')
    ap.add_argument('--window-frac', type=float, default=WINDOW_FRAC)
    ap.add_argument('--batch_size', type=int, default=512)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--data_sample_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    args = ap.parse_args()

    ref = PANEL_REF[args.panel]
    if args.mode == 'fixed':
        assert args.fixed_window is not None, '--fixed-window required for --mode fixed'
    pair_of = None
    if args.mode == 'pairs':
        assert args.pairs, '--pairs required for --mode pairs'
        pair_of = {int(w): int(u) for u, w in
                   (p.split(':') for p in args.pairs.split(','))}
        assert all(u < w for w, u in pair_of.items()), 'train window must precede eval window'
    sub = {'weekly': 'retrain_weekly', 'pairs': 'retrain_sparse',
           'fixed': f'retrain_mid_w{args.fixed_window}'}[args.mode]
    out_dir = _root / (args.out_root or f'results/allot_maintenance/{sub}/{args.panel}')
    out_dir.mkdir(parents=True, exist_ok=True)

    panel_dir = _root / 'exps/allot_multimodal' / args.panel
    panel_map = {int(k): int(v) for k, v in
                 json.load(open(panel_dir / 'label_mapping.json')).items()}

    models_root = _root / args.models_root

    def model_dir_ok(u):
        d = models_root / f'window_{u:02d}'
        return d if (d / 'DONE').exists() and (d / 'weights' / 'best_model.pth').exists() else None

    windows = make_windows(list_chunks_sorted(), args.window_frac)
    n_win = len(windows)
    # eval windows = the panel's forward windows that actually have panel npz
    eval_wins = [w for w in range(ref + 1, n_win)
                 if (panel_dir / 'inference' / f'window_{w:02d}.npz').exists()]
    if args.mode == 'pairs':
        eval_wins = [w for w in eval_wins if w in pair_of]

    cache = {}

    def get_model(u):
        if u not in cache:
            cache.clear()  # keep at most one model in GPU memory
            model, lm = load_retrain_model(models_root / f'window_{u:02d}', args.device)
            # union-int -> panel-int conversion (via appId); -1 = outside panel space
            inv = {v: k for k, v in lm.items()}
            conv = np.full(len(lm), -1, dtype=np.int64)
            for ui, app in inv.items():
                if app in panel_map:
                    conv[ui] = panel_map[app]
            cache[u] = (model, conv, models_root / f'window_{u:02d}' / 'normalization_stats.npz')
        return cache[u]

    print(f'panel={args.panel} mode={args.mode} eval windows: {eval_wins}')
    for w in eval_wins:
        if w % args.num_shards != args.shard_id:
            continue
        out_path = out_dir / f'window_{w:02d}.npz'
        if out_path.exists():
            print(f'  window {w:02d}: exists, skipping')
            continue
        if args.mode == 'weekly':
            u = None
            for cand in range(w - 1, ref - 1, -1):
                if model_dir_ok(cand):
                    u = cand
                    break
            if u is None:
                print(f'  window {w:02d}: no trained model < {w} yet, skipping')
                continue
        elif args.mode == 'pairs':
            u = pair_of[w]
            if not model_dir_ok(u):
                print(f'  window {w:02d}: model window_{u:02d} not trained yet, skipping')
                continue
        else:
            if w <= args.fixed_window:
                continue
            if not model_dir_ok(args.fixed_window):
                print(f'  fixed model window {args.fixed_window} not trained yet; abort')
                return
            u = args.fixed_window

        model, conv, norm_stats = get_model(u)
        loader = create_allot_multimodal_loader(
            files=[str(f) for f in windows[w]], label_mapping=panel_map,
            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
            data_sample_frac=args.data_sample_frac, seed=args.seed,
            normalization_stats=norm_stats, drop_last=False,
        )
        trues, preds = [], []
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = [x.to(args.device) for x in inputs]
                out = model(inputs)
                preds.append(out['class_preds'].argmax(1).cpu().numpy())
                trues.append(labels.numpy())
        true = np.concatenate(trues).astype(np.int16)
        pred = conv[np.concatenate(preds)].astype(np.int16)
        tmp = str(out_path) + '.tmp.npz'
        np.savez_compressed(tmp, true_labels=true, pred_labels=pred,
                            model_window=u, eval_window=w)
        os.replace(tmp, out_path)
        acc = float((true == pred).mean())
        print(f'  window {w:02d}: model=window_{u:02d}  n={len(true)}  acc={acc:.3f} -> {out_path}',
              flush=True)
    print('Done.')


if __name__ == '__main__':
    main()
