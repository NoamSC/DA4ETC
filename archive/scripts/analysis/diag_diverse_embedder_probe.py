#!/usr/bin/env python
"""
Follow-up to the DIVERSITY test (train job 639646). Extract the temporally-diverse
quarter embedder's features on the degraded windows and run the SAME oracle linear
probe as diag_linear_separability_allot.py, comparing to the frozen embedder's 0.616.

If diverse-probe >> 0.616 -> temporal-diversity data problem (fixable by diverse
training). If ~0.616 -> Sept->Feb/Mar domain gap is fundamental (source-domain data,
however diverse, cannot span it; needs target-domain data / retrain).

Runs the diverse model forward on the frac-0.02 degraded windows (same windows the
maintenance figure uses), builds embeddings, and oracle-probes with a disjoint split.
"""
import sys, glob, os, json, argparse
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for p in sorted((ROOT / 'scripts').glob('*')):
    if p.is_dir():
        sys.path.insert(0, str(p))

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

MIN_PER, TRAIN_FRAC = 8, 0.6
DEG = list(range(23, 52))


def macro(t, p):
    return f1_score(t, p, labels=np.unique(t), average='macro', zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='exps/allot_multimodal_diverse/quarter_eq')
    ap.add_argument('--panel', default='quarter_eq')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--data_sample_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='results/allot_maintenance/diverse_embedder_probe.json')
    args = ap.parse_args()

    from allot_ours_repair import forward_window          # reuse loader+forward
    from data_utils.allot_timeline import make_windows, list_chunks_sorted, WINDOW_FRAC
    import json as _j
    # load diverse model + its own norm stats + the panel label mapping
    exp = ROOT / args.exp
    panel_map = _j.load(open(ROOT / f'exps/allot_multimodal/{args.panel}/label_mapping.json'))
    norm = np.load(exp / 'normalization_stats.npz') if (exp / 'normalization_stats.npz').exists() \
        else np.load(ROOT / f'exps/allot_multimodal/{args.panel}/normalization_stats.npz')
    from models.multimodal_cesnet import Multimodal_CESNET
    import glob as _g
    # build model from config + weights
    cfg = _j.load(open(exp / 'config.json'))
    from allot_ours_repair import load_allot_model
    K = len(panel_map)
    model = load_allot_model(str(exp), K, args.device)

    windows = make_windows(list_chunks_sorted(), WINDOW_FRAC)
    rows = []
    for w in DEG:
        if w >= len(windows):
            continue
        true, pred, emb = forward_window(model, windows[w], panel_map, norm, args)
        # oracle probe on this window's own labels (disjoint split)
        rng = np.random.default_rng(0); tr, te = [], []
        for c in np.unique(true):
            ci = np.where(true == c)[0]
            if len(ci) < MIN_PER:
                continue
            rng.shuffle(ci); k = max(3, int(len(ci) * TRAIN_FRAC))
            tr += list(ci[:k]); te += list(ci[k:])
        tr, te = np.array(tr), np.array(te)
        if len(te) < 30:
            continue
        clf = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', n_jobs=4).fit(emb[tr], true[tr])
        probe = macro(true[te], clf.predict(emb[te]))
        dep = macro(true[te], pred[te])
        rows.append(dict(w=w, probe=float(probe), deployed=float(dep), n=int(len(te))))
        print(f'w{w}: diverse-probe {probe:.3f} | diverse-deployed {dep:.3f}  (test {len(te)})', flush=True)
    if rows:
        pm = np.mean([r['probe'] for r in rows])
        print(f'\n>>> DIVERSE embedder degraded oracle-probe MEAN: {pm:.3f}  '
              f'(vs FROZEN 0.616, retrain 0.669)')
        print(f'    diverse-minus-frozen: {pm-0.616:+.3f}  '
              f'=> {">> diversity helps (DATA problem)" if pm-0.616>0.03 else "~same (DOMAIN gap, fundamental)"}')
        json.dump(dict(rows=rows, probe_mean=float(pm), frozen=0.616, retrain=0.669),
                  open(ROOT / args.out, 'w'), indent=2)
        print('saved results/allot_maintenance/diverse_embedder_probe.json')


if __name__ == '__main__':
    main()
