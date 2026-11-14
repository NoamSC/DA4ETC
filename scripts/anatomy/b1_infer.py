#!/usr/bin/env python
"""B1: frozen inference of a QUICEXT-25 model on every week's TEST split.

Labels are joined later by ROWKEY (datazoo), so every test row is scored (background
included) and the row keys are stored. Per week output (results/anatomy/quic/infer_<run>/<week>.npz):
  rowkey (int64), pred (int16), softmax (float16, n x C), and for a seeded 1/10
  subsample (the repair pool, as in TLS): embedding_indices + embeddings (float16,
  penultimate 'features').
Model: results/anatomy/quic/<run>/weights/best_model.pth, normalization = that run's
norm_stats.npz (fit on its own train split). Skips weeks whose output exists.
Run (GPU array or loop): python scripts/anatomy/b1_infer.py --run source_2024-W41 [--weeks 2024-W24,...]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import quic_data as Q  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
WD = f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks'


def main():
    import torch
    from models.transformer_cesnet import make_backbone  # env ETC_BACKBONE: mm (default) | transformer
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--weeks', default='all')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--max_rows', type=int, default=0, help='smoke test: score only the first N rows')
    a = ap.parse_args()
    rd = f'{ROOT}/results/anatomy/quic/{a.run}'
    classes = json.load(open(f'{rd}/classes.json'))['classes']
    st = dict(np.load(f'{rd}/norm_stats.npz', allow_pickle=True))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = make_backbone(num_classes=len(classes), flowstats_input_size=44, ppi_input_channels=3,
                              lambda_rgl=0.0, lambda_grl_gamma=0.0).to(dev)
    ck = torch.load(f'{rd}/weights/best_model.pth', map_location=dev, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    weeks = sorted(os.listdir(WD)) if a.weeks == 'all' else a.weeks.split(',')
    weeks = [w for i, w in enumerate(weeks) if i % a.nshards == a.shard]
    od = f'{ROOT}/results/anatomy/quic/infer_{a.run}' + ('_SMOKE' if a.max_rows else '')
    os.makedirs(od, exist_ok=True)
    for w in weeks:
        op = f'{od}/{w}.npz'
        if os.path.exists(op):
            print(w, 'exists, skip', flush=True)
            continue
        d = Q.load_split(f'{WD}/{w}/test.parquet')
        n = len(d['fs']) if not a.max_rows else min(a.max_rows, len(d['fs']))
        rng = np.random.RandomState(0)
        eidx = np.sort(rng.choice(n, max(1, n // 10), replace=False))
        emb_mask = np.zeros(n, bool)
        emb_mask[eidx] = True
        preds, soft, embs = [], [], []
        with torch.no_grad():
            for s in range(0, n, 8192):
                e = min(s + 8192, n)
                p, f = Q.normalize(d['ppi'][s:e], d['fs'][s:e], st)
                o = model((torch.from_numpy(p).to(dev), torch.from_numpy(f).to(dev)))
                lg = o['class_preds']
                preds.append(lg.argmax(1).cpu().numpy().astype(np.int16))
                soft.append(torch.softmax(lg, 1).cpu().numpy().astype(np.float16))
                m = emb_mask[s:e]
                if m.any():
                    embs.append(o['features'][torch.from_numpy(m).to(dev)].cpu().numpy().astype(np.float16))
        np.savez(op, rowkey=d['ROWKEY'][:n], pred=np.concatenate(preds), softmax=np.concatenate(soft),
                 embedding_indices=eidx, embeddings=np.concatenate(embs) if embs else np.zeros((0, 1), np.float16),
                 classes=np.array(classes))
        print(w, 'rows', n, flush=True)


if __name__ == '__main__':
    main()
