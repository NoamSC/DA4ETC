#!/usr/bin/env python
"""B11: pick the QUIC source model on SOURCE validation only. Every candidate is a source-only model of 2024-W41 (no target data,
no labels beyond the source week); all are scored on the same held-out rows of the source train split (split.json seed/val_frac,
the rows b6 / b8 / b10 never fit): accuracy, macro-F1 over the 50 apps, plain cross-entropy. The chosen source = best validation
macro-F1 (accuracy and NLL reported alongside). Output: results/anatomy/quic/source_val.json.
Run: python scripts/anatomy/b11_source_val.py run1 run2 ...   (run = results/anatomy/quic/<run>/weights/best_model.pth)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import quic_data as Q  # noqa: E402
from b1_train_source import ROOT, WD, attach_labels  # noqa: E402

QD = f'{ROOT}/results/anatomy/quic'
OUT = f'{QD}/source_val.json'


def main():
    import torch
    from models.transformer_cesnet import make_backbone  # env ETC_BACKBONE: mm (default) | transformer
    runs = sys.argv[1:]
    base = f'{QD}/source_2024-W41'
    classes = json.load(open(f'{base}/classes.json'))['classes']
    st = dict(np.load(f'{base}/norm_stats.npz', allow_pickle=True))
    sp = json.load(open(f'{base}/split.json'))
    src = Q.load_split(f'{WD}/{Q.SRC_WEEK}/train.parquet')
    keep, y, _ = attach_labels(src, f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{Q.SRC_WEEK}.parquet', classes)
    rows = np.where(keep)[0]
    rs = np.random.RandomState(sp['seed'])
    is_val = np.zeros(len(rows), bool)
    is_val[rs.choice(len(rows), max(1, int(sp['val_frac'] * len(rows))), replace=False)] = True
    pv, fv = Q.normalize(src['ppi'][rows[is_val]], src['fs'][rows[is_val]], st)
    yv = y[is_val]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for run in runs:
        for f in ('classes.json', 'norm_stats.npz'):
            if f == 'classes.json':
                assert json.load(open(f'{QD}/{run}/{f}'))['classes'] == classes, run
            else:
                s2 = dict(np.load(f'{QD}/{run}/{f}', allow_pickle=True))
                assert all(np.array_equal(st[k], s2[k]) for k in st), run
        model = make_backbone(num_classes=len(classes), flowstats_input_size=44, ppi_input_channels=3,
                                  lambda_rgl=0.0, lambda_grl_gamma=0.0).to(dev)
        model.load_state_dict(torch.load(f'{QD}/{run}/weights/best_model.pth', map_location=dev, weights_only=False)['model_state_dict'])
        model.eval()
        lg = []
        with torch.no_grad():
            for s in range(0, len(yv), 8192):
                o = model([torch.from_numpy(pv[s:s + 8192]).to(dev), torch.from_numpy(fv[s:s + 8192]).to(dev)])
                lg.append(o['class_preds'].float().cpu())
        lg = torch.cat(lg)
        p = lg.argmax(1).numpy()
        nll = float(torch.nn.functional.cross_entropy(lg, torch.from_numpy(yv).long()))
        tp = np.bincount(yv[yv == p], minlength=len(classes)); npred = np.bincount(p, minlength=len(classes)); nt = np.bincount(yv, minlength=len(classes))
        f1 = np.where(npred + nt > 0, 2 * tp / np.maximum(npred + nt, 1), 0.0)
        res[run] = dict(val_acc=float((p == yv).mean()), val_macro_f1=float(f1.mean()), val_nll=nll, n_val=int(len(yv)))
        print(run, res[run], flush=True)
        json.dump(res, open(OUT, 'w'), indent=1)


if __name__ == '__main__':
    main()
