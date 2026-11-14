#!/usr/bin/env python
"""B10: train the QUIC source model (2024-W41) to convergence. The original run (source_2024-W41) stopped at 100 epochs of 10%
of the rows with validation accuracy still rising (best at epoch 98); 10 more full-data epochs (dann_srconly) raised its final-
quarter macro-F1 0.483 -> 0.559, and the UniAlign no-alignment control (source rows only, up to 100 more epochs) reached 0.635
(NUMBERS A5c), so the source was still under-trained. Here: continue from the original checkpoint on the same fit rows, Adam
lr 1e-4 (the fine-tune rate of dann_srconly), 10% of the fit rows per epoch, validation accuracy on the source model's own held-out
rows (never target data) after every epoch, keep the best, stop after --patience epochs without improvement (max --epochs).
Output: results/anatomy/quic/source_converged/{weights/best_model.pth, norm_stats.npz, classes.json, split.json, log.json}
(resumable); score with b1_infer.py --run source_converged.
Run (GPU): python scripts/anatomy/b10_converge_source.py
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import quic_data as Q  # noqa: E402
from b1_train_source import ROOT, WD, attach_labels  # noqa: E402

SRC = f'{ROOT}/results/anatomy/quic/source_2024-W41'
OUT = f'{ROOT}/results/anatomy/quic/source_converged'


def main():
    import torch
    import torch.nn as nn
    from models.transformer_cesnet import make_backbone  # env ETC_BACKBONE: mm (default) | transformer
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--patience', type=int, default=30)
    ap.add_argument('--per_epoch_frac', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=1e-4)
    a = ap.parse_args()
    os.makedirs(f'{OUT}/weights', exist_ok=True)
    for f in ('norm_stats.npz', 'classes.json', 'split.json'):
        shutil.copy(f'{SRC}/{f}', f'{OUT}/{f}')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    classes = json.load(open(f'{SRC}/classes.json'))['classes']
    st = dict(np.load(f'{SRC}/norm_stats.npz', allow_pickle=True))
    sp = json.load(open(f'{SRC}/split.json'))
    src = Q.load_split(f'{WD}/2024-W41/train.parquet')
    keep, y, _ = attach_labels(src, f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/2024-W41.parquet', classes)
    rows = np.where(keep)[0]
    rs = np.random.RandomState(sp['seed'])                       # the source model's own held-out validation rows
    is_val = np.zeros(len(rows), bool)
    is_val[rs.choice(len(rows), max(1, int(sp['val_frac'] * len(rows))), replace=False)] = True
    ps, fs_ = Q.normalize(src['ppi'][rows[~is_val]], src['fs'][rows[~is_val]], st)
    pv, fv = Q.normalize(src['ppi'][rows[is_val]], src['fs'][rows[is_val]], st)
    ys, yv = y[~is_val], y[is_val]
    model = make_backbone(num_classes=len(classes), flowstats_input_size=44, ppi_input_channels=3).to(dev)
    ck = f'{OUT}/weights/last.pth'
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s['model'])
        opt.load_state_dict(s['opt'])
        start, best, best_ep, log = s['epoch'] + 1, s['best'], s['best_ep'], s['log']
    else:
        sd = torch.load(f'{SRC}/weights/best_model.pth', map_location=dev, weights_only=False)['model_state_dict']
        model.load_state_dict(sd, strict=False)
        start, best, best_ep, log = 0, -1.0, -1, []
    ce = nn.CrossEntropyLoss()
    rng = np.random.default_rng(start)
    bs = 64

    def val_acc():
        model.eval()
        cor = 0
        with torch.no_grad():
            for b in range(0, len(yv), 4096):
                o = model((torch.from_numpy(pv[b:b + 4096]).to(dev), torch.from_numpy(fv[b:b + 4096]).to(dev)))
                cor += (o['class_preds'].argmax(1).cpu().numpy() == yv[b:b + 4096]).sum()
        return cor / len(yv)

    if start == 0:
        best, best_ep = val_acc(), 0
        log.append(dict(epoch=0, val_acc=float(best)))
        print(log[-1], flush=True)
    for ep in range(start, a.epochs):
        if ep - best_ep > a.patience:
            break
        t0 = time.time()
        model.train()
        si = rng.choice(len(ys), int(len(ys) * a.per_epoch_frac), replace=False)
        tot = cor = 0
        for b in range(0, len(si) - bs + 1, bs):
            s_ = si[b:b + bs]
            o = model((torch.from_numpy(ps[s_]).to(dev), torch.from_numpy(fs_[s_]).to(dev)))
            yb = torch.from_numpy(ys[s_]).to(dev)
            loss = ce(o['class_preds'], yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            cor += (o['class_preds'].argmax(1) == yb).sum().item()
            tot += len(s_)
        va = float(val_acc())
        log.append(dict(epoch=ep + 1, train_acc=cor / max(tot, 1), val_acc=va, sec=round(time.time() - t0, 1)))
        print(log[-1], flush=True)
        if va > best:
            best, best_ep = va, ep + 1
            torch.save({'epoch': ep + 1, 'model_state_dict': model.state_dict(), 'val_acc': va,
                        'selection': 'best accuracy on the source held-out rows'}, f'{OUT}/weights/best_model.pth')
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, best=best, best_ep=best_ep, log=log), ck)
    json.dump(dict(week='2024-W41', start='source_2024-W41 best_model', lr=a.lr, per_epoch_frac=a.per_epoch_frac, patience=a.patience,
                   best_val_acc=best, best_epoch=best_ep, n_fit=int(len(ys)), n_val=int(len(yv)), log=log), open(f'{OUT}/log.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
