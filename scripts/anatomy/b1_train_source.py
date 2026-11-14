#!/usr/bin/env python
"""B1: train the QUICEXT-25 source model with the multimodal backbone, mirroring the
TLS-Year22 week-16 source recipe (exps/cesnet_mm_repro_w16_nw2):
  Multimodal_CESNET(flowstats_input_size=44, ppi_input_channels=3, lambda_rgl=0,
  lambda_grl_gamma=0); Adam lr 0.003, weight decay 1e-4; CrossEntropy; batch 64;
  100 epochs, each on a fresh seeded 10% subset of the train split (seed + epoch);
  no LR schedule. Checkpoint selection: best accuracy on a VALIDATION split held out
  from the week's TRAIN split (10%, seed 42). Test rows are never read during training
  or selection (deliberately NOT the TLS recipe, which picked on test rows).
  The same script trains the weekly-retrain anchor (--tag retrain): each retrained
  week uses its own train split with the same held-out validation rule.
Inputs: /home/anatbr/dataset/CESNET-QUICEXT-25/weeks/<week>/{train,test}.parquet, labels joined
  by ROWKEY from a label file (--labels, parquet with ROWKEY, APP), classes = the 50
  datazoo applications (background classes excluded, as TLS keeps only labelled apps).
  Normalization stats fit on the source train split (clip+mask recipe, quic_data.py).
Resumable: checkpoints every epoch (killable GPU partitions); re-running resumes.
Output: results/anatomy/quic/<tag>_<week>/{norm_stats.npz, classes.json, split.json, weights/, log.json}
Run (GPU): python scripts/anatomy/b1_train_source.py --week 2024-W41 --labels <file> [--tag source|retrain]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import quic_data as Q  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
WD = f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks'


def attach_labels(d, labels, classes):
    import pandas as pd
    lab = pd.read_parquet(labels, columns=['ROWKEY', 'APP']).drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    app = pd.Series(d['ROWKEY']).map(lab)
    keep = app.isin(classes).to_numpy()
    c2i = {c: i for i, c in enumerate(classes)}
    y = np.array([c2i[a] for a in app[keep]], np.int64)
    return keep, y, float(app.notna().mean())


def main():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset, SubsetRandomSampler
    from models.transformer_cesnet import make_backbone  # env ETC_BACKBONE: mm (default) | transformer
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--classes', default=f'{ROOT}/results/anatomy/quic/classes50.json')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--per_epoch_frac', type=float, default=0.1)
    ap.add_argument('--tag', default='source', choices=['source', 'retrain', 'retrainbal'])
    ap.add_argument('--balanced', action='store_true', help='class-balanced sampling of each epoch (weights 1/count)')
    ap.add_argument('--select', default='acc', choices=['acc', 'balacc'],
                    help='checkpoint selection on the train-split validation: accuracy or mean per-class recall')
    ap.add_argument('--val_frac', type=float, default=0.1)
    ap.add_argument('--smoke', action='store_true', help='random labels, 2 epochs, 20k rows (code test only)')
    a = ap.parse_args()
    out = f'{ROOT}/results/anatomy/quic/{a.tag}_{a.week}' + ('_SMOKE' if a.smoke else '')
    os.makedirs(f'{out}/weights', exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tr = Q.load_split(f'{WD}/{a.week}/train.parquet')      # test.parquet is never opened here
    if a.smoke:
        classes = [f'app{i}' for i in range(50)]
        rng = np.random.default_rng(0)
        ktr = np.zeros(len(tr['fs']), bool); ktr[:20000] = True
        ytr = rng.integers(0, 50, ktr.sum())
        cov = None
        a.epochs = 2
    else:
        classes = json.load(open(a.classes))
        ktr, ytr, cov = attach_labels(tr, a.labels, classes)
    json.dump(dict(classes=classes, label_coverage_train=cov), open(f'{out}/classes.json', 'w'), indent=1)
    # held-out validation split from the TRAIN rows (seeded); training uses the rest
    rows = np.where(ktr)[0]
    rs = np.random.RandomState(42)
    is_val = np.zeros(len(rows), bool)
    is_val[rs.choice(len(rows), max(1, int(a.val_frac * len(rows))), replace=False)] = True
    json.dump(dict(week=a.week, split='train', val_frac=a.val_frac, seed=42, n_fit=int((~is_val).sum()),
                   n_val=int(is_val.sum()), val_rowkeys_sha=__import__('hashlib').sha1(
                       np.sort(tr['ROWKEY'][rows[is_val]]).tobytes()).hexdigest()),
              open(f'{out}/split.json', 'w'), indent=1)
    fit_r, val_r = rows[~is_val], rows[is_val]
    yfit, yval = ytr[~is_val], ytr[is_val]
    sp = f'{out}/norm_stats.npz'
    if not os.path.exists(sp):
        np.savez(sp, **Q.fit_norm_stats(tr['ppi'][fit_r], tr['fs'][fit_r]))
    st = dict(np.load(sp, allow_pickle=True))
    pfit, ffit = Q.normalize(tr['ppi'][fit_r], tr['fs'][fit_r], st)
    pval, fval = Q.normalize(tr['ppi'][val_r], tr['fs'][val_r], st)
    dtr = TensorDataset(torch.from_numpy(pfit), torch.from_numpy(ffit), torch.from_numpy(yfit))
    dva = TensorDataset(torch.from_numpy(pval), torch.from_numpy(fval), torch.from_numpy(yval))
    cnt_fit = np.bincount(yfit, minlength=len(classes)).astype(np.float64)
    bal_w = torch.from_numpy(1.0 / np.maximum(cnt_fit[yfit], 1))
    model = make_backbone(num_classes=len(classes), flowstats_input_size=44, ppi_input_channels=3,
                              lambda_rgl=0.0, lambda_grl_gamma=0.0).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    ck = f'{out}/weights/last.pth'
    start, best, log = 0, 0.0, []
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt'])
        start, best, log = s['epoch'] + 1, s['best'], s['log']
        print('resume from epoch', start, flush=True)
    vl = DataLoader(dva, batch_size=512)
    for ep in range(start, a.epochs):
        t0 = time.time()
        n_ep = int(len(dtr) * a.per_epoch_frac)
        if a.balanced:          # class-balanced draws, same per-epoch size as the default recipe
            g = torch.Generator().manual_seed(42 + ep)
            idx = torch.multinomial(bal_w, n_ep, replacement=True, generator=g).tolist()
        else:
            import random
            idx = list(range(len(dtr)))
            random.Random(42 + ep).shuffle(idx)
            idx = idx[:n_ep]
        tl = DataLoader(dtr, batch_size=64, sampler=SubsetRandomSampler(idx), drop_last=True)
        model.train()
        if hasattr(model, 'set_epoch'):
            model.set_epoch(ep / a.epochs)
        tot = cor = 0
        for p, f, y in tl:
            p, f, y = p.to(dev), f.to(dev), y.to(dev)
            opt.zero_grad()
            o = model((p, f))['class_preds']
            loss = crit(o, y)
            loss.backward()
            opt.step()
            cor += (o.argmax(1) == y).sum().item(); tot += len(y)
        model.eval()
        vp_, vy_ = [], []
        with torch.no_grad():
            for p, f, y in vl:
                o = model((p.to(dev), f.to(dev)))['class_preds']
                vp_.append(o.argmax(1).cpu().numpy()); vy_.append(y.numpy())
        vp_, vy_ = np.concatenate(vp_), np.concatenate(vy_)
        acc = float((vp_ == vy_).mean())
        present = np.unique(vy_)
        balacc = float(np.mean([(vp_[vy_ == c] == c).mean() for c in present]))
        va = balacc if a.select == 'balacc' else acc
        log.append(dict(epoch=ep + 1, train_acc=cor / max(tot, 1), val_acc=acc, val_balacc=balacc, val_select=va,
                        sec=time.time() - t0))
        if va > best:
            best = va
            torch.save({'epoch': ep + 1, 'model_state_dict': model.state_dict(), 'val_acc': va}, f'{out}/weights/best_model.pth')
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, best=best, log=log), ck)
        print(log[-1], flush=True)
    json.dump(dict(week=a.week, n_train=int(len(dtr)), n_val=int(len(dva)), best_val_select=best, select=a.select,
                   balanced=a.balanced, log=log),
              open(f'{out}/log.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
