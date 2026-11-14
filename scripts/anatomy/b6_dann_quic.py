#!/usr/bin/env python
"""B6: label-free DANN on QUICEXT-25, one model per final-quarter week (the TLS "diagonal" protocol, fine-tune variant).

Start from the 2024-W41 source checkpoint and fine-tune with the TLS DANN recipe (exps/cesnet_tls_dann_fwd_w16_v01:
lambda_dann 1.0, GRL lambda 0.1 with the gamma-10 schedule): source = labeled 2024-W41 fit rows (the source model's own
split and normalization), target = the week's TRAIN split without labels (test rows are never read here). Adam lr 1e-4,
--epochs epochs of per_epoch_frac source rows, a target batch per source batch. Label-free selection: the last epoch.
The TLS runs trained from scratch (~2 GPU-h per week); this fine-tune variant costs ~25 min per week.
Output: results/anatomy/quic/dann_<week>/{weights/best_model.pth (classifier keys only), norm_stats.npz, classes.json,
log.json}; score with b1_infer.py --run dann_<week> --weeks <week>.
Controls (TLS lesson, memory 'DANN alignment confound'): --lambda_dann 0 keeps the target batches (BatchNorm statistics mix
source and target) but drops the adversarial loss -> dann_l0_<week>; --no_target fine-tunes on source rows only (one model,
independent of the week) -> dann_srconly.
--collect [--tag _l0|_srconly] (CPU, after inference): join labels as b1_anatomy.panel and write results/anatomy/quic/infer_dann_ft/<week>.npz
(pred, true over the 50 apps' test rows), the format p5_a1_paper.py reads for the QUIC methods.
Run (GPU): python scripts/anatomy/b6_dann_quic.py --week 2025-W10      (CPU) python scripts/anatomy/b6_dann_quic.py --collect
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

SRC = f'{ROOT}/results/anatomy/quic/{Q.SRC_RUN}'   # the QUIC source model (quic_data.SRC_RUN; was source_2024-W41 until 13 Nov)


def collect(tag=''):
    import pandas as pd
    od = f'{ROOT}/results/anatomy/quic/infer_dann{tag}_ft'
    os.makedirs(od, exist_ok=True)
    for w in json.load(open(f'{ROOT}/results/anatomy/quic/fq_weeks.json')):
        f = f'{ROOT}/results/anatomy/quic/' + ('infer_dann_srconly' if tag == '_srconly' else f'infer_dann{tag}_{w}') + f'/{w}.npz'
        if not os.path.exists(f) or os.path.exists(f'{od}/{w}.npz'):
            continue
        z = np.load(f)
        c2i = {c: i for i, c in enumerate(z['classes'])}
        lab = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
        lab = lab[lab['SPLIT'] == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
        app = pd.Series(z['rowkey']).map(lab)
        keep = app.isin(c2i).to_numpy()
        np.savez(f'{od}/{w}.npz', pred=z['pred'][keep].astype(np.int16), true=app[keep].map(c2i).to_numpy().astype(np.int16))
        print(w, int(keep.sum()), flush=True)


def main():
    import torch
    import torch.nn as nn
    from models.transformer_cesnet import make_backbone  # env ETC_BACKBONE: mm (default) | transformer
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', required=True)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--per_epoch_frac', type=float, default=0.1)
    ap.add_argument('--smoke', action='store_true', help='1 epoch on 0.1% of the source rows (code test only)')
    ap.add_argument('--lambda_dann', type=float, default=1.0)
    ap.add_argument('--no_target', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.per_epoch_frac = 1, 0.001
    run = 'dann_notarget' if a.no_target else f"dann{'_l0' if a.lambda_dann == 0 else ''}_{a.week}"   # (dann_srconly = the old no-target run)
    out = f'{ROOT}/results/anatomy/quic/{run}' + ('_SMOKE' if a.smoke else '')
    if os.path.exists(f'{out}/log.json'):
        print('exists', out)
        return
    os.makedirs(f'{out}/weights', exist_ok=True)
    for f in ('norm_stats.npz', 'classes.json'):
        shutil.copy(f'{SRC}/{f}', f'{out}/{f}')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    classes = json.load(open(f'{SRC}/classes.json'))['classes']
    st = dict(np.load(f'{SRC}/norm_stats.npz', allow_pickle=True))
    sp = json.load(open(f'{SRC}/split.json'))
    src = Q.load_split(f'{WD}/2024-W41/train.parquet')
    keep, y, _ = attach_labels(src, f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/2024-W41.parquet', classes)
    rows = np.where(keep)[0]
    rs = np.random.RandomState(sp['seed'])                       # the source model's own held-out rows stay out
    is_val = np.zeros(len(rows), bool)
    is_val[rs.choice(len(rows), max(1, int(sp['val_frac'] * len(rows))), replace=False)] = True
    ps, fs_ = Q.normalize(src['ppi'][rows[~is_val]], src['fs'][rows[~is_val]], st)
    ys = y[~is_val]
    if not a.no_target:
        tgt = Q.load_split(f'{WD}/{a.week}/train.parquet')        # labels never attached
        pt, ft = Q.normalize(tgt['ppi'], tgt['fs'], st)
    model = make_backbone(num_classes=len(classes), flowstats_input_size=44, ppi_input_channels=3,
                              lambda_rgl=0.1, lambda_grl_gamma=10.0).to(dev)
    ck = torch.load(f'{SRC}/weights/best_model.pth', map_location=dev, weights_only=False)['model_state_dict']
    missing, unexpected = model.load_state_dict(ck, strict=False)
    assert not unexpected and all(k.startswith(('domain_classifier', 'grl')) for k in missing), (missing, unexpected)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    rng = np.random.default_rng(0)
    log, bs = [], 64
    for ep in range(a.epochs):
        t0 = time.time()
        model.train()
        model.set_epoch(ep / a.epochs)
        si = rng.choice(len(ys), int(len(ys) * a.per_epoch_frac), replace=False)
        ti = None if a.no_target else rng.choice(len(pt), len(si), replace=len(pt) < len(si))
        tot = cor = dom = 0
        for b in range(0, len(si) - bs + 1, bs):
            s_ = si[b:b + bs]
            so = model((torch.from_numpy(ps[s_]).to(dev), torch.from_numpy(fs_[s_]).to(dev)))
            yb = torch.from_numpy(ys[s_]).to(dev)
            dl = torch.zeros((), device=dev)
            if not a.no_target:
                t_ = ti[b:b + bs]
                to = model((torch.from_numpy(pt[t_]).to(dev), torch.from_numpy(ft[t_]).to(dev)))
                dl = ce(so['domain_preds'], torch.zeros(len(s_), dtype=torch.long, device=dev)) + \
                    ce(to['domain_preds'], torch.ones(len(t_), dtype=torch.long, device=dev))
            loss = ce(so['class_preds'], yb) + a.lambda_dann * dl
            opt.zero_grad()
            loss.backward()
            opt.step()
            cor += (so['class_preds'].argmax(1) == yb).sum().item()
            tot += len(s_)
            dom += dl.item() * len(s_)
        log.append(dict(epoch=ep + 1, src_train_acc=cor / max(tot, 1), domain_loss=dom / max(tot, 1), sec=round(time.time() - t0, 1)))
        print(log[-1], flush=True)
    state = {k: v for k, v in model.state_dict().items() if not k.startswith(('domain_classifier', 'grl'))}
    torch.save({'epoch': a.epochs, 'model_state_dict': state, 'selection': 'last epoch (label-free)'}, f'{out}/weights/best_model.pth')
    json.dump(dict(week=None if a.no_target else a.week, source='2024-W41', source_run=Q.SRC_RUN, lambda_dann=a.lambda_dann, no_target=a.no_target,
                   recipe='fine-tune from source; GRL 0.1, gamma 10; lr 1e-4', n_source=int(len(ys)),
                   n_target=0 if a.no_target else int(len(pt)), log=log), open(f'{out}/log.json', 'w'), indent=1)


if __name__ == '__main__':
    if '--collect' in sys.argv:
        collect(sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else '')
    else:
        main()
