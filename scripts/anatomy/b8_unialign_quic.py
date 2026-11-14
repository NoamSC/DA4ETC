#!/usr/bin/env python
"""B8: UniAlign (wang2026unialign) on CESNET-QUICEXT-25, the TLS train-better-once baseline (scripts/baselines/unialign_train.py).

UniAlign uses source data only (no target rows at all): domain-alignment training over S=7 source domains (the 7 collection days
of the source week 2024-W41, local date of TIME_FIRST + 1 h; the hour-rounded 23:00 stamps of the last day are clipped into it, as
TLS clipped its boundary spill) + stable model ensembling. unialign_train.{alignment_loss, StableEnsembler, build_epoch_batches}
are imported unchanged; TLS hyper-parameters: CE with label smoothing 0.1, alpha 0.5, 64 rows per domain per step, ~10% of the
fit rows per epoch, Adam wd 1e-4, <= 100 epochs, flat-valley ensembling n_s 10, n_e 5, r 1.1, tau 0.01.
QUIC changes (NUMBERS A5c): starts from quic_data.SRC_RUN (TLS trained from scratch) and therefore uses the fine-tune lr 1e-4 that
produced SRC_RUN (TLS 3e-3 from scratch); rows = b6's source fit rows; validation loss = the source model's own held-out rows of the
source train split (TLS: the source week's test rows; QUIC never selects on test rows); 50 classes.
--train  -> results/anatomy/quic/unialign/{weights/best_model.pth, norm_stats.npz, classes.json, log.json} (resumable)
--infer  -> results/anatomy/quic/infer_unialign/<week>.npz over every forward week (b7 row set and format)
Matched control (--alpha 0 -> unialign_noalign/, infer_unialign_noalign/): identical run (same start, lr, epochs, day-balanced
batches, label smoothing, ensembling selection) without the alignment loss; splits UniAlign's gain into extra training vs alignment.
Run (GPU): python scripts/anatomy/b8_unialign_quic.py --train --infer [--alpha 0] [--smoke]
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from b7_uda_quic import ROOT, BASE, WD, QD, RUN, forward_weeks, load_source, week_rows, save, predict  # noqa: E402
import quic_data as Q  # noqa: E402


def TAG(a):
    return ('_noalign' if a.alpha == 0 else '') + a.tag


def source_domains(classes, st):
    from b1_train_source import attach_labels
    sp = json.load(open(f'{QD}/source_{Q.SRC_WEEK}/split.json'))
    path = f'{WD}/{Q.SRC_WEEK}/train.parquet'
    src = Q.load_split(path, meta=True)
    keep, y, _ = attach_labels(src, f'{BASE}/labels_v2_bare1/{Q.SRC_WEEK}.parquet', classes)
    rows = np.where(keep)[0]
    rs = np.random.RandomState(sp['seed'])                      # b6 / source split: held-out validation rows
    is_val = np.zeros(len(rows), bool)
    is_val[rs.choice(len(rows), max(1, int(sp['val_frac'] * len(rows))), replace=False)] = True
    ts = pq.read_table(path, columns=['TIME_FIRST']).column(0).to_pandas()
    day = (ts + pd.Timedelta(hours=1)).dt.date.to_numpy()
    days = json.load(open(f'{WD}/{Q.SRC_WEEK}/week.json'))['days']
    day = np.array([str(x) for x in day])
    day = np.where(day > days[-1], days[-1], day)
    assert set(day) == set(days), sorted(set(day))
    did = np.array([days.index(x) for x in day], np.int64)
    p, f = Q.normalize(src['ppi'][rows], src['fs'][rows], st)
    return p, f, y, did[rows], is_val, days


def train(a, dev):
    import torch
    import torch.nn.functional as F
    import unialign_train as UA
    out = f'{QD}/unialign' + TAG(a) + ('_SMOKE' if a.smoke else '')
    if os.path.exists(f'{out}/log.json'):
        print('exists', out, flush=True)
        return out
    os.makedirs(f'{out}/weights', exist_ok=True)
    for f in ('norm_stats.npz', 'classes.json'):
        shutil.copy(f'{QD}/{RUN}/{f}', f'{out}/{f}')
    model, classes, st = load_source(dev)
    p, f, y, did, is_val, days = source_domains(classes, st)
    fit = np.flatnonzero(~is_val)
    val = np.flatnonzero(is_val)
    S, B = 7, 64
    dom_idx = [fit[did[fit] == d] for d in range(S)]
    for d in range(S):
        print('domain', d, days[d], len(dom_idx[d]), flush=True)
    steps = int(a.per_epoch_frac * len(fit) / (S * B))
    epochs = 3 if a.smoke else a.epochs
    n_s, n_e = (2, 1) if a.smoke else (10, 5)
    if a.smoke:
        steps = 20
    pv, fv, yv = (torch.from_numpy(x) for x in (p[val], f[val], y[val]))
    torch.manual_seed(42)
    np.random.seed(42)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    ens = UA.StableEnsembler(n_s, n_e, 1.1, 0.01)
    sp_ = f'{out}/weights/unialign_state.pth'
    start, best, hist = 1, None, []
    if os.path.exists(sp_):
        s = torch.load(sp_, map_location='cpu', weights_only=False)
        model.load_state_dict(s['model']); opt.load_state_dict(s['optimizer']); ens.load_state_dict(s['ensembler'])
        start, best, hist = s['epoch'] + 1, s['best_fallback'], s['history']
        torch.set_rng_state(s['torch_rng'])
        print('resumed at epoch', start, flush=True)
    erng = np.random.RandomState(42 + 1000)
    for _ in range(start - 1):
        erng.randint(0, 2 ** 31 - 1)

    def val_loss():
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for s in range(0, len(yv), 8192):
                lg = model([pv[s:s + 8192].to(dev), fv[s:s + 8192].to(dev)])['class_preds']
                tot += F.cross_entropy(lg, yv[s:s + 8192].to(dev), reduction='sum').item()
        return tot / len(yv)

    stop = 'max_epochs'
    for ep in range(start, epochs + 1):
        t0 = time.time()
        bl = UA.build_epoch_batches(dom_idx, steps, B, np.random.RandomState(erng.randint(0, 2 ** 31 - 1)))
        model.train()
        model.set_epoch(ep - 1)
        sums = np.zeros(4)
        for ix in bl:
            ix = np.asarray(ix)
            yb = torch.from_numpy(y[ix]).to(dev)
            o = model([torch.from_numpy(p[ix]).to(dev), torch.from_numpy(f[ix]).to(dev)])
            ce = F.cross_entropy(o['class_preds'], yb, label_smoothing=0.1)
            lm, lc = UA.alignment_loss(o['features'], S, B)
            loss = ce + a.alpha * (lm + lc)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sums += [ce.item(), lm.item(), lc.item(), (o['class_preds'].argmax(1) == yb).float().mean().item()]
        vl = val_loss()
        hist.append(dict(epoch=ep, ce=sums[0] / len(bl), l_mean=sums[1] / len(bl), l_cov=sums[2] / len(bl),
                         train_acc=sums[3] / len(bl), val_loss=vl, sec=round(time.time() - t0, 1)))
        print(hist[-1], flush=True)
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best is None or vl < best[0]:
            best = (vl, ep, state)
        overfit = ens.step(ep, state, vl)
        torch.save(dict(model=state, optimizer=opt.state_dict(), ensembler=ens.state_dict(), epoch=ep, best_fallback=best,
                        history=hist, torch_rng=torch.get_rng_state()), sp_ + '.tmp')
        os.replace(sp_ + '.tmp', sp_)
        if overfit:
            stop = f'overfit_detected_epoch_{ep}'
            break
    if ens.theta is not None:
        final, origin = ens.theta, f'UniAlign ensemble: t_s={ens.t_s}, merged epochs {ens.merged_epochs}'
    else:
        final, origin = best[2], f'fallback best-val epoch {best[1]} (flat valley never detected)'
    model.load_state_dict(final)
    vl = val_loss()
    torch.save({'epoch': ens.t_s if ens.t_s is not None else best[1], 'model_state_dict': final,
                'selection': origin + ' (source validation rows only)'}, f'{out}/weights/best_model.pth')
    json.dump(dict(source_run=RUN, lr=a.lr, alpha=a.alpha, label_smoothing=0.1, batch_per_domain=B, steps_per_epoch=steps,
                   domains={days[d]: int(len(dom_idx[d])) for d in range(S)}, n_val=int(len(val)), origin=origin, stop=stop,
                   final_val_loss=vl, history=hist), open(f'{out}/log.json', 'w'), indent=1)
    os.remove(sp_)
    print('final', origin, 'val_loss %.4f' % vl, flush=True)
    return out


def infer(a, dev, rd):
    import torch
    from models.transformer_cesnet import make_backbone  # env ETC_BACKBONE: mm (default) | transformer
    classes = json.load(open(f'{rd}/classes.json'))['classes']
    st = dict(np.load(f'{rd}/norm_stats.npz', allow_pickle=True))
    model = make_backbone(num_classes=len(classes), flowstats_input_size=44, ppi_input_channels=3,
                              lambda_rgl=0.0, lambda_grl_gamma=0.0).to(dev)
    model.load_state_dict(torch.load(f'{rd}/weights/best_model.pth', map_location=dev, weights_only=False)['model_state_dict'])
    od = f'{QD}/infer_unialign' + TAG(a) + ('_SMOKE' if a.smoke else '')
    os.makedirs(od, exist_ok=True)
    for w in (forward_weeks()[-1:] if a.smoke else forward_weeks()):
        if os.path.exists(f'{od}/{w}.npz'):
            continue
        R = week_rows(w, classes, st)
        save(od, w, R, predict(model, R['ppi'], R['fs'], dev).argmax(1).numpy(), classes)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--infer', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='3 epochs x 20 steps, ensembling 2/1, one week of inference')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--per_epoch_frac', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--alpha', type=float, default=0.5, help='alignment weight; 0 = matched control (-> unialign_noalign)')
    ap.add_argument('--tag', default='', help='output-dir suffix (e.g. a source-extension run started from QUIC_SRC_RUN)')
    a = ap.parse_args()
    sys.path.insert(0, f'{ROOT}/scripts/baselines')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rd = f'{QD}/unialign' + TAG(a) + ('_SMOKE' if a.smoke else '')
    if a.train:
        rd = train(a, dev)
    if a.infer:
        infer(a, dev, rd)


if __name__ == '__main__':
    main()
