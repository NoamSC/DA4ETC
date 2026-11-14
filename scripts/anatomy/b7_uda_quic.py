#!/usr/bin/env python
"""B7: the label-free adaptation methods of the TLS maintenance figure on CESNET-QUICEXT-25 (source = quic_data.SRC_RUN).

Per-week episodic methods (model reset to the source weights at the start of every week; zero target labels):
  cotta      CoTTA, scripts/inference/run_inference.run_cotta imported unchanged; TLS args of slurm_files/repro/cotta_w16.slurm:
             batch 64, lr 1e-3, 1 step, EMA 0.99, restore 0.01, anchor gate 0.9, 32 augmentations, noise std 0.02.
  selftrain  confidence self-training, scripts/baselines/netttt_selftrain.{finetune,evaluate_cached} imported unchanged:
             pseudo-labels with source softmax >= 0.997, whole-model fine-tune Adam lr 1e-4, 3 epochs, batch 500, re-predict.
  proteus    Proteus, scripts/baselines/proteus_cesnet_maintenance.adapt_model (the verbatim reference code) imported unchanged:
             100 epochs, batch 256, Adam lr 1e-3, GMM threshold 0.6, origin stream = labeled source rows; last epoch.
Rows (as b5_tta_quic.py): every TEST row of the 50 apps in the seeded b5 order (default_rng(42)); labels select rows only and
never enter adaptation. CoTTA streams only the repair-pool rows of that order by default (its output covers those rows only). Output: results/anatomy/quic/infer_<method>/<week>.npz with rowkey, pred, true, classes (the
infer_tta_* format) + row (position in test.parquet, exact alignment with the repair-pool embedding_indices).
Recipe changes for QUIC (recorded in NUMBERS A5c): 50 classes; source = SRC_RUN; self-training adapts on all 50-app test rows
(TLS: the 10% weekly sample); CoTTA (~0.1 s per batch of 64: ~10 GPU-h on all rows) and Proteus (100 epochs) adapt on the
week's repair-pool rows (the 1/10 subsample's 50-app rows; GPU budget); Proteus' origin stream is a 10% sample of the source
fit rows (b6 split), its batches come from FastIter (same batches, faster glue), the per-epoch target-label macro-F1 print of
the reference loop is not computed (no target labels), and a week whose adapted model gives NaN is a failure.

dann       full-year DANN: per forward week run b6_dann_quic.py --week (unchanged recipe), b1_infer.py --run dann_<week>, then
           write infer_dann/<week>.npz (50-app rows) in the same format.

Run (GPU): python scripts/anatomy/b7_uda_quic.py --method cotta|selftrain|proteus|dann [--weeks w1,w2] [--max_rows N --epochs E]
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, ROOT, f'{ROOT}/scripts/baselines', f'{ROOT}/scripts/inference'):
    sys.path.insert(0, p)
import quic_data as Q  # noqa: E402
from b1_anatomy import EXCL  # noqa: E402

BASE = '/home/anatbr/dataset/CESNET-QUICEXT-25'
WD = f'{BASE}/weeks'
QD = f'{ROOT}/results/anatomy/quic'
RUN = Q.SRC_RUN


def forward_weeks():
    return [w for w in sorted(os.listdir(WD)) if w > Q.SRC_WEEK and w not in EXCL]


def test_labels(w):
    lab = pd.read_parquet(f'{BASE}/labels_v2_bare1/{w}.parquet')
    return lab[lab['SPLIT'] == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']


def load_source(dev):
    import torch
    from models.transformer_cesnet import make_backbone  # env ETC_BACKBONE: mm (default) | transformer
    rd = f'{QD}/{RUN}'
    classes = json.load(open(f'{rd}/classes.json'))['classes']
    st = dict(np.load(f'{rd}/norm_stats.npz', allow_pickle=True))
    model = make_backbone(num_classes=len(classes), flowstats_input_size=44, ppi_input_channels=3,
                              lambda_rgl=0.0, lambda_grl_gamma=0.0).to(dev)
    model.load_state_dict(torch.load(f'{rd}/weights/best_model.pth', map_location=dev, weights_only=False)['model_state_dict'])
    return model, classes, st


def week_rows(w, classes, st, max_rows=0):
    """The week's 50-app test rows in the b5 order, normalized; eval = repair-pool row (source embedding_indices)."""
    path = f'{WD}/{w}/test.parquet'
    d = Q.load_split(path, meta=False)
    rk = pq.read_table(path, columns=['ROWKEY']).column(0).to_numpy()
    app = pd.Series(rk).map(test_labels(w))
    assert app.notna().all(), f'label join failed {w}'
    c2i = {c: i for i, c in enumerate(classes)}
    keep = np.flatnonzero(app.isin(c2i).to_numpy())
    order = keep[np.random.default_rng(42).permutation(len(keep))]
    if max_rows:
        order = order[:max_rows]
    eidx = np.load(f'{QD}/infer_{RUN}/{w}.npz')['embedding_indices']
    ppi, fs = Q.normalize(d['ppi'][order], d['fs'][order], st)
    return dict(rowkey=rk[order], row=order.astype(np.int64), true=app.to_numpy()[order].astype(object),
                ppi=ppi, fs=fs, eval=np.isin(order, eidx), c2i=c2i)


def save(od, w, R, pred, classes, **extra):
    true = np.array([R['c2i'][x] for x in R['true']], np.int16)
    tmp = f'{od}/{w}.tmp.npz'
    np.savez(tmp, rowkey=R['rowkey'], pred=np.asarray(pred).astype(np.int16), true=true, classes=np.array(classes),
             row=R['row'], **extra)
    os.replace(tmp, f'{od}/{w}.npz')
    ev = R['eval']
    print(w, 'rows', len(true), 'acc %.4f' % (pred == true).mean(), 'eval rows', int(ev.sum()),
          'eval acc %.4f' % (pred[ev] == true[ev]).mean(), flush=True)


def predict(model, ppi, fs, dev, bs=8192):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(ppi), bs):
            lg = model([torch.from_numpy(ppi[s:s + bs]).to(dev), torch.from_numpy(fs[s:s + bs]).to(dev)])['class_preds']
            out.append(lg.float().cpu())
    return torch.cat(out)


def source_fit_rows(classes, st, frac, seed=0):
    """Labeled source rows for Proteus' origin stream: b6's fit rows (source split minus its validation), seeded frac sample."""
    from b1_train_source import attach_labels
    sp = json.load(open(f'{QD}/source_{Q.SRC_WEEK}/split.json'))
    src = Q.load_split(f'{WD}/{Q.SRC_WEEK}/train.parquet', meta=True)
    keep, y, _ = attach_labels(src, f'{BASE}/labels_v2_bare1/{Q.SRC_WEEK}.parquet', classes)
    rows = np.where(keep)[0]
    rs = np.random.RandomState(sp['seed'])
    is_val = np.zeros(len(rows), bool)
    is_val[rs.choice(len(rows), max(1, int(sp['val_frac'] * len(rows))), replace=False)] = True
    fit, yf = rows[~is_val], y[~is_val]
    pick = np.sort(np.random.default_rng(seed).choice(len(fit), int(frac * len(fit)), replace=False))
    p, f = Q.normalize(src['ppi'][fit[pick]], src['fs'][fit[pick]], st)
    return p, f, yf[pick]


class FastIter:
    """Drop-in for proteus_cesnet_maintenance._load_iter (CESNET glue, not Proteus code): same ((ppi, fs), label) batches, a
    fresh random permutation per pass and drop_last when training, but indexes whole tensors (kept on the GPU) instead of
    collating 256 single rows; the TLS glue was CPU-bound (~4x slower on QUIC)."""

    def __init__(self, X, y, batch_size, is_train=True, num_workers=0):
        self.X, self.y, self.bs, self.train = X, y, batch_size, is_train

    def __len__(self):
        n = len(self.y)
        return n // self.bs if self.train else -(-n // self.bs)

    def __iter__(self):
        import torch
        n = len(self.y)
        idx = torch.randperm(n) if self.train else torch.arange(n)
        stop = n - n % self.bs if self.train else n
        for s in range(0, stop, self.bs):
            i = idx[s:s + self.bs]
            yield (self.X[0][i.to(self.X[0].device)], self.X[1][i.to(self.X[1].device)]), self.y[i.to(self.y.device)]


def run_dann(weeks, classes, variant='dann'):
    """variant: dann (lambda 1), dann_l0 (control: same target batches, no adversarial loss), dann_notarget (control: the same 10
    epochs on source rows only; one model for all weeks). Model dirs dann_<week> / dann_l0_<week> / dann_notarget."""
    od = f'{QD}/infer_{variant}'
    os.makedirs(od, exist_ok=True)
    for w in weeks:
        if os.path.exists(f'{od}/{w}.npz'):
            print(w, 'exists, skip', flush=True)
            continue
        t0 = time.time()
        run = 'dann_notarget' if variant == 'dann_notarget' else f'{variant}_{w}'
        extra = {'dann': [], 'dann_l0': ['--lambda_dann', '0'], 'dann_notarget': ['--no_target']}[variant]
        if not os.path.exists(f'{QD}/{run}/log.json'):
            subprocess.run([sys.executable, f'{HERE}/b6_dann_quic.py', '--week', w] + extra, check=True)   # --week is ignored with --no_target
        subprocess.run([sys.executable, f'{HERE}/b1_infer.py', '--run', run, '--weeks', w], check=True)
        z = np.load(f'{QD}/infer_{run}/{w}.npz')
        assert list(z['classes']) == list(classes)
        app = pd.Series(z['rowkey']).map(test_labels(w))
        assert app.notna().all(), f'label join failed {w}'
        c2i = {c: i for i, c in enumerate(classes)}
        keep = np.flatnonzero(app.isin(c2i).to_numpy())
        eidx = z['embedding_indices']
        R = dict(rowkey=z['rowkey'][keep], row=keep.astype(np.int64), true=app.to_numpy()[keep], eval=np.isin(keep, eidx), c2i=c2i)
        save(od, w, R, z['pred'][keep].astype(np.int64), classes, source_run=np.array(run))
        print(w, '%s %.0fs' % (variant, time.time() - t0), flush=True)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['cotta', 'selftrain', 'proteus', 'dann', 'dann_l0', 'dann_notarget',
                                                        'selftrain_ctrl', 'proteus_ctrl'])
    ap.add_argument('--weeks', default='forward')
    ap.add_argument('--max_rows', type=int, default=0, help='smoke/timing: only the first N rows of the b5 order')
    ap.add_argument('--epochs', type=int, default=100, help='Proteus epochs (TLS 100)')
    ap.add_argument('--adapt_rows', default='eval', choices=['eval', 'all'], help='Proteus adaptation rows')
    ap.add_argument('--origin_frac', type=float, default=0.1, help='Proteus origin stream: fraction of the source fit rows')
    ap.add_argument('--cotta_rows', default='eval', choices=['all', 'eval'],
                    help='CoTTA stream: repair-pool rows (default, budget) or all 50-app rows (-> infer_cotta_allrows, ~10 GPU-h)')
    a = ap.parse_args()
    fw = forward_weeks()
    weeks = fw if a.weeks == 'forward' else a.weeks.split(',')
    assert all(w in fw for w in weeks), weeks
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, classes, st = load_source(dev)
    if a.method.startswith('dann'):
        return run_dann(weeks, classes, a.method)
    smoke = a.max_rows or (a.method == 'proteus' and a.epochs != 100)
    od = f'{QD}/infer_{a.method}' + ('_allrows' if a.method == 'cotta' and a.cotta_rows == 'all' else '') + ('_SMOKE' if smoke else '')
    os.makedirs(od, exist_ok=True)
    src_state = {k: v.clone() for k, v in model.state_dict().items()}
    print('method', a.method, 'source', RUN, 'weeks', weeks, 'dev', dev,
          torch.cuda.get_device_name(0) if dev == 'cuda' else '', flush=True)

    if a.method.startswith('proteus'):
        import proteus_cesnet_maintenance as PR
        PR.args = argparse.Namespace(batch_size=256, num_workers=0)
        PR.EPOCHS = a.epochs
        PR._macro_f1 = lambda *_: {'F1-score': float('nan')}     # reference loop printed target-label F1; not computed here
        PR._load_iter = FastIter                                   # data glue only (create_pseudo_labels calls it too)
        po, fo, yo = source_fit_rows(classes, st, a.origin_frac)
        origin_loader = FastIter((torch.from_numpy(po).to(dev), torch.from_numpy(fo).to(dev)), torch.from_numpy(yo).long().to(dev), 256)
        print('origin rows', len(yo), flush=True)
    if a.method.startswith('selftrain'):
        import netttt_selftrain as ST
    if a.method == 'selftrain_ctrl':                                 # labeled source fit rows for the same-budget control
        ps_, fs_, ys_ = source_fit_rows(classes, st, 1.0, seed=1)
        ps_, fs_, ys_ = torch.from_numpy(ps_), torch.from_numpy(fs_), torch.from_numpy(ys_).long()
    if a.method == 'cotta':
        import run_inference as RI

    for w in weeks:
        if os.path.exists(f'{od}/{w}.npz'):
            print(w, 'exists, skip', flush=True)
            continue
        t0 = time.time()
        R = week_rows(w, classes, st, a.max_rows)
        tl = time.time() - t0
        widx = fw.index(w)
        if a.method == 'selftrain':
            model.load_state_dict(src_state)                         # strict: parameters and BN buffers
            P, F_ = torch.from_numpy(R['ppi']), torch.from_numpy(R['fs'])
            conf, vp = ST.evaluate_cached(model, P, F_, dev, 4096).softmax(1).max(1)
            mask = conf >= 0.997
            seed = 42 + widx
            torch.manual_seed(seed)
            if int(mask.sum()) >= 2:
                ST.finetune(model, P[mask], F_[mask], vp[mask], dev, lr=1e-4, epochs=3, batch_size=500, seed=seed)
            pred = ST.evaluate_cached(model, P, F_, dev, 4096).argmax(1).numpy()
            extra = dict(n_pseudo=np.int64(mask.sum()), vanilla_pred=vp.numpy().astype(np.int16))
        elif a.method == 'selftrain_ctrl':                           # same fine-tune, same row count, labeled SOURCE rows instead
            model.load_state_dict(src_state)
            P, F_ = torch.from_numpy(R['ppi']), torch.from_numpy(R['fs'])
            n = int((ST.evaluate_cached(model, P, F_, dev, 4096).softmax(1).max(1)[0] >= 0.997).sum())   # = self-training's row count
            seed = 42 + widx
            torch.manual_seed(seed)
            ii = torch.from_numpy(np.random.default_rng(seed).choice(len(ys_), min(n, len(ys_)), replace=n > len(ys_)))
            if n >= 2:
                ST.finetune(model, ps_[ii], fs_[ii], ys_[ii], dev, lr=1e-4, epochs=3, batch_size=500, seed=seed)
            pred = ST.evaluate_cached(model, P, F_, dev, 4096).argmax(1).numpy()
            extra = dict(n_source_rows=np.int64(n))
        elif a.method == 'proteus_ctrl':                             # same steps / optimizer / lr on the origin stream only
            random.seed(2024); torch.manual_seed(2024); np.random.seed(2024)
            model.load_state_dict(src_state)
            adapter = PR.ProteusAdapter(model).to(dev)
            opt = torch.optim.Adam(adapter.parameters(), lr=1e-3)
            ce = torch.nn.CrossEntropyLoss()
            n_adapt = int(R['eval'].sum()) if a.adapt_rows == 'eval' else len(R['ppi'])
            steps = a.epochs * (n_adapt // 256)                     # FastIter(train) drops the last partial batch
            it = iter(origin_loader)
            adapter.train()
            for _ in range(steps):
                try:
                    xb, yb = next(it)
                except StopIteration:
                    it = iter(origin_loader)
                    xb, yb = next(it)
                opt.zero_grad()
                out, _f = adapter(xb)
                ce(out, yb).backward()
                opt.step()
            lg = predict(model, R['ppi'], R['fs'], dev)
            if not torch.isfinite(lg).all():
                print(w, 'FAILED: non-finite logits; no output', flush=True)
                continue
            pred = lg.argmax(1).numpy()
            extra = dict(n_adapt=np.int64(n_adapt), steps=np.int64(steps))
        elif a.method == 'cotta':
            if a.cotta_rows == 'eval':                               # stream only the repair-pool rows (b5 order kept)
                R = {k: (v[R['eval']] if isinstance(v, np.ndarray) else v) for k, v in R.items()}
            torch.manual_seed(42 + widx)
            n = len(R['ppi'])
            Pg, Fg = torch.from_numpy(R['ppi']).to(dev), torch.from_numpy(R['fs']).to(dev)

            def batches():
                for s in range(0, n, 64):
                    yield [Pg[s:s + 64], Fg[s:s + 64]], torch.zeros(min(64, n - s), dtype=torch.long)  # dummy labels, echoed only
            _, pred, _, _ = RI.run_cotta(model, batches(), dev, src_state, lr=1e-3, rst_m=0.01, ap=0.9, n_aug=32,
                                         noise_std=0.02, steps=1, reset=True)
            extra = dict(stream=np.array(a.cotta_rows))
        else:  # proteus
            random.seed(2024); torch.manual_seed(2024); np.random.seed(2024)
            model.load_state_dict(src_state)
            adapter = PR.ProteusAdapter(model).to(dev)
            sel = R['eval'] if a.adapt_rows == 'eval' else np.ones(len(R['ppi']), bool)
            P, F_ = torch.from_numpy(R['ppi'][sel]).to(dev), torch.from_numpy(R['fs'][sel]).to(dev)
            z = torch.zeros(len(P), dtype=torch.long, device=dev)    # no target labels anywhere
            PR.adapt_model(adapter, (P, F_), FastIter((P, F_), z, 256, True), origin_loader,
                           FastIter((P, F_), z, 256, False), None, dev, 0.6)
            lg = predict(model, R['ppi'], R['fs'], dev)
            if not torch.isfinite(lg).all():
                print(w, 'FAILED: adapted model gives non-finite logits; no output', flush=True)
                continue
            pred = lg.argmax(1).numpy()
            extra = dict(n_adapt=np.int64(sel.sum()), epochs=np.int64(a.epochs))
        save(od, w, R, np.asarray(pred), classes, **extra)
        print(w, '%s load %.0fs total %.0fs' % (a.method, tl, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
