#!/usr/bin/env python
"""IMC27 STEP 2.5: AdaBN and TENT on CESNET-QUICEXT-25 (source 2024-W41, multimodal backbone), for A1.

Mirrors the TLS A1 runs (scripts/inference/run_inference.py): model reset to the source weights at the
start of every week; rows of the week in a seeded random order (np.random.default_rng(42)); AdaBN = BN
uses the test batch's statistics, no parameter update (TLS 'bnstats', batch 256); TENT = entropy
minimisation on the BN affine parameters, Adam lr 1e-3, 1 step per batch, predictions from the forward
pass of that step, dropout off (TLS 'tent', batch 64). A batch of one row is padded by repeating it.
Rows = every TEST row of the 50 apps (labels joined by ROWKEY exactly as b1_anatomy.panel), so the per-app
counts match the static panel row for row; background flows are not fed (TLS-Year22 holds app flows only).
Labels select rows only; they never enter adaptation.

Output: results/anatomy/quic/infer_tta_<method>_bs<bs>/<week>.npz (rowkey, pred int16, true int16), skips
existing weeks. Run: python scripts/anatomy/b5_tta_quic.py --method bnstats|tent [--weeks w1,w2] [--max_rows N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import quic_data as Q  # noqa: E402
import b1_anatomy as B  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
WD = f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks'
RUN = Q.SRC_RUN


def main():
    import torch
    import torch.nn as nn
    from models.transformer_cesnet import make_backbone  # env ETC_BACKBONE: mm (default) | transformer
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['bnstats', 'tent'])
    ap.add_argument('--bs', type=int, default=None)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weeks', default='forward')
    ap.add_argument('--max_rows', type=int, default=0, help='timing/smoke: only the first N shuffled rows')
    a = ap.parse_args()
    bs = a.bs or (256 if a.method == 'bnstats' else 64)
    rd = f'{ROOT}/results/anatomy/quic/{RUN}'
    classes = json.load(open(f'{rd}/classes.json'))['classes']
    c2i = {c: i for i, c in enumerate(classes)}
    st = dict(np.load(f'{rd}/norm_stats.npz', allow_pickle=True))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = make_backbone(num_classes=len(classes), flowstats_input_size=44, ppi_input_channels=3,
                              lambda_rgl=0.0, lambda_grl_gamma=0.0).to(dev)
    ck = torch.load(f'{rd}/weights/best_model.pth', map_location=dev, weights_only=False)
    src_state = {k: v.clone() for k, v in ck['model_state_dict'].items()}
    allw = sorted(os.listdir(WD))
    weeks = [w for w in allw if w > '2024-W41' and w not in B.EXCL] if a.weeks == 'forward' else a.weeks.split(',')
    od = f'{ROOT}/results/anatomy/quic/infer_tta_{a.method}_bs{bs}' + ('_SMOKE' if a.max_rows else '')
    os.makedirs(od, exist_ok=True)

    def configure():
        # BN running stats are dropped below, so from the second week the model has no such keys
        have = model.state_dict().keys()
        model.load_state_dict({k: v for k, v in src_state.items() if k in have})
        model.eval()
        model.requires_grad_(False)
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.track_running_stats = False
                m.running_mean = m.running_var = None
                if a.method == 'tent':
                    m.train()
                    m.requires_grad_(True)
        if a.method == 'tent':
            ps = [p for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
                  for p in m.parameters() if p.requires_grad]
            assert ps, 'TENT: no BN parameters'
            return torch.optim.Adam(ps, lr=a.lr)
        return None

    for w in weeks:
        op = f'{od}/{w}.npz'
        if os.path.exists(op):
            print(w, 'exists, skip', flush=True)
            continue
        t0 = time.time()
        d = Q.load_split(f'{WD}/{w}/test.parquet')
        lab = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
        lab = lab[lab['SPLIT'] == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
        app = pd.Series(d['ROWKEY']).map(lab)
        assert app.notna().all(), f'label join failed {w}'
        keep = np.flatnonzero(app.isin(c2i).to_numpy())
        order = keep[np.random.default_rng(42).permutation(len(keep))]
        if a.max_rows:
            order = order[:a.max_rows]
        true = app.to_numpy()[order]
        true = np.array([c2i[x] for x in true], np.int16)
        opt = configure()
        preds = []
        for s in range(0, len(order), bs):
            ix = order[s:s + bs]
            p, f = Q.normalize(d['ppi'][ix], d['fs'][ix], st)
            n = len(ix)
            if n == 1:
                p, f = np.repeat(p, 2, 0), np.repeat(f, 2, 0)
            x = (torch.from_numpy(p).to(dev), torch.from_numpy(f).to(dev))
            if opt is None:
                with torch.no_grad():
                    lg = model(x)['class_preds']
            else:
                with torch.enable_grad():
                    lg = model(x)['class_preds']
                    (-(lg.softmax(1) * lg.log_softmax(1)).sum(1).mean()).backward()
                    opt.step()
                    opt.zero_grad()
            preds.append(lg[:n].argmax(1).detach().cpu().numpy().astype(np.int16))
        pred = np.concatenate(preds)
        np.savez(op, rowkey=d['ROWKEY'][order], pred=pred, true=true, classes=np.array(classes))
        print(w, 'rows', len(order), 'acc %.4f' % (pred == true).mean(), '%.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
