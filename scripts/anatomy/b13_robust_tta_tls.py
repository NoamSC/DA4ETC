#!/usr/bin/env python
"""B13: LAME and SAR on CESNET-TLS-Year22 (week-16 multimodal source), reviewer item N10 b3; methods as b12_robust_tta_quic.py.

Start model, rows and batches = the TLS A1 runs (a1_adaptation_damage.py MM-w16; slurm_files/run_inference_tent.slurm):
exps/cesnet_mm_repro_w16_nw2 / WEEK-2022-16 best_model.pth, clip+mask stats (CESNET_NORM_STATS), run_inference's week loader
(10% sample, seed 42, seeded shuffle, batch 64, drop_last False), so true_labels[i] is the same row as in the static
(results/inference/cesnet_mm_repro_w16_vanilla), AdaBN and TENT outputs. Episodic per week. Forward weeks 17-52 only.
  lame  frozen source model (eval mode); LAME per loader batch (kNN 5, 100 iterations), b12.lame_groups.
  sar   SAR on the BN affine parameters, BN batch statistics, dropout off (as the TLS TENT run), b12.SARStepper (C = 180).
Output: results/inference_repro/week_16_<method>/WEEK-2022-NN.npz (true_labels, pred_labels; + resets for SAR).
Run (GPU): CESNET_NORM_STATS=normalization_stats_clipmask.npz python scripts/anatomy/b13_robust_tta_tls.py --method lame|sar
           [--weeks 17,18]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts/inference')
os.environ.setdefault('CESNET_NORM_STATS', 'normalization_stats_clipmask.npz')
import run_inference as RI  # noqa: E402  (repo path bootstrap inside)
import b12_robust_tta_quic as B12  # noqa: E402


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['lame', 'sar'])
    ap.add_argument('--weeks', default='17-52')
    a = ap.parse_args()
    assert os.environ['CESNET_NORM_STATS'] == 'normalization_stats_clipmask.npz'
    if '-' in a.weeks:
        lo, hi = map(int, a.weeks.split('-'))
        want = set(range(lo, hi + 1))
    else:
        want = {int(x) for x in a.weeks.split(',')}
    dev = 'cuda:0'
    root = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    exp = Path(f'{ROOT}/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16')
    lm, C = RI.load_label_mapping(root)
    model = RI.load_model_from_checkpoint(exp / 'weights' / 'best_model.pth', exp / 'config.json', C, dev)
    src_state = {k: v.clone() for k, v in model.state_dict().items()}
    od = Path(f'{ROOT}/results/inference_repro/week_16_{a.method}')
    od.mkdir(parents=True, exist_ok=True)
    print('method', a.method, 'classes', C, 'out', od, torch.cuda.get_device_name(0), flush=True)
    for wd in RI.get_available_weeks(root):
        wk = int(wd.name.rsplit('-', 1)[-1])
        if wk not in want:
            continue
        op = od / f'{wd.name}.npz'
        if op.exists():
            print(wd.name, 'exists, skip', flush=True)
            continue
        t0 = time.time()
        loader = RI.create_week_loader(wd, lm, batch_size=64, num_workers=0, data_sample_frac=0.1, seed=42, use_multimodal=True)
        model.load_state_dict(src_state)
        trues, preds, extra = [], [], {}
        if a.method == 'lame':
            model.eval()
            buf_l, buf_f, buf_n = [], [], []

            def flush():
                if not buf_n:
                    return
                if all(n == 64 for n in buf_n):
                    G = len(buf_n)
                    Y = B12.lame_groups(torch.cat(buf_l).view(G, 64, -1), torch.cat(buf_f).view(G, 64, -1))
                    preds.append(Y.argmax(-1).reshape(-1).cpu().numpy())
                else:
                    for lg, fe in zip(buf_l, buf_f):
                        preds.append(B12.lame_groups(lg[None], fe[None]).argmax(-1).reshape(-1).cpu().numpy())
                buf_l.clear(), buf_f.clear(), buf_n.clear()
            with torch.no_grad():
                for inputs, labels in loader:
                    n = labels.shape[0]
                    o = model(RI._pad_singleton(RI._move(inputs, dev)))
                    trues.append(labels.numpy())
                    buf_l.append(o['class_preds'][:n])
                    buf_f.append(o['features'][:n])
                    buf_n.append(n)
                    if len(buf_n) == 64 or n != 64:
                        flush()
                flush()
        else:
            S = B12.SARStepper(model, src_state, C)
            for inputs, labels in loader:
                p, f = RI._move(inputs, dev)
                trues.append(labels.numpy())
                preds.append(S.step(p, f).cpu().numpy())
            extra = dict(resets=np.int64(S.resets))
            model = RI.load_model_from_checkpoint(exp / 'weights' / 'best_model.pth', exp / 'config.json', C, dev)
        t, pr = np.concatenate(trues), np.concatenate(preds)
        assert len(t) == len(pr)
        tmp = op.with_name(op.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, true_labels=t, pred_labels=pr.astype(np.int64), **extra)
        tmp.replace(op)
        print(wd.name, 'rows', len(t), 'acc %.4f' % (t == pr).mean(), '%.0fs' % (time.time() - t0), extra, flush=True)


if __name__ == '__main__':
    main()
