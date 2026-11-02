#!/usr/bin/env python
"""Generalized 'firefox_endpoint' builder for ANY app(s).

Runs the frozen Week-16 source model over every flow of each requested app in
weeks 16..52 (test.parquet), and records per flow: week, serving-host ASN
(DST_ASN), and whether the frozen model predicted the app correctly. This is the
data behind the endpoint-recall figure (recall per serving endpoint over the
year). Embeddings are NOT stored (not needed for the recall figure).

Usage:
  python scripts/viz/endpoint_recall_build.py --apps netflix zoom
Output per app: results/case_studies/<app>_allyear_endpoints.npz
  week (N,), asn (N,), correct (N,) bool, app_idx
"""
import os
os.environ.setdefault('CESNET_NORM_STATS', 'normalization_stats_clipmask.npz')
import sys, argparse, importlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
for p in [ROOT, f'{ROOT}/scripts/inference', f'{ROOT}/scripts/analysis', f'{ROOT}/scripts/train']:
    sys.path.insert(0, p)

from data_utils.cesnet_dataloader import create_parquet_loader
from data_utils.cesnet_labels import load_label_mapping
ri = importlib.import_module('run_inference'); run_vanilla = ri.run_vanilla
from temporal_generalization import load_model_from_checkpoint

DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
TMP = os.environ.get('TMPDIR', '/tmp')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apps', nargs='+', required=True)
    args = ap.parse_args()

    mapping, ncls = load_label_mapping(Path(DS))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = f'{ROOT}/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth'
    cfg  = f'{ROOT}/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/config.json'
    model = load_model_from_checkpoint(Path(ckpt), Path(cfg), ncls, device)
    norm = f'{DS}/normalization_stats_clipmask.npz'
    print('device', device, 'ncls', ncls, flush=True)

    for app in args.apps:
        if app not in mapping:
            print('SKIP unknown app', app, flush=True); continue
        aidx = mapping[app]
        wk_all, asn_all, corr_all = [], [], []
        for w in range(16, 53):
            tp = f'{DS}/WEEK-2022-{w:02d}/test.parquet'
            if not os.path.exists(tp):
                continue
            d = pd.read_parquet(tp)
            d = d[d.APP == app].reset_index(drop=True)
            if len(d) < 20:
                continue
            pqf = f'{TMP}/{app}_w{w}.parquet'
            d.to_parquet(pqf)
            loader = create_parquet_loader([pqf], mapping, batch_size=256, shuffle=False,
                                           num_workers=0, data_sample_frac=None,
                                           normalization_stats=norm, drop_last=False)
            true, pred, soft, emb = run_vanilla(model, loader, device)
            dfd = loader.dataset.dfs[0]
            asn = (dfd['DST_ASN'].values if 'DST_ASN' in dfd.columns else d['DST_ASN'].values)
            assert len(asn) == len(pred), f'{app} w{w} len mismatch {len(asn)} vs {len(pred)}'
            correct = (np.asarray(pred) == aidx)
            wk_all.append(np.full(len(pred), w, dtype=np.int16))
            asn_all.append(np.asarray(asn, dtype=np.int64))
            corr_all.append(correct.astype(bool))
            print(f'{app} w{w}: n={len(pred)} recall={correct.mean():.3f}', flush=True)
            try: os.remove(pqf)
            except OSError: pass
        out = f'{ROOT}/results/case_studies/{app}_allyear_endpoints.npz'
        np.savez_compressed(out, week=np.concatenate(wk_all), asn=np.concatenate(asn_all),
                            correct=np.concatenate(corr_all), app_idx=aidx)
        print('SAVED', out, 'N=', sum(len(x) for x in wk_all), flush=True)

if __name__ == '__main__':
    main()
