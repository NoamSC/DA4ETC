#!/usr/bin/env python
"""Build the firefox-settings all-year embedding cache for fig:firefox_endpoint.

Runs the frozen Week-16 source model over EVERY firefox-settings flow in weeks
16..52 (test.parquet), and saves per-flow embeddings, week, serving-host ASN
(AWS 16509 vs SSC 3766), and per-flow correctness. Downstream plotter fits one
2-D t-SNE over all firefox flows and colours by per-week flow volume, so the one
drifting cluster (the SSC server-download-fingerprint) reads across the whole
year.

Output: results/case_studies/firefox_allyear_emb.npz
  emb (N,600) float32, week (N,), asn (N,), correct (N,) bool, ff_idx int
Also writes results/case_studies/firefox_allyear_counts.csv (real per-week volumes +
per-host recall) for the caption / cross-checks.
"""
import os
os.environ.setdefault('CESNET_NORM_STATS', 'normalization_stats_clipmask.npz')
import sys, importlib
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
AWS, SSC = 16509, 3766
OUT_NPZ = f'{ROOT}/results/case_studies/firefox_allyear_emb.npz'
OUT_CSV = f'{ROOT}/results/case_studies/firefox_allyear_counts.csv'
TMP = os.environ.get('TMPDIR', '/tmp')

mapping, ncls = load_label_mapping(Path(DS))
FF = mapping['firefox-settings']
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', device, 'ncls', ncls, 'FF', FF, flush=True)

ckpt = f'{ROOT}/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth'
cfg = f'{ROOT}/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/config.json'
model = load_model_from_checkpoint(Path(ckpt), Path(cfg), ncls, device)
norm = f'{DS}/normalization_stats_clipmask.npz'

emb_all, wk_all, asn_all, corr_all = [], [], [], []
rows = []
for w in range(16, 53):
    tp = f'{DS}/WEEK-2022-{w:02d}/test.parquet'
    if not os.path.exists(tp):
        continue
    d = pd.read_parquet(tp)
    d = d[d.APP == 'firefox-settings'].reset_index(drop=True)
    if len(d) < 20:
        continue
    ffpq = f'{TMP}/ff_allyear_w{w}.parquet'
    d.to_parquet(ffpq)
    loader = create_parquet_loader([ffpq], mapping, batch_size=256, shuffle=False,
                                   num_workers=0, data_sample_frac=None,
                                   normalization_stats=norm, drop_last=False)
    true, pred, soft, emb = run_vanilla(model, loader, device)
    dfd = loader.dataset.dfs[0]
    asn = (dfd['DST_ASN'].values if 'DST_ASN' in dfd.columns else d['DST_ASN'].values)
    assert len(asn) == len(pred), f'w{w} len mismatch asn{len(asn)} pred{len(pred)}'
    correct = (pred == FF)
    emb_all.append(emb.astype(np.float32))
    wk_all.append(np.full(len(pred), w, dtype=np.int16))
    asn_all.append(np.asarray(asn, dtype=np.int64))
    corr_all.append(correct.astype(bool))

    def rec(m):
        n = int(m.sum())
        return (float(correct[m].mean()) if n else float('nan'), n)
    ra, na = rec(asn == AWS)
    rs, ns = rec(asn == SSC)
    rows.append(dict(w=w, n=len(pred), n_aws=na, n_ssc=ns,
                     rec_aws=ra, rec_ssc=rs, rec_all=float(correct.mean())))
    print(f'w{w}: n={len(pred)} AWS={na}({ra:.3f}) SSC={ns}({rs:.3f}) '
          f'overall={correct.mean():.3f}', flush=True)
    try:
        os.remove(ffpq)
    except OSError:
        pass

emb = np.concatenate(emb_all)
week = np.concatenate(wk_all)
asn = np.concatenate(asn_all)
correct = np.concatenate(corr_all)
np.savez_compressed(OUT_NPZ, emb=emb, week=week, asn=asn, correct=correct, ff_idx=FF)
pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
print('SAVED', OUT_NPZ, 'N=', len(week), flush=True)
print('SAVED', OUT_CSV, flush=True)
