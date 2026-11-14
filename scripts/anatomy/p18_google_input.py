#!/usr/bin/env python
"""IMC27 (A3c): what in the model's INPUT changed for Google's full handshakes in 2025-W08 that the static QUIC model
(quic_data.SRC_RUN = source_final, fit on 2024-W41) had not seen in training, and which change makes it misclassify.

Populations (the 18 Google W08 jumper apps of p13, flows to AS15169; full handshake = no pre_shared_key extension 41):
  TRAIN  = 2024-W41 train split, the rows the model was FIT on (labelled rows minus the seeded 10% validation rows, exactly as
           b1_train_source / b11_source_val; checked against split.json n_fit),
  W41t   = 2024-W41 test split, PRE = 2025-W06 + W07 test (last pre-step weeks), POST = 2025-W08 + W09 test,
  CTRL   = 2025-W02 / W03 test (a non-step week pair). Controls: the same apps' resumed handshakes; Cloudflare (AS13335) full.
Stages:
  extract (CPU): per population, the model inputs (PPI 3x30, 44 flow stats) + SNI, FP_EXT, labels, cached in
    results/anatomy/p18_cache/<pop>.npz (+ a class-capped sample of every class's TRAIN rows for the "absorbing classes" check).
  analyze (GPU): source_final predictions on every cached row (checked against infer_source_final for test rows), then
    1. descriptive: per-position size / direction / IPT distributions TRAIN vs PRE vs POST, and the share of POST flows whose
       first-k packet signature (direction + size bucket) occurs among TRAIN flows of the same app;
    2. interventions (same model, same rows): replace one input group of each POST flow with the values of a matched donor flow
       (same app + SNI + FP_EXT, else app + SNI, else app) drawn from TRAIN / PRE, and the reverse (POST values into TRAIN / PRE
       flows); matched same-period donors are the swap-artifact baseline; share of the recall loss restored =
       (recall_swap - recall_post) / (recall_donor_period - recall_post);
    3. where misclassified POST flows go and whether those classes' TRAIN flows look like the new pattern;
    controls: the same interventions on resumed handshakes, Cloudflare full handshakes and the W02 -> W03 pair.
Output: results/anatomy/paper/p18_google_input.json (+ figs/anatomy/paper/fig_google_input.png).
Run: sbatch -J p18x scripts/anatomy/slurm/anat_cpu.slurm scripts/anatomy/p18_google_input.py --stage extract
     sbatch -J p18 scripts/anatomy/slurm/anat_gpu.slurm scripts/anatomy/p18_google_input.py --stage analyze
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/anatbr/students/noamshakedc/da4etc')
import quic_data as Q  # noqa: E402
from anat_common import ROOT, jdump  # noqa: E402

DS = '/home/anatbr/dataset/CESNET-QUICEXT-25'
WD = f'{DS}/weeks'
CACHE = f'{ROOT}/results/anatomy/p18_cache'
OUTJ = f'{ROOT}/results/anatomy/paper/p18_google_input.json'
OUTF = f'{ROOT}/figs/anatomy/paper/fig_google_input.png'
RUN = Q.SRC_RUN
GOOGLE, CLOUDFLARE = 15169, 13335
POPS = {'TRAIN': ('2024-W41', 'train'), 'W41t': ('2024-W41', 'test'), 'W02': ('2025-W02', 'test'), 'W03': ('2025-W03', 'test'),
        'W06': ('2025-W06', 'test'), 'W07': ('2025-W07', 'test'), 'W08': ('2025-W08', 'test'), 'W09': ('2025-W09', 'test')}
PER_CLASS = 4000   # TRAIN sample per class for the absorbing-classes check


def jumpers():
    return json.load(open(f'{ROOT}/results/anatomy/paper/p13_google_weekly.json'))['jumper_apps']


def classes():
    return json.load(open(f'{ROOT}/results/anatomy/quic/{RUN}/classes.json'))['classes']


def extract(pop):
    week, split = POPS[pop]
    op = f'{CACHE}/{pop}.npz'
    if os.path.exists(op):
        print(pop, 'cached', flush=True)
        return
    f = f'{WD}/{week}/{split}.parquet'
    d = Q.load_split(f, meta=True)
    ext = pq.read_table(f, columns=['QUIC_TLS_EXT_TYPE'])['QUIC_TLS_EXT_TYPE'].to_pylist()
    psk = np.array([41 in (v or []) for v in ext])
    lab = pd.read_parquet(f'{DS}/labels_v2_bare1/{week}.parquet')
    lab = lab[lab.SPLIT == split].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    app = pd.Series(d['ROWKEY']).map(lab).to_numpy().astype(object)
    cl = classes()
    labelled = pd.Series(app).isin(cl).to_numpy()
    fit = np.ones(len(app), bool)
    if split == 'train':   # the rows the model was fit on: labelled rows minus the seeded validation rows (b1_train_source)
        sp = json.load(open(f'{ROOT}/results/anatomy/quic/{RUN}/split.json'))
        rows = np.where(labelled)[0]
        rs = np.random.RandomState(sp['seed'])
        is_val = np.zeros(len(rows), bool)
        is_val[rs.choice(len(rows), max(1, int(sp['val_frac'] * len(rows))), replace=False)] = True
        assert int((~is_val).sum()) == sp['n_fit'], ((~is_val).sum(), sp['n_fit'])
        fit[:] = False
        fit[rows[~is_val]] = True
    asn = d['DST_ASN']
    jm = pd.Series(app).isin(jumpers()).to_numpy()
    keep = labelled & fit & ((jm & (asn == GOOGLE)) | ((asn == CLOUDFLARE) & ~psk))
    samp = np.zeros(len(app), bool)
    if split == 'train':   # class-capped sample of every class (absorbing-classes check)
        rng = np.random.RandomState(1)
        for c in cl:
            idx = np.where(labelled & fit & (app == c))[0]
            samp[rng.choice(idx, min(PER_CLASS, len(idx)), replace=False)] = True
    sel = keep | samp
    out = dict(ppi=d['ppi'][sel], fs=d['fs'][sel], app=app[sel].astype(str), psk=psk[sel], asn=asn[sel].astype(np.int64),
               sni=pd.Series(d['QUIC_SNI'][sel]).astype(str).to_numpy(), fp=pd.Series(d['FP_EXT'][sel]).astype(str).to_numpy(),
               fpc=pd.Series(d['FP_CLIENT'][sel]).astype(str).to_numpy(), rowkey=d['ROWKEY'][sel].astype(np.int64),
               t=pd.to_datetime(d['TIME_FIRST'][sel]).astype('int64').to_numpy(), in_main=keep[sel], in_samp=samp[sel])
    os.makedirs(CACHE, exist_ok=True)
    np.savez(op, **out)
    print(pop, 'rows', len(app), 'kept', int(sel.sum()), 'main', int(keep.sum()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['extract', 'analyze'])
    ap.add_argument('--pops', default=','.join(POPS))
    a = ap.parse_args()
    if a.stage == 'extract':
        for p in a.pops.split(','):
            extract(p)
    else:
        analyze()


if __name__ == '__main__':
    main()
