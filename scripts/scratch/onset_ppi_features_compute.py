#!/usr/bin/env python
"""Stage 1 for the extended fig:onset: per-application MEAN PACKET SIZE and MEAN
INTER-ARRIVAL TIME (from raw PPI) for weeks 16..52, so the onset heatmap can be
redrawn on these raw flow features (does the discrete jump show up there too?).

Per flow: mean of PPI_SIZES (bytes) and mean of PPI_IPT (ms). Then per-app mean
over a fixed 300k-flow subsample per week (seed 42). Writes an npz with
app_id-indexed matrices [n_app x n_week] for both features + the week list.
Out: results/critics_repro/onset_ppi_features_repro.npz
"""
import numpy as np, pandas as pd, json, time
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
DS = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
WEEKS = list(range(16, 53))
SAMPLE = 300_000

# canonical label mapping (app name -> id), so columns align with the embedding fig
import sys; sys.path.insert(0, str(ROOT))
from data_utils.cesnet_labels import load_label_mapping
name2id, _ = load_label_mapping(DS)
N = 180

ps_mat = np.full((N, len(WEEKS)), np.nan)     # mean packet size per app/week
iat_mat = np.full((N, len(WEEKS)), np.nan)    # mean inter-arrival time per app/week

for j, w in enumerate(WEEKS):
    t0 = time.time()
    p = DS / f'WEEK-2022-{w:02d}' / 'test.parquet'
    df = pd.read_parquet(p, columns=['APP', 'PPI_SIZES', 'PPI_IPT'])
    if len(df) > SAMPLE:
        df = df.sample(n=SAMPLE, random_state=42)
    df = df[df['APP'].isin(name2id)]
    df['mps'] = df['PPI_SIZES'].apply(lambda a: float(np.mean(a)) if len(a) else np.nan)
    df['miat'] = df['PPI_IPT'].apply(lambda a: float(np.mean(a)) if len(a) else np.nan)
    g = df.groupby('APP')[['mps', 'miat']].mean()
    for app, row in g.iterrows():
        c = name2id[app]
        ps_mat[c, j] = row['mps']; iat_mat[c, j] = row['miat']
    print(f'  W{w:02d} n={len(df)} apps={len(g)} ({time.time()-t0:.0f}s)', flush=True)

np.savez_compressed(ROOT / 'results/critics_repro/onset_ppi_features_repro.npz',
                    weeks=np.array(WEEKS), ps_mat=ps_mat, iat_mat=iat_mat)
print('wrote results/critics_repro/onset_ppi_features_repro.npz')
