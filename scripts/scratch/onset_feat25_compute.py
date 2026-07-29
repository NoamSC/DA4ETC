#!/usr/bin/env python
"""Compute 25 per-application flow features per week (16..52) for the fig:onset
feature exploration (5x5 grid). Per flow -> scalar; then per-app mean over a
300k-flow subsample per week (seed 42). Writes an npz: feat[name] = [180 x nweek].
"""
import numpy as np, pandas as pd, time, sys, argparse
from pathlib import Path
ROOT = Path('/home/anatbr/students/noamshakedc/da4etc')
DS = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
sys.path.insert(0, str(ROOT))
from data_utils.cesnet_labels import load_label_mapping
name2id, _ = load_label_mapping(DS)
_ap = argparse.ArgumentParser(); _ap.add_argument('--week', type=int, default=None)
_args = _ap.parse_args()
N = 180; SAMPLE = 300_000
WEEKS = [_args.week] if _args.week is not None else list(range(16, 53))

COLS = ['APP','PPI_SIZES','PPI_IPT','PPI_DIRECTIONS','DURATION','BYTES','BYTES_REV',
        'PACKETS','PACKETS_REV','PPI_LEN','PPI_DURATION','PPI_ROUNDTRIPS',
        'FLAG_PSH','FLAG_RST','FLAG_FIN','FLAG_SYN','FLOW_ENDREASON_IDLE']

FEATS = ['mean pkt size','max pkt size','std pkt size','total bytes (PPI)',
         'mean IAT','max IAT (interleave)','std IAT',
         'mean direction','num dir changes',
         'DURATION','BYTES','BYTES_REV','PACKETS','PACKETS_REV',
         'PPI_LEN','PPI_DURATION','PPI_ROUNDTRIPS',
         'bytes/packet','rev byte ratio','rev pkt ratio',
         'frac PSH','frac RST','frac FIN','frac SYN','frac idle-end']
mats = {f: np.full((N, len(WEEKS)), np.nan) for f in FEATS}

def arr_feats(row):
    s = np.asarray(row['PPI_SIZES'], float); t = np.asarray(row['PPI_IPT'], float)
    d = np.asarray(row['PPI_DIRECTIONS'], float)
    sg = np.sign(d); nchg = int(np.sum(np.abs(np.diff(sg)) > 0)) if len(sg) > 1 else 0
    return pd.Series({
        'mean pkt size': s.mean() if len(s) else np.nan,
        'max pkt size': s.max() if len(s) else np.nan,
        'std pkt size': s.std() if len(s) else np.nan,
        'total bytes (PPI)': s.sum() if len(s) else np.nan,
        'mean IAT': t.mean() if len(t) else np.nan,
        'max IAT (interleave)': t.max() if len(t) else np.nan,
        'std IAT': t.std() if len(t) else np.nan,
        'mean direction': d.mean() if len(d) else np.nan,
        'num dir changes': nchg})

for j, w in enumerate(WEEKS):
    t0 = time.time()
    df = pd.read_parquet(DS / f'WEEK-2022-{w:02d}' / 'test.parquet', columns=COLS)
    if len(df) > SAMPLE: df = df.sample(n=SAMPLE, random_state=42)
    df = df[df['APP'].isin(name2id)].reset_index(drop=True)
    af = df.apply(arr_feats, axis=1)
    for c in af.columns: df[c] = af[c]
    df['bytes/packet'] = df['BYTES'] / df['PACKETS'].replace(0, np.nan)
    df['rev byte ratio'] = df['BYTES_REV'] / (df['BYTES'] + 1.0)
    df['rev pkt ratio'] = df['PACKETS_REV'] / (df['PACKETS'] + 1.0)
    ren = {'DURATION':'DURATION','BYTES':'BYTES','BYTES_REV':'BYTES_REV','PACKETS':'PACKETS',
           'PACKETS_REV':'PACKETS_REV','PPI_LEN':'PPI_LEN','PPI_DURATION':'PPI_DURATION',
           'PPI_ROUNDTRIPS':'PPI_ROUNDTRIPS','FLAG_PSH':'frac PSH','FLAG_RST':'frac RST',
           'FLAG_FIN':'frac FIN','FLAG_SYN':'frac SYN','FLOW_ENDREASON_IDLE':'frac idle-end'}
    for src, dst in ren.items():
        df[dst] = pd.to_numeric(df[src], errors='coerce').astype(float)
    g = df.groupby('APP')[FEATS].mean()
    for app, row in g.iterrows():
        c = name2id[app]
        for f in FEATS: mats[f][c, j] = row[f]
    print(f'  W{w:02d} n={len(df)} apps={len(g)} ({time.time()-t0:.0f}s)', flush=True)

if _args.week is not None:
    outdir = ROOT / 'results/critics_repro/feat25_parts'; outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / f'w{_args.week:02d}.npz',
                        week=_args.week, feats=np.array(FEATS, dtype=object),
                        **{f'm{i}': mats[f][:, 0] for i, f in enumerate(FEATS)})
    print(f'wrote {outdir}/w{_args.week:02d}.npz')
else:
    np.savez_compressed(ROOT/'results/critics_repro/onset_feat25_repro.npz',
                        weeks=np.array(WEEKS), feats=np.array(FEATS, dtype=object),
                        **{f'm{i}': mats[f] for i, f in enumerate(FEATS)})
    print('wrote results/critics_repro/onset_feat25_repro.npz')
