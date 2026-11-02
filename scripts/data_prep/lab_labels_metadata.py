#!/usr/bin/env python
"""Join flow metadata (SRC_IP, TLS_JA3, DST_ASN, TIME_FIRST, ID) onto the cached
repair rows of a frozen-source inference run, for the lab-labels study.

The inference npz files hold only true/pred labels, softmax, and embeddings for a
1/10 subsample (`embedding_indices`). Their rows are produced by
data_utils.cesnet_dataloader.CESNETParquetDataset + a shuffled DataLoader:
  1. read WEEK-2022-<w>/test.parquet, keep rows with APP in label_mapping
  2. df.sample(frac=0.1, random_state=RandomState(seed).randint(0, 2**31-1))
  3. reset_index;  DataLoader(shuffle=True, generator=Generator().manual_seed(seed))
     -> npz row i is dataset row perm[i], perm = torch.randperm(n, generator)
        drawn after the DataLoader consumes one int64 for its base seed.
This script replays 1-3 on the metadata columns only, tries the candidate
permutations, and keeps one only if label_mapping[APP] == true_labels on EVERY row
of the npz (428k rows/week). It then saves the metadata of the embedding rows.

OUT: results/critics_repro/lab_labels/meta/WEEK-2022-<w>.npz
     rows (dataset row index), id, src_ip, tls_ja3, dst_asn, day (YYYYMMDD int),
     time_first (int64 ns), label (== true_labels[embedding_indices])
     results/critics_repro/lab_labels/meta/WEEK-2022-<w>.json (join verification)

RUN (CPU, slurm cpu-killable, no gres):
  python scripts/data_prep/lab_labels_metadata.py --week 17
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import pyarrow.parquet as pq            # noqa: E402
import torch                            # noqa: E402

from data_utils.cesnet_labels import load_label_mapping   # noqa: E402

META_COLS = ['ID', 'SRC_IP', 'TLS_JA3', 'DST_ASN', 'TIME_FIRST', 'APP']


def candidate_perms(n, seed):
    """Sampler permutations to test, most likely first."""
    g = torch.Generator().manual_seed(seed)
    torch.empty((), dtype=torch.int64).random_(generator=g)   # DataLoader base seed
    yield 'base_seed_then_randperm', torch.randperm(n, generator=g).numpy()
    g = torch.Generator().manual_seed(seed)
    yield 'randperm_only', torch.randperm(n, generator=g).numpy()
    yield 'identity', np.arange(n)


def join_week(week, inf_dir, dataset_root, out_dir, frac, seed, all_rows=False):
    out_npz = out_dir / f'WEEK-2022-{week:02d}.npz'
    out_json = out_dir / f'WEEK-2022-{week:02d}.json'
    if out_npz.exists() and out_json.exists():
        print(f'[week {week}] exists, skip', flush=True)
        return
    label_map, _ = load_label_mapping(dataset_root)
    z = np.load(inf_dir / f'WEEK-2022-{week:02d}.npz')
    true_labels = z['true_labels']
    eidx = z['embedding_indices']

    df = pq.read_table(dataset_root / f'WEEK-2022-{week:02d}' / 'test.parquet',
                       columns=META_COLS).to_pandas()
    n_raw = len(df)
    df = df[df['APP'].isin(label_map)]
    rng = np.random.RandomState(seed)
    file_seed = int(rng.randint(0, 2**31 - 1))
    df = df.sample(frac=frac, random_state=file_seed).reset_index(drop=True)
    lab_df = df['APP'].map(label_map).to_numpy(np.int64)
    n = len(df)
    info = dict(week=week, n_raw=n_raw, n_sampled=n, n_npz=int(len(true_labels)),
                n_emb=int(len(eidx)), file_seed=file_seed, inf_dir=str(inf_dir))
    if n != len(true_labels):
        info['ok'] = False
        info['error'] = 'sample size differs from npz'
        json.dump(info, open(out_json, 'w'), indent=2)
        raise SystemExit(f'[week {week}] n_sampled={n} != n_npz={len(true_labels)}')

    perm, used, tried = None, None, {}
    for name, p in candidate_perms(n, seed):
        match = float((lab_df[p] == true_labels).mean())
        tried[name] = match
        if match == 1.0:
            perm, used = p, name
            break
    info['perm_match_frac'] = tried
    if perm is None:
        info['ok'] = False
        info['error'] = 'no candidate permutation reproduces true_labels exactly'
        json.dump(info, open(out_json, 'w'), indent=2)
        raise SystemExit(f'[week {week}] join FAILED: {tried}')

    # all_rows: metadata for every row of the 10% sample in npz order (dense pool);
    # default: only the embedding rows (standard repair pool).
    rows = perm if all_rows else perm[eidx]
    sub = df.iloc[rows]
    lab = lab_df[rows]
    assert np.array_equal(lab, true_labels if all_rows else true_labels[eidx])
    tf = pd.to_datetime(sub['TIME_FIRST'])
    day = (tf.dt.year * 10000 + tf.dt.month * 100 + tf.dt.day).to_numpy(np.int64)
    src = sub['SRC_IP'].astype(str).to_numpy()
    ja3 = sub['TLS_JA3'].fillna('').astype(str).to_numpy()
    np.savez_compressed(
        out_npz, rows=rows.astype(np.int64), id=sub['ID'].to_numpy(),
        src_ip=src.astype('U'), tls_ja3=ja3.astype('U'),
        dst_asn=sub['DST_ASN'].fillna(-1).to_numpy(np.int64),
        day=day, time_first=tf.astype('int64').to_numpy(), label=lab)
    info.update(ok=True, perm=used, n_all_rows_label_match=int(n),
                n_src_ip_missing=int(np.sum((src == '') | (src == 'nan') | (src == 'None'))),
                n_days=int(len(np.unique(day))), days=sorted(int(d) for d in np.unique(day)))
    json.dump(info, open(out_json, 'w'), indent=2)
    print(f'[week {week}] OK perm={used} n={n} emb={len(eidx)} days={info["n_days"]}',
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', type=int, required=True)
    ap.add_argument('--inf_dir', default='results/inference/cesnet_mm_repro_w16_vanilla')
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--out_dir', default='results/critics_repro/lab_labels/meta')
    ap.add_argument('--frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--all_rows', action='store_true',
                    help='save metadata for every sampled row (dense pool) to --out_dir')
    a = ap.parse_args()
    if a.all_rows and a.out_dir == 'results/critics_repro/lab_labels/meta':
        a.out_dir = 'results/critics_repro/lab_labels/meta_full'
    out_dir = ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    join_week(a.week, ROOT / a.inf_dir, Path(a.dataset_root), out_dir, a.frac, a.seed, a.all_rows)


if __name__ == '__main__':
    main()
