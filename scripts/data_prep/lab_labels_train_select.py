#!/usr/bin/env python
"""Lab-style label selection INSIDE a week's train.parquet (item 4: weekly-retrain / MFWDD rows).

The weekly-retrain oracle trains on week w's train.parquet (rows disjoint from the scored test
rows). Its lab-label version must keep that timing and only change which flows are labeled, so
recording sessions are drawn from the same train.parquet rows with the standard labeling rule
(scripts/analysis/lab_labels.py: true-app cells client x DST_ASN x day, widening ladder,
equal split, S sessions/app). Indices are rows of the TRAINING DATASET exactly as
train_per_week_cesnet builds it (ParquetCESNETDataset, data_sample_frac=1.0, seed=42:
filter APP in label_mapping, df.sample(frac=1.0, random_state=RandomState(42).randint), reset
index), so the training wrapper can restrict to them with a Subset.

OUT: results/critics_repro/lab_labels/train_select/WEEK-2022-NN_K<K>_S<S>_s<seed>.npz
     idx (dataset rows), log (per-week counts), n_rows (train dataset size)
RUN (CPU): python scripts/data_prep/lab_labels_train_select.py --week 41 --K 1000
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402
import pyarrow.parquet as pq                        # noqa: E402

import lab_labels as LL                             # noqa: E402
from data_utils.cesnet_labels import load_label_mapping   # noqa: E402

META_COLS = ['SRC_IP', 'TLS_JA3', 'DST_ASN', 'TIME_FIRST', 'APP']


class ArrayMeta(LL.WeekMeta):
    """WeekMeta built from arrays (train.parquet rows) instead of a meta npz."""

    def __init__(self, src, ja3, asn, day, labels):            # noqa: super().__init__ not called
        bad = np.isin(src, ['', 'nan', 'None'])
        client = np.where(bad, np.char.add('ja3:', ja3), src)
        self.client_str = client
        self.client_vocab, self.client = np.unique(client, return_inverse=True)
        self.asn, self.day, self.labels = asn, day, labels
        self.n_client_fallback = int(bad.sum())
        self.by_class = {}
        order = np.argsort(labels, kind='stable')
        cls, start = np.unique(labels[order], return_index=True)
        bounds = list(start) + [len(order)]
        for i, c in enumerate(cls):
            self.by_class[int(c)] = order[bounds[i]:bounds[i + 1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--week', type=int, required=True)
    ap.add_argument('--K', type=int, required=True)
    ap.add_argument('--S', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limits', default='client+asn+day')
    ap.add_argument('--dataset_root', default='/home/anatbr/dataset/CESNET-TLS-Year22_v2')
    ap.add_argument('--out_dir', default='results/critics_repro/lab_labels/train_select')
    a = ap.parse_args()
    out = ROOT / a.out_dir / f'WEEK-2022-{a.week:02d}_K{a.K}_S{a.S}_s{a.seed}.npz'
    if out.exists():
        print('exists', out); return
    root = Path(a.dataset_root)
    lm, _ = load_label_mapping(root)
    df = pq.read_table(root / f'WEEK-2022-{a.week:02d}' / 'train.parquet', columns=META_COLS).to_pandas()
    df = df[df['APP'].isin(lm)]
    file_seed = int(np.random.RandomState(42).randint(0, 2**31 - 1))    # train loader: seed 42, 1 file
    df = df.sample(frac=1.0, random_state=file_seed).reset_index(drop=True)
    lab = df['APP'].map(lm).to_numpy(np.int64)
    tf = pd.to_datetime(df['TIME_FIRST'])
    meta = ArrayMeta(df['SRC_IP'].astype(str).to_numpy().astype('U'),
                     df['TLS_JA3'].fillna('').astype(str).to_numpy().astype('U'),
                     df['DST_ASN'].fillna(-1).to_numpy(np.int64),
                     (tf.dt.year * 10000 + tf.dt.month * 100 + tf.dt.day).to_numpy(np.int64), lab)
    picks, sess = [], dict(requested=0, obtained=0, sessions=0, short=0, widened=0, apps_recorded=0)
    for c in range(len(lm)):
        rows, lg = LL.record_app(meta, c, a.K * a.S, a.S, a.limits,
                                 np.random.default_rng([a.seed, a.week, c]))
        for s_ in lg['sessions']:
            sess['requested'] += s_['requested']; sess['obtained'] += s_['obtained']
            sess['sessions'] += int(not s_['missing']); sess['short'] += int(s_['short'])
            sess['widened'] += int(s_['level'] > 0)
        if len(rows):
            sess['apps_recorded'] += 1
            picks.append(rows)
    idx = np.sort(np.concatenate(picks)) if picks else np.empty(0, np.int64)
    assert np.array_equal(lab[idx], meta.labels[idx])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, idx=idx, n_rows=len(lab), log=json.dumps(sess),
                        label_counts=np.bincount(lab[idx], minlength=len(lm)))
    print(f'week {a.week} K={a.K} S={a.S}: {len(idx):,} of {len(lab):,} train rows selected, {sess}', flush=True)


if __name__ == '__main__':
    main()
