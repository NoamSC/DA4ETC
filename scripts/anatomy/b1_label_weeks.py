#!/usr/bin/env python
"""B1: label the Zenodo QUICEXT-25 weekly splits with CESNET's servicemap.csv
(received from J. Luxemburk 2026-10-26; /home/anatbr/dataset/CESNET-QUICEXT-25/datazoo/servicemap.csv).

Rule engine (semantics validated against the official labels of the datazoo L file,
see --validate):
  - every 'Domains' entry is either an exact host or a wildcard '*.suffix'
  - exact host match wins; otherwise the LONGEST matching wildcard suffix wins
  - BARE (option): whether '*.x' also matches the host 'x' itself
  - no match -> 'default-background'
Outputs per week: /home/anatbr/dataset/CESNET-QUICEXT-25/labels/<week>.parquet (ROWKEY, APP, SPLIT)
plus labels/summary.json (per-week class counts).
Run: python -I scripts/anatomy/b1_label_weeks.py [--bare 0|1] [--validate]
"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
BASE = f'/home/anatbr/dataset/CESNET-QUICEXT-25'
SMAP = f'{BASE}/datazoo/servicemap.csv'
H5 = f'{BASE}/datazoo/CESNET-QUICEXT-25-L.h5'


def load_rules():
    exact, wild = {}, {}
    with open(SMAP, newline='') as fh:
        for r in csv.DictReader(fh):
            for d in r['Domains'].split(','):
                d = d.strip().lower().rstrip('.')
                if not d:
                    continue
                if d.startswith('*.'):
                    wild[d[2:]] = r['Tag']
                else:
                    exact[d] = r['Tag']
    return exact, wild


class Labeler:
    def __init__(self, bare):
        self.exact, self.wild = load_rules()
        self.bare = bare
        self.cache = {}

    def __call__(self, sni):
        if sni in self.cache:
            return self.cache[sni]
        s = (sni or '').lower().rstrip('.')
        tag = self.exact.get(s)
        if tag is None and s:
            lab = s.split('.')
            # most specific wildcard first. With bare=1, '*.x' also matches host 'x', and that
            # (i = 0) is MORE specific than any proper suffix of x (fix 2026-10-27: the bare check
            # used to run after the suffix loop, so play.google.com hit *.google.com first).
            for i in range(0 if self.bare else 1, len(lab)):
                suf = '.'.join(lab[i:])
                if suf in self.wild:
                    tag = self.wild[suf]
                    break
        tag = tag or 'default-background'
        self.cache[sni] = tag
        return tag


def validate(bare_options=(0, 1), max_rows_per_table=200000):
    """Compare the engine with the official APP labels in the datazoo L file."""
    import tables
    enum = json.load(open(f'{ROOT}/results/anatomy/quic/datazoo_app_enum.json'))
    res = {}
    with tables.open_file(H5) as db:
        tabs = list(db.get_node('/flows'))
        pick = tabs[::max(1, len(tabs) // 24)]            # ~24 days spread over the year
        rows = []
        for t in pick:
            n = min(t.nrows, max_rows_per_table)
            d = t.read(0, n)
            sni = [x.decode() if isinstance(x, bytes) else str(x) for x in d['QUIC_SNI']]
            rows.append(pd.DataFrame({'table': t._v_name, 'sni': sni, 'app': [enum[str(int(a))] for a in d['APP']]}))
        df = pd.concat(rows)
    for b in bare_options:
        L = Labeler(b)
        pred = df['sni'].map(L)
        ok = pred == df['app']
        mism = df[~ok].assign(pred=pred[~ok]).groupby(['app', 'pred']).size().sort_values(ascending=False).head(15)
        res[f'bare={b}'] = dict(n=int(len(df)), agreement=float(ok.mean()),
                                agreement_50apps=float(ok[~df['app'].str.contains('background')].mean()),
                                top_mismatches={f'{a} -> {p}': int(c) for (a, p), c in mism.items()})
        print(f'bare={b}', res[f'bare={b}']['agreement'], res[f'bare={b}']['agreement_50apps'], flush=True)
    res['tables_used'] = sorted(set(df['table']))
    json.dump(res, open(f'{BASE}/labels_validation_v2.json', 'w'), indent=1)
    return res


def label_weeks(bare):
    L = Labeler(bare)
    od = f'{BASE}/labels_v2_bare{bare}'
    os.makedirs(od, exist_ok=True)
    summ = {}
    for wk in sorted(os.listdir(f'{BASE}/weeks')):
        op = f'{od}/{wk}.parquet'
        if os.path.exists(op):
            continue
        parts = []
        for split in ('train', 'test'):
            t = pq.read_table(f'{BASE}/weeks/{wk}/{split}.parquet', columns=['ROWKEY', 'QUIC_SNI']).to_pandas()
            parts.append(pd.DataFrame({'ROWKEY': t['ROWKEY'], 'APP': t['QUIC_SNI'].map(L), 'SPLIT': split}))
        lab = pd.concat(parts, ignore_index=True)
        lab.to_parquet(op, index=False)
        summ[wk] = lab[lab['SPLIT'] == 'test']['APP'].value_counts().to_dict()
        print(wk, len(lab), flush=True)
    sp = f'{od}/summary.json'
    old = json.load(open(sp)) if os.path.exists(sp) else {}
    old.update(summ)
    json.dump(dict(old, _rules=dict(bare=bare, n_exact=len(L.exact), n_wild=len(L.wild))), open(sp, 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bare', type=int, default=0)
    ap.add_argument('--validate', action='store_true')
    a = ap.parse_args()
    if a.validate:
        validate()
    else:
        label_weeks(a.bare)
