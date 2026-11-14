#!/usr/bin/env python
"""IMC27: does the 17 Feb 2025 handshake change line up in time with the F1 jump? Weekly series over the whole QUIC year
(2024-W41 source model, test flows of every week 2024-W41..2025-W22, aggregates only):
  - feature: leading full-size (>= 1,000 B) server datagrams (server-only sequence, as p8 section 7) and server bytes in the
    first 10 packets, median per week, for
      Google full handshakes of the 12 Google W08 jumper apps (p3), the same apps' resumed handshakes (control: no certificate),
      Cloudflare (AS13335) full handshakes of every app (control: other operator);
  - performance: per-week recall of the jumper apps' Google full / resumed handshake flows (frozen 2024-W41 model).
Full handshake = ClientHello without the pre_shared_key extension (41), as in b1_infra / p3 / p8.
Output: results/anatomy/paper/p13_google_weekly.json. Run (CPU, ~30 min): sbatch -J p13 scripts/anatomy/slurm/anat_cpu.slurm
scripts/anatomy/p13_google_weekly.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quic_data as Q  # noqa: E402
from anat_common import ROOT, jdump  # noqa: E402

DS = '/home/anatbr/dataset/CESNET-QUICEXT-25'
OUTJ = f'{ROOT}/results/anatomy/paper/p13_google_weekly.json'
INF = f'{ROOT}/results/anatomy/quic/infer_{Q.SRC_RUN}'
GOOGLE, CLOUDFLARE = 15169, 13335


def week_stats(w, classes, jump):
    f = f'{DS}/weeks/{w}/test.parquet'
    t = pq.read_table(f, columns=['PPI', 'DST_ASN', 'QUIC_TLS_EXT_TYPE', 'ROWKEY'])
    ppi = Q.ppi_array(t['PPI'])
    asn = t['DST_ASN'].to_numpy()
    psk = np.array([41 in (v or []) for v in t['QUIC_TLS_EXT_TYPE'].to_pylist()])
    lab = pd.read_parquet(f'{DS}/labels_v2_bare1/{w}.parquet')
    lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    z = np.load(f'{INF}/{w}.npz')
    pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
    pr = pr[~pr.index.duplicated()]
    rk = pd.Series(t['ROWKEY'].to_numpy(zero_copy_only=False))
    app = rk.map(lab).to_numpy()
    pred = rk.map(pr).map(lambda i: classes[int(i)] if pd.notna(i) else None).to_numpy()
    D, S = ppi[:, 1, :], ppi[:, 2, :]
    srv = D < 0
    srv10 = (S[:, :10] * srv[:, :10]).sum(1)
    order = np.argsort(~srv, axis=1, kind='stable')
    sseq = np.take_along_axis(np.where(srv, S, 0.0), order, 1)
    big = sseq >= 1000
    lead = np.where(big.all(1), 30, np.argmin(big, axis=1))
    has_end = lead < srv.sum(1)
    jm = np.isin(app, jump)
    groups = {'google_full_jumpers': jm & (asn == GOOGLE) & ~psk, 'google_resumed_jumpers': jm & (asn == GOOGLE) & psk,
              'cloudflare_full': (asn == CLOUDFLARE) & ~psk}
    out = {}
    for g, m in groups.items():
        mm = m & has_end
        out[g] = dict(n=int(m.sum()), srv10_median=float(np.median(srv10[m])) if m.any() else None,
                      lead_fullsize_median=float(np.median(lead[mm])) if mm.any() else None,
                      lead_fullsize_mean=float(lead[mm].mean()) if mm.any() else None,
                      recall=float((pred[m] == app[m]).mean()) if m.any() else None)
    print(w, len(rk), {g: out[g]['n'] for g in out}, flush=True)
    return out


def main():
    classes = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))['classes']
    jump = sorted(a['app'] for a in json.load(open(f'{ROOT}/results/anatomy/paper/p3_feb17.json'))['apps']
                  if a['status'] == 'jumped W08' and a['operator'] == 'Google')
    weeks = sorted(f[:-4] for f in os.listdir(INF) if f.endswith('.npz') and f[:-4] >= '2024-W41')
    res = dict(source='2024-W41', jumper_apps=jump, weeks={})
    if os.path.exists(OUTJ):
        res['weeks'] = json.load(open(OUTJ)).get('weeks', {})
    for w in weeks:
        if w in res['weeks']:
            continue
        res['weeks'][w] = week_stats(w, classes, jump)
        jdump(res, OUTJ)
    jdump(res, OUTJ)


if __name__ == '__main__':
    main()
