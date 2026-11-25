#!/usr/bin/env python
"""Talk A3: one typical "docker-registry" flow before its step and one after it, as packet strips.

Step week = 27 (the paper's fit; talk_assets/data/c_lookups.json C6). Windows = the three weeks before the step (24-26) and
the step week plus two (27-29), as the case studies (paper App. cases). Flows = every docker-registry row of those weeks' test
split (CESNET-TLS-Year22_v2 WEEK-*/test.parquet). Each flow = its first 30 packets as signed sizes (PPI_SIZES x PPI_DIRECTIONS,
+ client->server, - server->client; 0 past the flow's end). Typical flow = the smallest L1 distance to the per-position median
of all flows in its window (ties: lowest ID).
Figure: bars at packet index, up blue = client->server, down orange = server->client, height = bytes; the first server packet
outlined. 6 x 2 in, 300 dpi, fonts >= 11 pt; before and after share the x and y scales.
Output: talk_assets/media/fig_flow_example.png, fig_flow_example_after.png, talk_assets/data/a3_flow_example.json
Run (repo root): python talk_assets/scripts/a3_fig_flow_example.py
"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
from a2_jump_taxonomy import padded  # noqa: E402
from anat_common import flatten_png  # noqa: E402

DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
APP, STEP, NP = 'docker-registry', 27, 30
BLUE, ORANGE, INK = '#2a7bd5', '#ee6a3a', '#333333'
FS = 11
plt.rcParams.update({'font.size': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
                     'font.family': 'DejaVu Sans', 'axes.edgecolor': '#999999'})


def window(weeks):
    S, ids, wk, sni = [], [], [], []
    for w in weeks:
        t = pq.read_table(f'{DS}/WEEK-2022-{w:02d}/test.parquet', columns=['ID', 'TLS_SNI', 'PPI_SIZES', 'PPI_DIRECTIONS'],
                          filters=[('APP', '=', APP)])
        S.append(padded(t['PPI_SIZES'], NP) * padded(t['PPI_DIRECTIONS'], NP))
        ids.append(t['ID'].to_numpy())
        wk.append(np.full(t.num_rows, w))
        sni.append(t['TLS_SNI'].to_numpy(zero_copy_only=False))
    S, ids, wk, sni = np.concatenate(S), np.concatenate(ids), np.concatenate(wk), np.concatenate(sni)
    med = np.median(S, 0)
    d = np.abs(S - med).sum(1)
    best = np.lexsort((ids, d))[0]
    srv = np.flatnonzero(S[best] < 0)
    first_srv = S[:, :][np.arange(len(S)), np.where((S < 0).any(1), (S < 0).argmax(1), 0)]
    return dict(weeks=list(weeks), n_flows=int(len(S)), median=med.tolist(), pick_id=int(ids[best]), pick_week=int(wk[best]),
                pick_sni=str(sni[best]), pick_l1=float(d[best]), pick=S[best].astype(int).tolist(),
                n_packets=int((S[best] != 0).sum()), first_server_index=int(srv[0]) + 1 if len(srv) else None,
                first_server_bytes_median_all_flows=float(np.median(np.abs(first_srv[(S < 0).any(1)]))))


before, after = window(range(STEP - 3, STEP)), window(range(STEP, STEP + 3))
xmax = max(before['n_packets'], after['n_packets'])
ymax = max(np.abs(before['pick']).max(), np.abs(after['pick']).max())
ylim = 1500 if ymax <= 1500 else float(np.ceil(ymax / 250) * 250)


def strip(r, name, label):
    s = np.array(r['pick'], float)
    x = np.arange(1, NP + 1)
    fig, ax = plt.subplots(figsize=(6, 2))
    up, dn = s > 0, s < 0
    ax.bar(x[up], s[up], width=0.75, color=BLUE, lw=0)
    ax.bar(x[dn], s[dn], width=0.75, color=ORANGE, lw=0)
    k = r['first_server_index']
    if k:
        ax.bar([k], [s[k - 1]], width=0.75, color=ORANGE, edgecolor=INK, lw=1.6)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(0.4, xmax + 0.6)
    ax.set_ylim(-ylim, ylim)
    ax.set_yticks([-1000, 0, 1000])
    ax.set_yticklabels(['1000', '0', '1000'])
    ax.set_xticks(range(1, xmax + 1, 2 if xmax > 12 else 1))
    ax.set_xlabel('packet')
    ax.set_ylabel('bytes')
    ax.text(0.99, 0.97, 'client → server', transform=ax.transAxes, ha='right', va='top', color=BLUE)
    ax.text(0.99, 0.03, 'server → client', transform=ax.transAxes, ha='right', va='bottom', color=ORANGE)
    ax.text(0.01, 0.97, label, transform=ax.transAxes, ha='left', va='top', color=INK)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    p = f'{ROOT}/talk_assets/media/{name}'
    fig.savefig(p, dpi=300)
    flatten_png(p)
    plt.close(fig)
    print('wrote', p)


strip(before, 'fig_flow_example.png', f'"{APP}", before its step')
strip(after, 'fig_flow_example_after.png', f'"{APP}", after its step')
json.dump(dict(app=APP, step_week=STEP, before=before, after=after, xmax=xmax, ylim=ylim),
          open(f'{ROOT}/talk_assets/data/a3_flow_example.json', 'w'), indent=1)
for k, r in (('before', before), ('after', after)):
    print(k, {x: r[x] for x in ('weeks', 'n_flows', 'pick_id', 'pick_week', 'pick_sni', 'n_packets', 'first_server_index',
                                'first_server_bytes_median_all_flows')}, 'sizes', r['pick'][:r['n_packets']])
