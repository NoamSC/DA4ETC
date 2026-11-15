"""Weekly F1 of two TLS case-study apps on subsets of their flows, for the case figure (fig_cases, Sec. 5 case studies).

firefox-settings: F1 on flows to AS16509 (its training-week server network) vs flows to any other network.
docker-registry: F1 on flows whose first server packet is large (>= 1,000 B, the profile before its step) vs small (< 1,000 B,
the profile after it).
F1 within a subset counts only that subset's rows: TP = app flows predicted as the app, FN = app flows predicted otherwise,
FP = other apps' flows predicted as the app. Rows: the static week-16 model's predictions on the 10% test sample (meta_full),
weeks 16-52, the same rows as every other CESNET-TLS-Year22 case number.

Output: results/anatomy/paper/p20_case_splits.json
"""
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a2_jump_taxonomy as A  # noqa: E402
from anat_common import ROOT, jdump  # noqa: E402

TLS_DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
OUT = f'{ROOT}/results/anatomy/paper/p20_case_splits.json'
WEEKS = range(16, 53)
BIG = 1000          # B; docker-registry's first server packet is ~1,448 B before its step and ~96 B after


def f1(tp, fn, fp):
    return None if tp + fn == 0 else (2 * tp / (2 * tp + fn + fp))


def cell(true, pred):
    tp, fn, fp = int((true & pred).sum()), int((true & ~pred).sum()), int((~true & pred).sum())
    return dict(n_true=tp + fn, tp=tp, fn=fn, fp=fp, F1=f1(tp, fn, fp))


def first_server_size(w, ids):
    """Size of the first server-to-client packet of each row id (0 if none in the first 30 packets)."""
    tbl = pq.read_table(f'{TLS_DS}/WEEK-2022-{w:02d}/test.parquet', columns=['ID', 'PPI_SIZES', 'PPI_DIRECTIONS'])
    pid = tbl['ID'].to_numpy()
    sub = tbl.filter(pa.array(np.isin(pid, ids)))
    sid = sub['ID'].to_numpy()
    order = np.argsort(sid)
    pos = np.searchsorted(sid[order], ids)
    assert (sid[order][pos] == ids).all(), 'ID join failed'
    r = order[pos]
    sz, dr = (A.padded(sub[k], 30)[r] for k in ('PPI_SIZES', 'PPI_DIRECTIONS'))
    srv = dr < 0
    k = np.where(srv.any(1), srv.argmax(1), -1)
    return np.where(k >= 0, sz[np.arange(len(sz)), np.maximum(k, 0)], 0)


def main():
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path(TLS_DS))
    ff, dk = n2i['firefox-settings'], n2i['docker-registry']
    res = dict(rows='static week-16 model, 10% test sample (meta_full), weeks 16-52', big_bytes=BIG, firefox={}, docker={})
    for w in WEEKS:
        m = np.load(f'{ROOT}/results/critics_repro/lab_labels/meta_full/WEEK-2022-{w:02d}.npz')
        z = np.load(f'{ROOT}/{A.STATIC}/WEEK-2022-{w:02d}.npz')
        lab, pred, asn = m['label'], z['pred_labels'], m['dst_asn']
        assert (z['true_labels'] == lab).all()
        t, p = lab == ff, pred == ff
        on = asn == 16509
        res['firefox'][f'2022-W{w:02d}'] = dict(AS16509=cell(t[on], p[on]), other=cell(t[~on], p[~on]))
        t, p = lab == dk, pred == dk
        rows = np.where(t | p)[0]
        big = np.zeros(len(lab), bool)
        if len(rows):
            big[rows] = first_server_size(w, m['id'][rows]) >= BIG
        rel = t | p                                      # only rows that count for this app's F1 need a profile
        res['docker'][f'2022-W{w:02d}'] = dict(large_first_server_packet=cell(t[rel & big], p[rel & big]),
                                               small_first_server_packet=cell(t[rel & ~big], p[rel & ~big]))
        print(w, res['firefox'][f'2022-W{w:02d}']['AS16509']['F1'], res['docker'][f'2022-W{w:02d}']['large_first_server_packet']['F1'],
              flush=True)
    jdump(res, OUT)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
