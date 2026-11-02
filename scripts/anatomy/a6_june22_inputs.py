#!/usr/bin/env python
"""Which inputs changed on 22 June 2022, and do the co-timed drops line up with them?

Part A  pre/post classifier on apps that never drop (week-16 fits, drop <= 0.15), one
        feature group at a time (per app, <= 2000 flows/week from the full test split,
        gradient boosting, 3-fold CV AUC; median over apps):
          ppi_size, ppi_dir, ppi_ipt (log1p), phist_size, phist_ipt, flowstats (8 scalars,
          log1p counts), tcp_flags (16 FLAG_*), endreason (4 FLOW_ENDREASON_*)
        comparisons: 24 vs 26 (straddles 22 June); controls 21 vs 23, 28 vs 30 (no event),
        9 vs 11 (week-10 exporter change). Also 24 vs 26 'length-matched': week-26 flows
        resampled to the app's week-24 PPI_LEN histogram.
Part B  timestamp-resolution check, weeks 20-30 and days 15-29 June: share of PPI_IPT == 0,
        == 1, multiples of 10 ms (positions 2..PPI_LEN); share of DURATION with zero
        microsecond digits; share of PPI_DURATION with zero ms digits.
Part C  the 24 co-timed step apps (changepoint 25/26) and, as control, other step apps that
        lose own recall: (i) per-app pre/post AUC per group (t*-3..t*-1 vs t*..t*+2);
        (ii) group swap through the frozen week-16 model: rebuild model inputs from
        test.parquet for the 10% sample rows (verified against the stored predictions),
        replace one input group of each post flow with that of a random pre flow of the
        same app, re-predict; recovered share = (R_swap - R_post) / (R_pre - R_post).
Outputs: results/anatomy/a6_june22_inputs.{json,md}. Aggregates and per-app only.
"""
import ast
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, NCLS, jdump  # noqa: E402
import a2_jump_taxonomy as A  # noqa: E402

DATASET = Path('/home/anatbr/dataset/CESNET-TLS-Year22_v2')
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
INF = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
CKPT = Path(f'{ROOT}/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/weights/best_model.pth')
CFG = f'{ROOT}/exps/cesnet_mm_repro_w16_nw2/WEEK-2022-16/config.json'
OUT = f'{ROOT}/results/anatomy/a6_june22_inputs'
FLAGS = [f'FLAG_{f}{s}' for f in ('CWR', 'ECE', 'URG', 'ACK', 'PSH', 'RST', 'SYN', 'FIN') for s in ('', '_REV')]
ER = ['FLOW_ENDREASON_IDLE', 'FLOW_ENDREASON_ACTIVE', 'FLOW_ENDREASON_END', 'FLOW_ENDREASON_OTHER']
FS8 = ['BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'DURATION', 'PPI_LEN', 'PPI_DURATION', 'PPI_ROUNDTRIPS']
PH = ['PHIST_SRC_SIZES', 'PHIST_DST_SIZES', 'PHIST_SRC_IPT', 'PHIST_DST_IPT']
COLS = ['ID', 'APP', 'PPI_IPT', 'PPI_DIRECTIONS', 'PPI_SIZES'] + FS8 + PH + FLAGS + ER
GROUPS = ['ppi_size', 'ppi_dir', 'ppi_ipt', 'phist_size', 'phist_ipt', 'flowstats', 'tcp_flags', 'endreason']
NMAX = 2000
RNG = np.random.default_rng(0)


def padded(listarr, n=30):
    arr = listarr.combine_chunks()
    off = arr.offsets.to_numpy()
    val = arr.values.to_numpy()
    out = np.zeros((len(off) - 1, n), np.float64)
    ln = np.minimum(np.diff(off), n)
    for j in range(n):
        m = ln > j
        out[m, j] = val[off[:-1][m] + j]
    return out


def parse_phist(col):
    return np.array([ast.literal_eval(x) for x in col], np.float64)


def raw_block(tbl):
    """pyarrow table -> dict of raw arrays (model-input layout + extras)."""
    d = dict(ID=tbl['ID'].to_numpy(), APP=tbl['APP'].to_numpy(zero_copy_only=False))
    d['ipt'] = padded(tbl['PPI_IPT'])
    d['dir'] = padded(tbl['PPI_DIRECTIONS'])
    d['size'] = padded(tbl['PPI_SIZES'])
    d['fs8'] = np.stack([tbl[c].to_numpy().astype(np.float64) for c in FS8], 1)
    d['phs'] = np.concatenate([parse_phist(tbl[c].to_pylist()) for c in PH[:2]], 1)
    d['phi'] = np.concatenate([parse_phist(tbl[c].to_pylist()) for c in PH[2:]], 1)
    d['flags'] = np.stack([tbl[c].to_numpy().astype(np.float64) for c in FLAGS], 1)
    d['er'] = np.stack([tbl[c].to_numpy().astype(np.float64) for c in ER], 1)
    return d


def group_matrix(d, g, idx):
    if g == 'ppi_size':
        return d['size'][idx]
    if g == 'ppi_dir':
        return d['dir'][idx]
    if g == 'ppi_ipt':
        return np.log1p(d['ipt'][idx])
    if g == 'phist_size':
        return d['phs'][idx]
    if g == 'phist_ipt':
        return d['phi'][idx]
    if g == 'flowstats':
        x = d['fs8'][idx].copy()
        x[:, [0, 1, 2, 3]] = np.log1p(x[:, [0, 1, 2, 3]])
        return x
    if g == 'tcp_flags':
        return d['flags'][idx]
    if g == 'endreason':
        return d['er'][idx]
    raise KeyError(g)


def auc(Xa, Xb):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    n = min(len(Xa), len(Xb))
    if n < 50:
        return None
    X = np.concatenate([Xa[:n], Xb[:n]])
    if np.all(X.std(0) == 0):
        return 0.5
    y = np.r_[np.zeros(n), np.ones(n)]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=0),
                          X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0), method='predict_proba')[:, 1]
    return float(roc_auc_score(y, p))


def load_week_full(w, apps, n2i, nmax=NMAX):
    """<= nmax random flows per app from the full test split."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    tbl = pq.read_table(DATASET / f'WEEK-2022-{w:02d}' / 'test.parquet', columns=COLS)
    app = tbl['APP'].to_numpy(zero_copy_only=False)
    keep = []
    for c in apps:
        ix = np.where(app == A_NAMES[c])[0]
        if len(ix) > nmax:
            ix = RNG.choice(ix, nmax, replace=False)
        keep.append(ix)
    keep = np.sort(np.concatenate(keep))
    sub = tbl.take(pa.array(keep))
    d = raw_block(sub)
    d['cls'] = np.array([n2i[a] for a in d['APP']])
    return d


def part_a(stable, n2i):
    comps = [(24, 26), (21, 23), (28, 30), (9, 11)]
    cache = {w: load_week_full(w, stable, n2i) for w in sorted({w for c in comps for w in c})}
    print('part A loaded', flush=True)
    res = {}
    for a, b in comps:
        da, db = cache[a], cache[b]
        per = {g: [] for g in GROUPS}
        per_lm = {g: [] for g in GROUPS}
        for c in stable:
            ia = np.where(da['cls'] == c)[0]
            ib = np.where(db['cls'] == c)[0]
            if len(ia) < 200 or len(ib) < 200:
                continue
            ia, ib = RNG.permutation(ia), RNG.permutation(ib)
            for g in GROUPS:
                per[g].append(auc(group_matrix(da, g, ia), group_matrix(db, g, ib)))
            if (a, b) == (24, 26):
                # length-matched: resample week-26 flows to week-24 PPI_LEN histogram
                la = da['fs8'][ia, 5].astype(int)
                lb = db['fs8'][ib, 5].astype(int)
                ha = np.bincount(la, minlength=31)[:31] / len(la)
                hb = np.bincount(lb, minlength=31)[:31] / len(lb)
                wts = np.where(hb[lb] > 0, ha[lb] / np.maximum(hb[lb], 1e-12), 0)
                if wts.sum() > 0:
                    jb = RNG.choice(ib, size=len(ib), replace=True, p=wts / wts.sum())
                    for g in GROUPS:
                        per_lm[g].append(auc(group_matrix(da, g, ia), group_matrix(db, g, jb)))
        key = f'{a}vs{b}'
        res[key] = {g: summ([x for x in per[g] if x is not None]) for g in GROUPS}
        if (a, b) == (24, 26):
            res['24vs26_length_matched'] = {g: summ([x for x in per_lm[g] if x is not None]) for g in GROUPS}
        print(key, {g: res[key][g]['median'] for g in GROUPS}, flush=True)
    return res


def summ(v):
    v = np.array(v, float)
    if not len(v):
        return dict(n=0, median=None, share_ge_0p6=None, share_ge_0p7=None)
    return dict(n=int(len(v)), median=float(np.median(v)), share_ge_0p6=float((v >= 0.6).mean()),
                share_ge_0p7=float((v >= 0.7).mean()))


def part_b(stable):
    import pyarrow.parquet as pq
    rows = []
    for w in range(20, 31):
        tbl = pq.read_table(DATASET / f'WEEK-2022-{w:02d}' / 'test.parquet',
                            columns=['APP', 'TIME_FIRST', 'PPI_IPT', 'PPI_LEN', 'DURATION', 'PPI_DURATION'])
        ipt = padded(tbl['PPI_IPT'])
        ln = tbl['PPI_LEN'].to_numpy()
        pos = np.arange(30)[None, :]
        m = (pos >= 1) & (pos < ln[:, None])
        v = ipt[m]
        dur = tbl['DURATION'].to_numpy()
        pdur = tbl['PPI_DURATION'].to_numpy()
        day = np.array([s[:10] for s in tbl['TIME_FIRST'].to_pylist()])
        app = tbl['APP'].to_numpy(zero_copy_only=False)
        st = np.isin(app, [A_NAMES[c] for c in stable])
        def stats(sel_rows):
            mm = m & sel_rows[:, None]
            vv = ipt[mm]
            us = np.round(dur[sel_rows] * 1e6).astype(np.int64)
            ms = np.round(pdur[sel_rows] * 1e3).astype(np.int64)
            return dict(n_ipt=int(len(vv)), ipt_zero=float((vv == 0).mean()), ipt_one=float((vv == 1).mean()),
                        ipt_mult10=float(((vv > 0) & (vv % 10 == 0)).mean()),
                        dur_us_zero=float((us % 1000 == 0).mean()), pdur_ms_zero=float((ms % 1000 == 0).mean()))
        r = dict(week=w, all=stats(np.ones(len(ln), bool)), stable=stats(st))
        days = sorted(set(day))
        r['days'] = {d: stats(day == d) for d in days if '2022-06-15' <= d <= '2022-06-29'}
        rows.append(r)
        print('B week', w, r['all'], flush=True)
    return rows


# ---------------------------------------------------------------- part C
def norm_inputs(d, idx, stats):
    """Raw arrays -> normalized model inputs, replicating the clip+mask loader recipe."""
    import torch
    p = np.stack([d['ipt'][idx], d['dir'][idx], d['size'][idx]], 1)            # (n,3,30)
    fs = np.concatenate([d['fs8'][idx], d['phs'][idx], d['phi'][idx], d['er'][idx]], 1)  # (n,44)
    p = torch.tensor(p, dtype=torch.float32)
    fs = torch.tensor(fs, dtype=torch.float32)
    pad = p[:, 1, :] == 0
    lo = torch.tensor(stats['ppi_clip_lo'], dtype=torch.float32).view(1, 3, 1)
    hi = torch.tensor(stats['ppi_clip_hi'], dtype=torch.float32).view(1, 3, 1)
    mu = torch.tensor(stats['ppi_mean'], dtype=torch.float32).reshape(1, 3, -1)
    sd = torch.tensor(stats['ppi_std'], dtype=torch.float32).reshape(1, 3, -1)
    p = torch.minimum(torch.maximum(p, lo), hi)
    p = (p - mu) / (sd + 1e-8)
    p = p.masked_fill(pad[:, None, :].expand_as(p), 0.0)
    flo = torch.tensor(stats['flowstats_clip_lo'], dtype=torch.float32)
    fhi = torch.tensor(stats['flowstats_clip_hi'], dtype=torch.float32)
    fmu = torch.tensor(stats['flowstats_mean'], dtype=torch.float32)
    fsd = torch.tensor(stats['flowstats_std'], dtype=torch.float32)
    fs = (torch.minimum(torch.maximum(fs, flo), fhi) - fmu) / (fsd + 1e-8)
    return p, fs


def predict(model, d, idx, stats, bs=4096):
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            p, f = norm_inputs(d, idx[s:s + bs], stats)
            out.append(model((p, f))['class_preds'].argmax(1).numpy())
    return np.concatenate(out) if out else np.zeros(0, int)


SWAP = {'ppi_ipt': ['ipt'], 'ppi_dir': ['dir'], 'ppi_size': ['size'], 'flowstats': ['fs8'],
        'phist_size': ['phs'], 'phist_ipt': ['phi'], 'endreason': ['er'],
        'all_inputs': ['ipt', 'dir', 'size', 'fs8', 'phs', 'phi', 'er']}


def load_sample_rows(w, want):
    """Rows of the 10% inference sample for classes `want`: raw arrays + stored preds."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
    sel = np.where(np.isin(m['label'], list(want)))[0]
    ids = m['id'][sel]
    tbl = pq.read_table(DATASET / f'WEEK-2022-{w:02d}' / 'test.parquet', columns=COLS)
    pid = tbl['ID'].to_numpy()
    order = np.argsort(pid)
    pos = order[np.searchsorted(pid[order], ids)]
    assert (pid[pos] == ids).all()
    d = raw_block(tbl.take(pa.array(pos)))
    d['cls'] = m['label'][sel]
    d['stored_pred'] = np.load(f'{INF}/WEEK-2022-{w:02d}.npz')['pred_labels'][sel]
    return d


def concat(ds):
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def part_c(fits, names):
    import torch
    sys.path.insert(0, f'{ROOT}/scripts/analysis')
    from temporal_generalization import load_model_from_checkpoint
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    model = load_model_from_checkpoint(CKPT, CFG, NCLS, device='cpu')
    stats = np.load(DATASET / 'normalization_stats_clipmask.npz', allow_pickle=True)
    step = {c: r for c, r in fits.items() if r['drop'] > 0.15 and r['step_wins']}
    need = {}
    for c, r in step.items():
        t = r['step_week']
        for w in range(max(16, t - 3), min(52, t + 2) + 1):
            need.setdefault(w, set()).add(c)
    rows = {}
    verify = []
    data = {}
    for w in sorted(need):
        d = load_sample_rows(w, need[w])
        d['pred'] = predict(model, d, np.arange(len(d['cls'])), stats)
        verify.append((int((d['pred'] == d['stored_pred']).sum()), int(len(d['pred']))))
        data[w] = d
        print('C week', w, 'rows', len(d['cls']), 'agree', verify[-1][0] / max(verify[-1][1], 1), flush=True)
    agree = sum(a for a, _ in verify) / sum(n for _, n in verify)
    for c, r in step.items():
        t = r['step_week']
        pre = [data[w] for w in range(max(16, t - 3), t) if w in data]
        post = [data[w] for w in range(t, min(52, t + 2) + 1) if w in data]
        if not pre or not post:
            continue
        P = concat([{k: v[d['cls'] == c] for k, v in d.items()} for d in pre])
        Q = concat([{k: v[d['cls'] == c] for k, v in d.items()} for d in post])
        if len(P['cls']) < 100 or len(Q['cls']) < 100:
            continue
        Rpre, Rpost = (P['pred'] == c).mean(), (Q['pred'] == c).mean()
        rec = dict(app=names[c], t=t, cluster=t in (25, 26), R_pre=float(Rpre), R_post=float(Rpost), auc={}, swap={})
        ia, ib = RNG.permutation(len(P['cls']))[:NMAX], RNG.permutation(len(Q['cls']))[:NMAX]
        for g in GROUPS:
            rec['auc'][g] = auc(group_matrix(P, g, ia), group_matrix(Q, g, ib))
        if Rpre - Rpost >= 0.05:
            donor = RNG.integers(0, len(P['cls']), len(Q['cls']))
            for g, keys in SWAP.items():
                S = {k: v.copy() for k, v in Q.items()}
                for k in keys:
                    S[k] = P[k][donor]
                Rs = (predict(model, S, np.arange(len(S['cls'])), stats) == c).mean()
                rec['swap'][g] = dict(R_swap=float(Rs), recovered=float((Rs - Rpost) / (Rpre - Rpost)))
        rows[names[c]] = rec
    return dict(pred_agreement_with_stored=agree, apps=rows)


SWAP2 = {'ppi_block': ['ipt', 'dir', 'size'], 'flowstats_block': ['fs8', 'phs', 'phi', 'er'],
         'phist_size': ['phs'], 'phist_both': ['phs', 'phi'], 'fs8': ['fs8'],
         'all_inputs': ['ipt', 'dir', 'size', 'fs8', 'phs', 'phi', 'er']}


def part_d(fits, names):
    """Coherent block swaps (whole model branches) with a null-swap calibration and an
    inject direction. For each step app with own-recall loss >= 0.05:
      restore  : post flows get block B from random PRE flows  -> recovered share
      inject   : pre flows get block B from random POST flows  -> share of loss reproduced
      null     : pre flows get block B from OTHER random pre flows -> incoherence cost
                 (recall change, in units of the app's loss)"""
    import torch
    sys.path.insert(0, f'{ROOT}/scripts/analysis')
    from temporal_generalization import load_model_from_checkpoint
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    model = load_model_from_checkpoint(CKPT, CFG, NCLS, device='cpu')
    stats = np.load(DATASET / 'normalization_stats_clipmask.npz', allow_pickle=True)
    step = {c: r for c, r in fits.items() if r['drop'] > 0.15 and r['step_wins']}
    need = {}
    for c, r in step.items():
        t = r['step_week']
        for w in range(max(16, t - 3), min(52, t + 2) + 1):
            need.setdefault(w, set()).add(c)
    data = {}
    cdir = f'{ROOT}/results/anatomy/cache/a6d'
    os.makedirs(cdir, exist_ok=True)
    for w in sorted(need):
        cp = f'{cdir}/W{w:02d}.npz'
        if os.path.exists(cp):
            data[w] = dict(np.load(cp, allow_pickle=True))
        else:
            d = load_sample_rows(w, need[w])
            d['pred'] = predict(model, d, np.arange(len(d['cls'])), stats)
            np.savez(cp, **d)
            data[w] = d
        print('D week', w, flush=True)
    part_path = OUT + '_D_partial.json'
    rows = json.load(open(part_path)) if os.path.exists(part_path) else {}
    for c, r in step.items():
        if names[c] in rows:
            continue
        t = r['step_week']
        pre = [data[w] for w in range(max(16, t - 3), t) if w in data]
        post = [data[w] for w in range(t, min(52, t + 2) + 1) if w in data]
        if not pre or not post:
            continue
        P = concat([{k: v[d['cls'] == c] for k, v in d.items()} for d in pre])
        Q = concat([{k: v[d['cls'] == c] for k, v in d.items()} for d in post])
        if len(P['cls']) < 100 or len(Q['cls']) < 100:
            continue
        Rpre, Rpost = (P['pred'] == c).mean(), (Q['pred'] == c).mean()
        L = Rpre - Rpost
        if L < 0.05:
            continue
        rec = dict(app=names[c], t=t, cluster=t in (25, 26), R_pre=float(Rpre), R_post=float(Rpost), blocks={})
        dq = RNG.integers(0, len(P['cls']), len(Q['cls']))
        dp = RNG.integers(0, len(Q['cls']), len(P['cls']))
        dn = RNG.permutation(len(P['cls']))
        for g, keys in SWAP2.items():
            S, I, N = ({k: v.copy() for k, v in X.items()} for X in (Q, P, P))
            for k in keys:
                S[k] = P[k][dq]
                I[k] = Q[k][dp]
                N[k] = P[k][dn]
            Rs = (predict(model, S, np.arange(len(S['cls'])), stats) == c).mean()
            Ri = (predict(model, I, np.arange(len(I['cls'])), stats) == c).mean()
            Rn = (predict(model, N, np.arange(len(N['cls'])), stats) == c).mean()
            rec['blocks'][g] = dict(restore=float((Rs - Rpost) / L), inject=float((Rpre - Ri) / L),
                                    null_cost=float((Rpre - Rn) / L))
        rows[names[c]] = rec
        jdump(rows, part_path)
        print('D app', names[c], flush=True)
    return dict(apps=rows)


A_NAMES = {}


def main():
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(DATASET)
    A_NAMES.update({v: k for k, v in n2i.items()})
    _, fits = A.static_fits()
    stable = sorted(c for c, r in fits.items() if r['drop'] <= 0.15)
    res = dict(n_stable_apps=len(stable))
    part = sys.argv[1] if len(sys.argv) > 1 else 'abc'
    if 'a' in part:
        res['A'] = part_a(stable, n2i)
        jdump(res, OUT + '_A.json')
    if 'b' in part:
        res['B'] = part_b(stable)
        jdump(res, OUT + '_B.json')
    if 'c' in part:
        res['C'] = part_c(fits, A_NAMES)
        jdump(res, OUT + '_C.json')
    if 'd' in part:
        res['D'] = part_d(fits, A_NAMES)
        jdump(res, OUT + '_D.json')
    print('done', part)


if __name__ == '__main__':
    main()
