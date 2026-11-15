#!/usr/bin/env python
"""Reviewer items a9 + b2: destination-based weak labels as the operator's label-free alternative after ECH.

Weak label of a flow = the majority application of its destination key in the TRAINING week's labeled flows
(TLS: WEEK-2022-16 train split, the source model's training data; QUIC: 2024-W41 train split). Keys:
  ip   exact DST_IP (TLS only; QUIC IPs are anonymized)
  pfx  TLS /24 (IPv4) or /48 (IPv6); QUIC the dataset's anonymized DST_IP_SUBNET code (p17 hashing, same key)
  asn  DST_ASN
Maps: 'maj' = every key, majority app; 'unamb' (main) = keys with >= 5 training flows and majority share >= 0.9.
A flow is covered if its key is in the map; precision = weak label == SNI label among covered flows.

Stages
  --build      CPU. Maps from the training week + per-week keys of the TLS repair pool (meta_full rows, = dense
               pool of the lab-label study; checked against the p17 /24 codes). QUIC rows = p17 QUIC cache.
               -> results/anatomy/p21_cache/{tls_map16.npz, tls/<w>.npz, quic_map41.npz}
  --analyze    weak-label coverage/precision per week (TLS pool rows and eval rows; QUIC p17 rows, flow-weighted by
               the per-app sampling rate) + the weak-label maintenance runs of scripts/analysis/weak_label_nettrain.py
               (points_weak/) next to static, DANN and MEDIC at matched labels/wk.
               -> results/anatomy/paper/p21_weak_labels.json
RUN: sbatch -J p21b scripts/anatomy/slurm/anat_cpu.slurm scripts/anatomy/p21_weak_labels.py --build
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/anatomy')
sys.path.insert(0, ROOT)
import p17_alt_causes as P17  # noqa: E402  (h64, prefix_codes, srckey; same hashing as p17)

CD = f'{ROOT}/results/anatomy/p21_cache'
OUT = f'{ROOT}/results/anatomy/paper/p21_weak_labels.json'
TLS_DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
QDS = '/home/anatbr/dataset/CESNET-QUICEXT-25'
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
DENSE = f'{ROOT}/results/inference/cesnet_mm_repro_w16_fullemb'
PW = f'{ROOT}/results/critics_repro/lab_labels/points_weak'
PNET = f'{ROOT}/results/critics_repro/lab_labels/points_net'
REF, WEEKS, FQ = 16, list(range(17, 53)), list(range(41, 53))
N = 180
MIN_N, MIN_PUR = 5, 0.9
KEYS = ('ip', 'pfx', 'asn')


def make_map(keys, y, ncls):
    """keys int64 per flow, y class per flow -> sorted unique keys, majority class, n, purity."""
    uk, inv = np.unique(keys, return_inverse=True)
    idx = inv.astype(np.int64) * ncls + y
    cnt = np.bincount(idx, minlength=len(uk) * ncls).reshape(len(uk), ncls)
    n = cnt.sum(1)
    maj = cnt.argmax(1)
    return dict(k=uk, maj=maj.astype(np.int16), n=n, pur=cnt.max(1) / n)


def lookup(m, keys, kind):
    """weak label per flow (-1 = not covered) under map kind 'maj' or 'unamb'."""
    ok = np.ones(len(m['k']), bool) if kind == 'maj' else (m['n'] >= MIN_N) & (m['pur'] >= MIN_PUR)
    ok &= m['k'] != 0                                   # 0 = missing key (h64 of '')
    pos = np.searchsorted(m['k'], keys)
    pos = np.clip(pos, 0, len(m['k']) - 1)
    hit = (m['k'][pos] == keys) & ok[pos]
    return np.where(hit, m['maj'][pos].astype(np.int64), -1)


def weak_tls(w, key='pfx', kind='unamb', _cache={}):
    """Weak labels of the TLS dense-pool rows of week w (meta_full order). Used by weak_label_nettrain.py."""
    if 'map' not in _cache:
        _cache['map'] = dict(np.load(f'{CD}/tls_map16.npz', allow_pickle=True))
    mp = _cache['map']
    m = {f: mp[f'{key}_{f}'] for f in ('k', 'maj', 'n', 'pur')}
    z = np.load(f'{CD}/tls/{w:02d}.npz')
    return lookup(m, z[key], kind)


# ------------------------------------------------------------------ build
def build():
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pandas as pd
    from data_utils.cesnet_labels import load_label_mapping
    from pathlib import Path
    os.makedirs(f'{CD}/tls', exist_ok=True)
    key = P17.srckey()
    lm, ncls = load_label_mapping(Path(TLS_DS))
    assert ncls == N
    if not os.path.exists(f'{CD}/tls_map16.npz'):
        t = pq.read_table(f'{TLS_DS}/WEEK-2022-{REF:02d}/train.parquet', columns=['DST_IP', 'DST_ASN', 'APP']).to_pandas()
        t = t[t['APP'].isin(lm)]
        y = t['APP'].map(lm).to_numpy(np.int64)
        ips = t['DST_IP'].astype(str).to_numpy()
        ks = dict(ip=P17.h64(ips, key), pfx=P17.prefix_codes(ips, key)[0], asn=t['DST_ASN'].to_numpy().astype(np.int64))
        out = {}
        for k, v in ks.items():
            for f, a in make_map(v, y, N).items():
                out[f'{k}_{f}'] = a
        np.savez(f'{CD}/tls_map16.npz', n_train=len(y), **out)
        print(f'[tls map] {len(y)} train flows; keys ' + ', '.join(f'{k} {len(out[k + "_k"])}' for k in KEYS), flush=True)
    for w in [REF] + WEEKS:
        op = f'{CD}/tls/{w:02d}.npz'
        if os.path.exists(op):
            continue
        m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
        ids = m['id']
        tbl = pq.read_table(f'{TLS_DS}/WEEK-2022-{w:02d}/test.parquet', columns=['ID', 'DST_IP'])
        sub = tbl.filter(pa.array(np.isin(tbl['ID'].to_numpy(), ids)))
        sid = sub['ID'].to_numpy()
        o = np.argsort(sid)
        pos = np.searchsorted(sid[o], ids)
        assert (sid[o][pos] == ids).all(), 'ID join failed'
        ips = sub['DST_IP'].to_numpy(zero_copy_only=False)[o[pos]].astype(str)
        pfx = P17.prefix_codes(ips, key)[0]
        p17 = np.load(f'{ROOT}/results/anatomy/p17_cache/tls/{w:02d}.npz')
        assert np.array_equal(p17['pfx'], pfx), f'week {w}: /24 codes differ from p17'
        assert np.array_equal(p17['label'].astype(np.int64), m['label']), f'week {w}: label order'
        np.savez(op, ip=P17.h64(ips, key), pfx=pfx, asn=m['dst_asn'].astype(np.int64), label=m['label'].astype(np.int16))
        print(f'[tls] week {w}: {len(ids)} rows', flush=True)
    if not os.path.exists(f'{CD}/quic_map41.npz'):
        classes = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))['classes']
        c2i = {c: i for i, c in enumerate(classes)}
        f = f'{QDS}/weeks/2024-W41/train.parquet'
        t = pq.read_table(f, columns=['ROWKEY', 'DST_IP_SUBNET', 'DST_ASN']).to_pandas()
        lab = pd.read_parquet(f'{QDS}/labels_v2_bare1/2024-W41.parquet')
        lab = lab[lab.SPLIT == 'train'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
        app = t['ROWKEY'].map(lab)
        y = np.array([c2i.get(a, -1) if isinstance(a, str) else -1 for a in app])
        ok = y >= 0
        ks = dict(pfx=P17.h64(t['DST_IP_SUBNET'].to_numpy()[ok], key),
                  asn=t['DST_ASN'].to_numpy()[ok].astype(np.int64))
        out = {}
        for k, v in ks.items():
            for f_, a in make_map(v, y[ok], len(classes)).items():
                out[f'{k}_{f_}'] = a
        np.savez(f'{CD}/quic_map41.npz', n_train=int(ok.sum()), **out)
        print(f'[quic map] {int(ok.sum())} train flows of {len(t)}', flush=True)


# ------------------------------------------------------------------ analyze
def qual(weak, y, wts=None):
    wts = np.ones(len(y)) if wts is None else wts
    cov = weak >= 0
    c = float(wts[cov].sum() / wts.sum())
    p = float(wts[cov & (weak == y)].sum() / max(wts[cov].sum(), 1e-12))
    apps = np.unique(y)
    # per-app: share of the app's flows that receive its own label (weak recall), mean over apps present
    rec = [float(wts[(y == a) & (weak == a)].sum() / wts[y == a].sum()) for a in apps]
    return dict(coverage=round(c, 4), precision=round(p, 4), correct_share=round(c * p, 4),
                apps_present=int(len(apps)), apps_with_correct_label=int(sum(r > 0 for r in rec)),
                mean_app_weak_recall=round(float(np.mean(rec)), 4))


def tls_quality():
    mp = dict(np.load(f'{CD}/tls_map16.npz'))
    res = dict(n_train=int(mp['n_train']), map_keys={}, per_week={})
    for k in KEYS:
        m = {f: mp[f'{k}_{f}'] for f in ('k', 'maj', 'n', 'pur')}
        un = (m['n'] >= MIN_N) & (m['pur'] >= MIN_PUR)
        res['map_keys'][k] = dict(keys=int(len(m['k'])), unamb_keys=int(un.sum()),
                                  unamb_train_flow_share=round(float(m['n'][un].sum() / m['n'].sum()), 4),
                                  apps_with_unamb_key=int(len(np.unique(m['maj'][un]))))
    for w in [REF] + WEEKS:
        z = np.load(f'{CD}/tls/{w:02d}.npz')
        y = z['label'].astype(np.int64)
        eidx = np.load(f'{DENSE}/WEEK-2022-{w:02d}.npz')['embedding_indices']
        d = {}
        for k in KEYS:
            m = {f: mp[f'{k}_{f}'] for f in ('k', 'maj', 'n', 'pur')}
            for kind in ('maj', 'unamb'):
                wk = lookup(m, z[k], kind)
                d[f'{k}_{kind}'] = qual(wk, y)
                if k == 'pfx' and kind == 'unamb':
                    d['pfx_unamb_evalrows'] = qual(wk[eidx], y[eidx])
        res['per_week'][str(w)] = d
    return res


def quic_quality():
    mp = dict(np.load(f'{CD}/quic_map41.npz'))
    res = dict(n_train=int(mp['n_train']), map_keys={}, per_week={})
    for k in ('pfx', 'asn'):
        m = {f: mp[f'{k}_{f}'] for f in ('k', 'maj', 'n', 'pur')}
        un = (m['n'] >= MIN_N) & (m['pur'] >= MIN_PUR)
        res['map_keys'][k] = dict(keys=int(len(m['k'])), unamb_keys=int(un.sum()),
                                  unamb_train_flow_share=round(float(m['n'][un].sum() / m['n'].sum()), 4),
                                  apps_with_unamb_key=int(len(np.unique(m['maj'][un]))))
    for f in sorted(glob.glob(f'{ROOT}/results/anatomy/p17_cache/quic/*.npz')):
        w = os.path.basename(f)[:-4]
        z = np.load(f)
        y = z['label'].astype(np.int64)
        ok = y >= 0
        kept = np.bincount(y[ok], minlength=len(z['n_app']))
        rate = np.where(kept > 0, z['n_app'] / np.maximum(kept, 1), 0.0)   # rows were capped per app: reweight to flows
        d = {}
        for k in ('pfx', 'asn'):
            m = {f_: mp[f'{k}_{f_}'] for f_ in ('k', 'maj', 'n', 'pur')}
            for kind in ('maj', 'unamb'):
                wk = lookup(m, z[k].astype(np.int64), kind)[ok]
                d[f'{k}_{kind}'] = qual(wk, y[ok], rate[y[ok]])
        res['per_week'][w] = d
    return res


def step_link():
    """Do weak labels break where the model steps? For each TLS step app of the anatomy (a2_taxonomy main/step: step
    week t, pre = 3 weeks before, post = t..t+2), the change post - pre of (a) weak recall = share of the app's pool flows
    that get the app's own label, (b) label precision = share of flows weakly labeled as the app that are the app.
    Placebo: every non-step app present (>= 30 flows) in both windows, same windows (pooled over the step apps' windows)."""
    mp = dict(np.load(f'{CD}/tls_map16.npz'))
    cnt = {}
    for w in [REF] + WEEKS:
        z = np.load(f'{CD}/tls/{w:02d}.npz')
        y = z['label'].astype(np.int64)
        for k in ('ip', 'pfx'):
            m = {f: mp[f'{k}_{f}'] for f in ('k', 'maj', 'n', 'pur')}
            wl = lookup(m, z[k], 'unamb')
            cnt[(k, w)] = np.stack([np.bincount(y, minlength=N), np.bincount(y[wl == y], minlength=N),
                                    np.bincount(wl[wl >= 0], minlength=N)])
    steps = json.load(open(f'{ROOT}/results/anatomy/a2_taxonomy.json'))['main']['step']['apps']
    step_ids = {int(c) for c in steps}
    out = {}
    for k in ('ip', 'pfx'):
        def win(ws):
            return sum(cnt[(k, w)] for w in ws)
        rows, plac = [], []
        for c, a in steps.items():
            c = int(c)
            A, B = win(a['pre_weeks']), win(a['post_weeks'])
            if A[0, c] < 30 or B[0, c] < 30:
                continue
            rec = (A[1, c] / A[0, c], B[1, c] / B[0, c])
            prc = (A[1, c] / A[2, c] if A[2, c] else np.nan, B[1, c] / B[2, c] if B[2, c] else np.nan)
            rows.append(dict(app=a['app'], cls=a['class'], t=a['t'], recall_pre=rec[0], recall_post=rec[1],
                             prec_pre=prc[0], prec_post=prc[1]))
            ok = [o for o in range(N) if o not in step_ids and A[0, o] >= 30 and B[0, o] >= 30]
            plac += [B[1, o] / B[0, o] - A[1, o] / A[0, o] for o in ok]
        dr = np.array([r['recall_post'] - r['recall_pre'] for r in rows])
        cov = np.array([r['recall_pre'] > 0.05 for r in rows])
        srv = np.array([r['cls'] == 'server' for r in rows])
        dp = np.array([r['prec_post'] - r['prec_pre'] for r in rows])
        plac = np.array(plac)
        out[k] = dict(n_step_apps=len(rows), n_covered_pre=int(cov.sum()),
                      recall_drop_gt_0p10_share=round(float((dr[cov] < -0.10).mean()), 4),
                      recall_drop_gt_0p10_share_server=round(float((dr[cov & srv] < -0.10).mean()), 4) if (cov & srv).any() else None,
                      n_server_covered=int((cov & srv).sum()),
                      placebo_recall_drop_gt_0p10_share=round(float((plac < -0.10).mean()), 4), n_placebo=int(len(plac)),
                      median_recall_change=round(float(np.median(dr[cov])), 4),
                      placebo_median_recall_change=round(float(np.median(plac)), 4),
                      prec_drop_gt_0p10_share=round(float((dp[cov & np.isfinite(dp)] < -0.10).mean()), 4),
                      apps=[{kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()} for r in rows])
    return out


def fq_mean(per_week, key):
    return float(np.mean([per_week[str(w)][key] for w in FQ]))


def maintenance():
    """Weak-label maintenance (points_weak) next to static, DANN and MEDIC at matched labels/wk."""
    anc = json.load(open(f'{ROOT}/results/critics_repro/lab_labels/corrected_anchor.json'))
    static, retrain = 0.62462, float(anc['corrected_eval_rows'])
    gap = lambda x: round((x - static) / (retrain - static), 4)   # noqa: E731
    out = dict(anchors=dict(static=static, weekly_retrain=round(retrain, 4), dann_last_epoch=0.646,
                            prior='w16_frozen (frozen week-16 prior, as R1)'), runs={})
    groups = {}
    for f in sorted(glob.glob(f'{PW}/*/w*.json')):
        tag = os.path.basename(os.path.dirname(f))
        d = json.load(open(f))
        groups.setdefault(tag, {})[d['week']] = d
    for tag, wk in sorted(groups.items()):
        base = tag.rsplit('_s', 1)[0]
        if not all(w in wk for w in FQ):
            out['runs'].setdefault(base, {}).setdefault('incomplete', []).append(dict(tag=tag, weeks=sorted(wk)))
            continue
        fq = float(np.mean([wk[w]['f1']['w16_frozen'] for w in FQ]))
        fq_none = float(np.mean([wk[w]['f1']['none'] for w in FQ]))
        lpw = float(np.mean([wk[w]['labels_per_week_mean'] for w in FQ]))
        prec = float(np.mean([wk[w]['bank_weak_precision'] for w in FQ]))
        r = out['runs'].setdefault(base, dict(seeds=[]))
        r['seeds'].append(dict(tag=tag, fq=round(fq, 4), fq_none=round(fq_none, 4), labels_per_week=round(lpw),
                               bank_weak_label_precision=round(prec, 4)))
    for base, r in out['runs'].items():
        if r.get('seeds'):
            v = [s['fq'] for s in r['seeds']]
            r['fq_mean'] = round(float(np.mean(v)), 4)
            r['fq_sd'] = round(float(np.std(v)), 4)
            r['gap_closed'] = gap(r['fq_mean'])
    # MEDIC at matched labels/wk (lab sessions, equal split; same eval rows, prior, method)
    med = {}
    for pat, name in [('ft_ep16__all_equal_K5_S1_I1_L1_client-asn-day_none_shipped_gnone_mp_s', 'ft16_889'),
                      ('ft_ep16__all_equal_K1000_S1_I1_L1_client-asn-day_none_shipped_gnone_mp_s', 'ft16_94k'),
                      ('ft__all_equal_K1000_S4_I1_L1_client-asn-day_none_shipped_gnone_mp_s', 'ft8_196k'),
                      ('scratch__all_equal_K5_S1_I1_L1_client-asn-day_none_shipped_gnone_mp_s', 'scratch_889'),
                      ('scratch__all_equal_K1000_S1_I1_L1_client-asn-day_none_shipped_gnone_mp_s', 'scratch_94k'),
                      ('scratch__all_equal_K1000_S4_I1_L1_client-asn-day_none_shipped_gnone_mp_s', 'scratch_196k')]:
        fs = sorted(glob.glob(f'{PNET}/{pat}[0-9].json'))
        ds = [json.load(open(f)) for f in fs]
        v = [d['fq_by_prior']['w16_frozen'] for d in ds]
        med[name] = dict(fq_mean=round(float(np.mean(v)), 4), n_seeds=len(v), gap_closed=gap(float(np.mean(v))),
                         labels_per_week=round(float(np.mean([d['labels_per_week'] for d in ds]))))
    out['medic_matched'] = med
    return out


def analyze():
    res = dict(rule=dict(map_from='training week train split (TLS WEEK-2022-16; QUIC 2024-W41)',
                         unamb=f'key has >= {MIN_N} training flows and majority share >= {MIN_PUR}',
                         tls_rows='lab-label dense pool (10% sample of each week test split, = MEDIC recording pool)',
                         quic_rows='p17 QUIC cache rows (<= 8000 per app per week), flow-weighted'))
    res['tls'] = tls_quality()
    pw = res['tls']['per_week']
    res['tls']['fq_summary'] = {k: dict(coverage=round(np.mean([pw[str(w)][k]['coverage'] for w in FQ]), 4),
                                        precision=round(np.mean([pw[str(w)][k]['precision'] for w in FQ]), 4))
                                for k in pw['17']}
    res['tls']['week16_holdout'] = pw['16']
    if os.path.exists(f'{CD}/quic_map41.npz'):
        res['quic'] = quic_quality()
        qw = sorted(res['quic']['per_week'])
        last12 = [w for w in qw][-12:]
        res['quic']['fq_weeks'] = last12
        res['quic']['fq_summary'] = {k: dict(coverage=round(np.mean([res['quic']['per_week'][w][k]['coverage'] for w in last12]), 4),
                                             precision=round(np.mean([res['quic']['per_week'][w][k]['precision'] for w in last12]), 4))
                                     for k in res['quic']['per_week'][qw[0]]}
    res['tls']['step_link'] = step_link()
    res['maintenance'] = maintenance()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT + '.tmp', 'w'), indent=1)
    os.replace(OUT + '.tmp', OUT)
    print('->', OUT, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--analyze', action='store_true')
    a = ap.parse_args()
    if a.build:
        build()
    if a.analyze:
        analyze()
