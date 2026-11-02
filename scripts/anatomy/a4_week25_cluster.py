#!/usr/bin/env python
"""Check 3a: is the weeks 25-26 changepoint cluster a dataset-level event?

Positive control: the documented week-10 exporter change (ipfixprobe skips
retransmitted packets) must light up every test below at boundary 9->10.

Model-independent (all of WEEK-2022-00..52 test.parquet, aggregates only):
  G1 per-week volume: test rows, stats-week total-saved, #days, #distinct source
     IPs (count only).
  G2 per-week packet-length profile: PPI_LEN histogram, mean PPI_LEN, share of
     PPI_LEN==30, mean PACKETS / PACKETS_REV / PPI_ROUNDTRIPS; TVD of the PPI_LEN
     histogram between consecutive weeks.
  G3 per-app weekly medians (PPI_LEN, PACKETS, PACKETS_REV, log BYTES_REV,
     DURATION): app shift z at each boundary = |d| / app's median |d| over all
     boundaries; share of apps with z > 3 on >= 2 of 5 features, per group.
  G4 per-app JA3 / DST_ASN novelty: share of the app's week-w flows whose value
     held < 0.5% of that app's flows in weeks w-3..w-1; share of apps with
     novelty >= 0.2; global JA3 novelty (all flows).
Model-based (frozen static, aggregates):
  M1 week-16 source, weeks 17-52: per-app mean max-softmax and median embedding;
     shift z per boundary as in G3.
  M2 week-1 source, weeks 2-30 (control around week 10): same.
Groups (week-16 step fits, canonical e4): cluster = step apps with changepoint at
25 or 26; other step apps; no-step apps (eligible, no step).
Cluster apps: A2 classes, same-client recall drop, and shared emergent JA3/ASN
codes across cluster apps (A2 cache).
Outputs: results/anatomy/a4_week25_cluster.{json,md}; cache results/anatomy/cache/a4_*.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, NCLS, jdump, load_counts, f1_from_counts, fit_all  # noqa: E402
import a2_jump_taxonomy as A  # noqa: E402

DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
OUT = f'{ROOT}/results/anatomy/a4_week25_cluster'
CDIR = f'{ROOT}/results/anatomy/cache'
FEATS = ['PPI_LEN', 'PACKETS', 'PACKETS_REV', 'BYTES_REV', 'DURATION']
NOV_FLOOR = 0.005
Z_FLAG = 3.0
MIN_N_RAW = 100
MIN_N_MODEL = 30
FOCUS = [(9, 10), (10, 11), (24, 25), (25, 26), (26, 27)]


# ----------------------------------------------------------------- raw scan
def raw_week(w, n2i):
    cp = f'{CDIR}/a4_raw_W{w:02d}.npz'
    if os.path.exists(cp):
        return dict(np.load(cp, allow_pickle=True))
    import pyarrow.parquet as pq
    d = f'{DATASET}/WEEK-2022-{w:02d}'
    cols = ['APP', 'SRC_IP', 'TLS_JA3', 'DST_ASN'] + FEATS + ['PPI_ROUNDTRIPS']
    df = pq.read_table(f'{d}/test.parquet', columns=cols).to_pandas()
    df = df[df['APP'].isin(n2i)]
    df['cls'] = df['APP'].map(n2i).astype(int)
    st = json.load(open(f'{d}/stats-week.json'))
    ndays = sum(1 for x in os.listdir(d) if x[:4] == '2022' and os.path.isdir(f'{d}/{x}'))
    hist = np.bincount(df['PPI_LEN'].clip(0, 30).to_numpy(), minlength=31)[:31]
    df['BYTES_REV'] = np.log1p(df['BYTES_REV'].astype(float))
    g = df.groupby('cls')
    med = np.full((NCLS, len(FEATS)), np.nan)
    m = g[FEATS].median()
    med[m.index.to_numpy()] = m.to_numpy()
    n = np.bincount(df['cls'].to_numpy(), minlength=NCLS)[:NCLS]
    # per-app value distributions for novelty (stored as (cls, code, count))
    ja3c = df['TLS_JA3'].fillna('').map(lambda s: int(s[:15], 16) if s else -1).to_numpy()
    out = dict(week=w, n_rows=len(df), total_saved=st['global']['total-saved'], ndays=ndays,
               n_src=df['SRC_IP'].nunique(), ppi_hist=hist,
               mean_ppi_len=df['PPI_LEN'].mean(), share_len30=(df['PPI_LEN'] == 30).mean(),
               mean_packets=df['PACKETS'].mean(), mean_packets_rev=df['PACKETS_REV'].mean(),
               mean_roundtrips=df['PPI_ROUNDTRIPS'].mean(), med=med, n=n)
    for key, vals in (('ja3', ja3c), ('asn', df['DST_ASN'].to_numpy())):
        t = pd.DataFrame({'c': df['cls'].to_numpy(), 'v': vals}).value_counts().reset_index()
        out[f'{key}_tab'] = t.to_numpy().astype(np.int64)     # columns c, v, count
    np.savez(cp, **out)
    return out


def app_shift_z(series, present, weeks):
    """series: (W, C, F) values; present (W, C). Returns z (W-1, C, F) for
    consecutive-week boundaries (nan where either side missing)."""
    d = np.abs(np.diff(series, axis=0))
    ok = present[1:] & present[:-1]
    d[~ok] = np.nan
    if d.ndim == 2:
        d = d[..., None]
    scale = np.nanmedian(d, axis=0, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        z = d / np.where(scale > 0, scale, np.nan)
    return z


def novelty(tabs, weeks, key):
    """per app-week novelty share and global novelty share."""
    W = len(weeks)
    nov = np.full((W, NCLS), np.nan)
    gnov = np.full(W, np.nan)
    dist = []
    for t in tabs:
        dd = {}
        for c, v, k in t:
            dd.setdefault(int(c), {})[int(v)] = int(k)
        dist.append(dd)
    for i in range(3, W):
        tot_new = tot = 0
        gprev = {}
        for j in range(i - 3, i):
            for c, vv in dist[j].items():
                for v, k in vv.items():
                    gprev[v] = gprev.get(v, 0) + k
        gsum = sum(gprev.values())
        for c, vv in dist[i].items():
            prev = {}
            for j in range(i - 3, i):
                for v, k in dist[j].get(c, {}).items():
                    prev[v] = prev.get(v, 0) + k
            ps = sum(prev.values())
            n = sum(vv.values())
            if ps >= MIN_N_RAW and n >= MIN_N_RAW:
                new = sum(k for v, k in vv.items() if prev.get(v, 0) / ps < NOV_FLOOR)
                nov[i, c] = new / n
            tot += n
            tot_new += sum(k for v, k in vv.items() if gprev.get(v, 0) / max(gsum, 1) < 1e-4)
        gnov[i] = tot_new / max(tot, 1)
    return nov, gnov


# --------------------------------------------------------------- model scan
def model_week(d, w, tag):
    cp = f'{CDIR}/a4_model_{tag}_W{w:02d}.npz'
    if os.path.exists(cp):
        return dict(np.load(cp))
    z = np.load(f'{ROOT}/{d}/WEEK-2022-{w:02d}.npz')
    t = z['true_labels']
    conf = z['softmax'].max(1)
    n = np.bincount(t, minlength=NCLS)[:NCLS]
    mconf = np.bincount(t, weights=conf, minlength=NCLS)[:NCLS] / np.maximum(n, 1)
    emb, ei = z['embeddings'], z['embedding_indices']
    te = t[ei]
    med = np.full((NCLS, emb.shape[1]), np.nan, np.float32)
    ne = np.bincount(te, minlength=NCLS)[:NCLS]
    for c in np.where(ne >= MIN_N_MODEL)[0]:
        med[c] = np.median(emb[te == c], axis=0)
    out = dict(n=n, mconf=mconf, med=med, ne=ne)
    np.savez(cp, **out)
    return out


def model_scan(d, weeks, tag):
    rows = [model_week(d, w, tag) for w in weeks]
    conf = np.stack([r['mconf'] for r in rows])
    n = np.stack([r['n'] for r in rows])
    med = np.stack([r['med'] for r in rows])
    ne = np.stack([r['ne'] for r in rows])
    zc = app_shift_z(conf, n >= MIN_N_MODEL, weeks)[..., 0]
    de = np.linalg.norm(np.diff(med, axis=0), axis=2)
    ok = (ne[1:] >= MIN_N_MODEL) & (ne[:-1] >= MIN_N_MODEL)
    de[~ok] = np.nan
    sc = np.nanmedian(de, axis=0, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        ze = de / np.where(sc > 0, sc, np.nan)
    return zc, ze


def frac_flag(z, mask_cls, thr=Z_FLAG):
    """z (B, C) -> per boundary: share of eligible apps in mask with z > thr."""
    out = []
    for b in range(z.shape[0]):
        v = z[b, mask_cls]
        v = v[np.isfinite(v)]
        out.append((float((v > thr).mean()) if len(v) else np.nan, int(len(v))))
    return out


def main():
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path(DATASET))
    names = {v: k for k, v in n2i.items()}
    # groups from week-16 fits
    cnt, fits = A.static_fits()
    step = {c for c, r in fits.items() if r['drop'] > 0.15 and r['step_wins']}
    cluster = {c for c in step if fits[c]['step_week'] in (25, 26)}
    other_step = step - cluster
    nostep = set(fits) - step
    G = dict(cluster=cluster, other_step=other_step, no_step=nostep)
    gmask = {k: np.isin(np.arange(NCLS), sorted(v)) for k, v in G.items()}
    res = dict(groups={k: len(v) for k, v in G.items()},
               cluster_apps=sorted(names[c] for c in cluster))
    print('groups', res['groups'], flush=True)

    # ---- raw scan, all weeks
    weeks = list(range(0, 53))
    R = [raw_week(w, n2i) for w in weeks]
    print('raw scan done', flush=True)
    res['weekly'] = [dict(week=int(r['week']), n_rows=int(r['n_rows']), total_saved=int(r['total_saved']),
                          ndays=int(r['ndays']), n_src=int(r['n_src']),
                          mean_ppi_len=float(r['mean_ppi_len']), share_len30=float(r['share_len30']),
                          mean_packets=float(r['mean_packets']), mean_packets_rev=float(r['mean_packets_rev']),
                          mean_roundtrips=float(r['mean_roundtrips'])) for r in R]
    H = np.stack([r['ppi_hist'] / r['ppi_hist'].sum() for r in R])
    tvd_ppi = 0.5 * np.abs(np.diff(H, axis=0)).sum(1)
    med = np.stack([r['med'] for r in R])
    n = np.stack([r['n'] for r in R])
    zr = app_shift_z(med, n >= MIN_N_RAW, weeks)              # (B, C, F)
    nflag = (zr > Z_FLAG).sum(2).astype(float)
    nflag[np.isnan(zr).all(2)] = np.nan
    zr2 = np.where(np.isnan(nflag), np.nan, (nflag >= 2) * 10.0)   # >=2 of 5 features
    nja3, gja3 = novelty([r['ja3_tab'] for r in R], weeks, 'ja3')
    nasn, _ = novelty([r['asn_tab'] for r in R], weeks, 'asn')
    bounds = [(weeks[i], weeks[i + 1]) for i in range(len(weeks) - 1)]
    rawb = []
    for i, (a, b) in enumerate(bounds):
        row = dict(boundary=f'{a}->{b}', tvd_ppi_len=float(tvd_ppi[i]),
                   global_ja3_novelty=float(gja3[i + 1]) if np.isfinite(gja3[i + 1]) else None)
        for g, m in gmask.items():
            v = zr2[i, m]
            v = v[np.isfinite(v)]
            row[f'raw_shift_{g}'] = float((v > Z_FLAG).mean()) if len(v) else None
            for key, arr in (('ja3', nja3), ('asn', nasn)):
                x = arr[i + 1, m]
                x = x[np.isfinite(x)]
                row[f'{key}_novel_{g}'] = float((x >= 0.2).mean()) if len(x) else None
        rawb.append(row)
    res['raw_boundaries'] = rawb

    # ---- model scans
    w16 = list(range(17, 53))
    zc16, ze16 = model_scan('results/inference/cesnet_mm_repro_w16_vanilla', w16, 'w16')
    w1 = [w for w in range(2, 31) if os.path.exists(f'{ROOT}/results/inference_repro/week_1_vanilla/WEEK-2022-{w:02d}.npz')]
    zc1, ze1 = model_scan('results/inference_repro/week_1_vanilla', w1, 'w1')
    print('model scans done', flush=True)
    mod = {}
    for tag, wk, zc, ze in (('w16', w16, zc16, ze16), ('w1', w1, zc1, ze1)):
        rows = []
        for i in range(len(wk) - 1):
            row = dict(boundary=f'{wk[i]}->{wk[i + 1]}')
            for g, m in gmask.items():
                for k, z in (('conf', zc), ('emb', ze)):
                    v = z[i, m]
                    v = v[np.isfinite(v)]
                    row[f'{k}_{g}'] = float((v > Z_FLAG).mean()) if len(v) else None
            allm = np.ones(NCLS, bool)
            for k, z in (('conf', zc), ('emb', ze)):
                v = z[i, allm]
                v = v[np.isfinite(v)]
                row[f'{k}_all'] = float((v > Z_FLAG).mean()) if len(v) else None
            rows.append(row)
        mod[tag] = rows
    res['model_boundaries'] = mod

    # ---- cluster apps: taxonomy + shared emergent values
    tax = json.load(open(f'{ROOT}/results/anatomy/a2_taxonomy.json'))['main']
    cl = {}
    for s in ('step',):
        for c, m in tax[s]['apps'].items():
            if int(c) in cluster:
                cl[m['app']] = dict(t=m['t'], cls=m['class'], same_client_drop=m.get('U_srcpaired_drop'),
                                    tvd_ja3=m.get('tvd_ja3'), tvd_asn=m.get('tvd_asn'),
                                    prec_share=m.get('prec_share'))
    for c in cluster:
        if names[c] not in cl:
            cl[names[c]] = dict(t=fits[c]['step_week'], cls='not in A2 main set (step-size gate)')
    res['cluster_taxonomy'] = cl
    cache = A.load_cache()
    em = {}
    for c in cluster:
        t = fits[c]['step_week']
        P = A.pooled_window(cache, c, [t - 3, t - 2, t - 1])
        Q = A.pooled_window(cache, c, [t, t + 1, t + 2])
        if P is None or Q is None or len(P['label']) < 100 or len(Q['label']) < 100:
            continue
        eJ = A.emergent(P['ja3'], Q['ja3'], 3.0, 0.002)
        eA = A.emergent(P['asn'], Q['asn'], 3.0, 0.002)
        # keep emergent values carrying >= 10% of the app's post flows
        em[c] = dict(ja3={v for v in eJ if (Q['ja3'] == v).mean() >= 0.10},
                     asn={v for v in eA if (Q['asn'] == v).mean() >= 0.10})
    share = {}
    for key in ('ja3', 'asn'):
        cntr = {}
        for c, e in em.items():
            for v in e[key]:
                cntr[v] = cntr.get(v, 0) + 1
        share[key] = dict(n_apps_with_emergent=sum(1 for e in em.values() if e[key]),
                          n_apps_checked=len(em),
                          max_apps_sharing_one_value=max(cntr.values()) if cntr else 0,
                          n_values_shared_by_2plus=sum(1 for k in cntr.values() if k >= 2))
    res['cluster_shared_emergent'] = share
    jdump(res, OUT + '.json')
    write_md(res)
    print('wrote', OUT + '.json')


def write_md(res):
    def f(x, p=2):
        return '–' if x is None else f'{x:.{p}f}'
    L = ['# Check 3a: weeks 25-26 changepoint cluster (auto-generated)', '',
         f"groups (week-16 fits): {res['groups']}", '', f"cluster apps: {', '.join(res['cluster_apps'])}", '',
         '## Raw (model-independent) scan, focus boundaries vs median of all boundaries', '']
    rb = res['raw_boundaries']
    keys = ['tvd_ppi_len', 'global_ja3_novelty', 'raw_shift_no_step', 'raw_shift_cluster', 'raw_shift_other_step',
            'ja3_novel_no_step', 'ja3_novel_cluster', 'asn_novel_no_step', 'asn_novel_cluster']
    L += ['| boundary | ' + ' | '.join(keys) + ' |', '|---|' + '---|' * len(keys)]
    focus = {f'{a}->{b}' for a, b in FOCUS}
    for r in rb:
        if r['boundary'] in focus:
            L.append(f"| {r['boundary']} | " + ' | '.join(f(r[k], 3) for k in keys) + ' |')
    meds = {k: np.nanmedian([r[k] for r in rb if r[k] is not None and r['boundary'] not in focus]) for k in keys}
    L.append('| median, other boundaries | ' + ' | '.join(f(meds[k], 3) for k in keys) + ' |')
    L += ['', '## Model scans (share of apps with z > 3)', '']
    for tag, rows in res['model_boundaries'].items():
        ks = [k for k in rows[0] if k != 'boundary']
        L += [f'### {tag}', '', '| boundary | ' + ' | '.join(ks) + ' |', '|---|' + '---|' * len(ks)]
        for r in rows:
            if r['boundary'] in focus:
                L.append(f"| {r['boundary']} | " + ' | '.join(f(r[k], 3) for k in ks) + ' |')
        mm = {k: np.nanmedian([r[k] for r in rows if r[k] is not None and r['boundary'] not in focus]) for k in ks}
        L.append('| median, other boundaries | ' + ' | '.join(f(mm[k], 3) for k in ks) + ' |')
        L.append('')
    L += ['## Weekly volume / packet profile (weeks 20-30 and 8-12)', '',
          '| week | test rows | total saved | days | distinct src IPs | mean PPI_LEN | share PPI_LEN=30 | mean packets | mean roundtrips |',
          '|---|---|---|---|---|---|---|---|---|']
    for r in res['weekly']:
        if 8 <= r['week'] <= 12 or 20 <= r['week'] <= 30:
            L.append(f"| {r['week']} | {r['n_rows']} | {r['total_saved']} | {r['ndays']} | {r['n_src']} | "
                     f"{f(r['mean_ppi_len'])} | {f(r['share_len30'], 3)} | {f(r['mean_packets'])} | {f(r['mean_roundtrips'])} |")
    L += ['', '## Cluster apps: taxonomy (A2 main, pre-registered names)', '', '| app | t* | class | same-client drop | TVD ja3 | TVD asn | precision share |',
          '|---|---|---|---|---|---|---|']
    for a, v in sorted(res['cluster_taxonomy'].items(), key=lambda kv: (kv[1]['t'], kv[0])):
        L.append(f"| {a} | {v['t']} | {v['cls']} | {f(v.get('same_client_drop'))} | {f(v.get('tvd_ja3'))} | "
                 f"{f(v.get('tvd_asn'))} | {f(v.get('prec_share'))} |")
    L += ['', f"shared emergent values across cluster apps: {res['cluster_shared_emergent']}"]
    with open(OUT + '.md', 'w') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
