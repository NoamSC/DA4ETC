#!/usr/bin/env python
"""P23: label-free scan for undocumented data-collection changes, every week of CESNET-TLS-Year22 and CESNET-QUICEXT-25.

Extends the week-10 / 22 June scans (a4_week25_cluster.py G2, a11_link_artifact.py) from two events to every week boundary.
No model, no labels except APP for grouping. All flows (train + test).
  --build-tls I J   TLS days I..J-1 of 2022 (daily parquet files) -> results/anatomy/cache/p23/tls_<date>.npz
  --build-quic W    QUIC week W (weeks/<W>/{train,test}.parquet + labels_v2_bare1 for APP) -> cache/p23/quic_<W>.npz
  --analyze         -> results/anatomy/paper/p23_collection_scan.json
Per day x application and per day x destination ASN: sums of export fields (FEAT). The dataset has no link field; the
destination ASN is the closest path proxy, and the histogram exact-match share is a per-flow link proxy (A9).
Analysis, per dataset and grouping (application, ASN), weekly ratios per group:
  share of PPI_LEN = 30, exact-match share (histogram total = PPI_LEN, PPI_LEN < 30 flows), sequence-complete share
  (PPI_LEN = min(30, packets)), histogram total / packets, bytes per packet (both, client, server), IPv6 share, port-443
  share, end-reason shares, mean log duration, round trips, PPI_LEN, log share of all flows (flows per group), and
  dataset-specific fields (TLS: SYN in both directions, empty JA3; QUIC: version 1, 0-RTT, user agent, token, multiplexed).
  Breadth at boundary b (week w-1 -> w): share of groups whose change is |z| > 3 (z = change / the group's robust scale of
  changes over all boundaries). A feature fires at b if its breadth > median + 5 x 1.4826 MAD over boundaries and >= 0.15.
  A week is FLAGGED (collection signature) if >= 2 features fire across applications, at least one an export field
  (EXPORT). Pre-set before looking at the output.
Step coincidence: step apps of the paper rule (p1: TLS week-16 source, gated, all and w/o the 22 June artifact steps; QUIC
source_final, all and w/o 2025-W08). A step at first post week w (previous used week p) sits on a flagged week f if
p <= f <= w. Null: each app's changepoint drawn uniformly over its admissible positions (fit_step: x[2..n-3]); 20,000 draws.
Aggregates only.
"""
import argparse
import glob
import json
import os
import sys
from datetime import date, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import ROOT, jdump  # noqa: E402

TLS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
QUIC = '/home/anatbr/dataset/CESNET-QUICEXT-25'
CDIR = f'{ROOT}/results/anatomy/cache/p23'
OUT = f'{ROOT}/results/anatomy/paper/p23_collection_scan.json'
DAYS = [date(2022, 1, 1) + timedelta(d) for d in range(365)]
BASE = ['n', 'n30', 'nshort', 'nexact', 'bytes', 'bytes_rev', 'pkts', 'pkts_rev', 'v6', 'seqfull', 'phist_tot',
        'end_idle', 'end_active', 'end_end', 'end_other', 'port443', 'logdur', 'rtt', 'ppilen']
EXTRA = dict(tls=['syn', 'ja3_empty'], quic=['qv1', 'zero_rtt', 'ua', 'token', 'mux'])
EXPORT = {'s30', 'exact', 'seqfull', 'phist_ratio', 'end_idle', 'end_active', 'end_end', 'end_other', 'v6', 'syn'}
MIN_N, MIN_SHORT, Z, K_MAD, MIN_BREADTH = 300, 100, 3.0, 5.0, 0.15


def per_flow(t, ds):
    """Per-flow feature matrix (rows x FEAT) from a pyarrow table."""
    import pyarrow.compute as pc

    def col(c):
        return t[c].to_numpy(zero_copy_only=False)
    n = t.num_rows
    pl = col('PPI_LEN')
    b, br, p, pr = (col(c).astype(np.float64) for c in ('BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV'))
    ph = np.zeros(n)
    for c in ('PHIST_SRC_SIZES', 'PHIST_DST_SIZES'):
        a = t[c]
        if ds == 'tls':          # "[0, 0, 2, ...]" strings
            a = pc.split_pattern(pc.utf8_trim(a, characters='[] '), pattern=',')
            a = pc.cast(pc.utf8_trim_whitespace(pc.list_flatten(a)), 'int64'), pc.list_parent_indices(a)
        else:
            a = pc.list_flatten(a), pc.list_parent_indices(a)
        ph += np.bincount(a[1].to_numpy(), weights=a[0].to_numpy().astype(np.float64), minlength=n)
    if ds == 'tls':
        v6 = pc.match_substring(t['DST_IP'], ':').to_numpy(zero_copy_only=False)
        ends = [col(f'FLOW_ENDREASON_{k}') for k in ('IDLE', 'ACTIVE', 'END', 'OTHER')]
        ext = [(col('FLAG_SYN') > 0) & (col('FLAG_SYN_REV') > 0), pc.equal(pc.cast(t['TLS_JA3'], 'string'), '').fill_null(True).to_numpy(zero_copy_only=False)]
    else:
        v6 = col('DST_IP_VERSION') == 6
        er = col('FLOW_END_REASON')
        ends = [er == 1, er == 2, er == 3, ~np.isin(er, [1, 2, 3])]
        ext = [col('QUIC_VERSION') == 1, col('QUIC_ZERO_RTT') > 0, pc.not_equal(t['QUIC_USER_AGENT'], '').fill_null(False).to_numpy(zero_copy_only=False),
               col('QUIC_TOKEN_LENGTH') > 0, col('QUIC_MULTIPLEXED') > 0]
    X = [np.ones(n), pl == 30, pl < 30, (pl < 30) & (ph == pl), b, br, p, pr, v6, pl == np.minimum(30, p + pr), ph,
         *ends, col('DST_PORT') == 443, np.log1p(col('DURATION')), col('PPI_ROUNDTRIPS'), pl, *ext]
    return np.stack([np.asarray(x, np.float64) for x in X], 1)


def gsum(g, X, ng):
    return np.stack([np.bincount(g, weights=X[:, j], minlength=ng) for j in range(X.shape[1])], 1)


def build_tls(i0, i1):
    import pyarrow.parquet as pq
    os.makedirs(CDIR, exist_ok=True)
    apps = json.load(open(f'{TLS}/label_mapping.json'))
    cols = ['APP', 'DST_IP', 'DST_ASN', 'DST_PORT', 'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'PPI_LEN', 'PPI_ROUNDTRIPS',
            'DURATION', 'PHIST_SRC_SIZES', 'PHIST_DST_SIZES', 'FLOW_ENDREASON_IDLE', 'FLOW_ENDREASON_ACTIVE',
            'FLOW_ENDREASON_END', 'FLOW_ENDREASON_OTHER', 'FLAG_SYN', 'FLAG_SYN_REV', 'TLS_JA3', 'TIME_FIRST']
    for d in DAYS[i0:i1]:
        cp = f'{CDIR}/tls_{d}.npz'
        f = glob.glob(f'{TLS}/WEEK-2022-*/{d}/flows-{d:%Y%m%d}.parquet')
        if os.path.exists(cp) or not f:
            print('skip' if f else 'missing', d, flush=True)
            continue
        t = pq.read_table(f[0], columns=cols)
        X = per_flow(t, 'tls')
        a = np.array([apps.get(s, -1) for s in t['APP'].to_pylist()])
        X, asn = X[a >= 0], t['DST_ASN'].to_numpy()[a >= 0]
        a = a[a >= 0]
        ua, ai = np.unique(asn, return_inverse=True)
        hr = np.array([int(s[11:13]) for s in t['TIME_FIRST'].to_pylist()])
        np.savez_compressed(cp, week=int(f[0].split('WEEK-2022-')[1][:2]), A_app=gsum(a, X, len(apps)), asn=ua,
                            A_asn=gsum(ai, X, len(ua)), hours=np.bincount(hr, minlength=24)[:24])
        print(d, len(X), flush=True)


def build_quic(wk):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(CDIR, exist_ok=True)
    cp = f'{CDIR}/quic_{wk}.npz'
    if os.path.exists(cp):
        return
    cols = ['ROWKEY', 'DST_IP_VERSION', 'DST_ASN', 'DST_PORT', 'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'PPI_LEN',
            'PPI_ROUNDTRIPS', 'DURATION', 'PHIST_SRC_SIZES', 'PHIST_DST_SIZES', 'FLOW_END_REASON', 'QUIC_VERSION',
            'QUIC_ZERO_RTT', 'QUIC_USER_AGENT', 'QUIC_TOKEN_LENGTH', 'QUIC_MULTIPLEXED', 'TIME_FIRST']
    lab = pd.read_parquet(f'{QUIC}/labels_v2_bare1/{wk}.parquet', columns=['ROWKEY', 'APP']).drop_duplicates('ROWKEY')
    lab = lab.set_index('ROWKEY')['APP']
    t = pa.concat_tables([pq.read_table(f'{QUIC}/weeks/{wk}/{s}.parquet', columns=cols) for s in ('train', 'test')])
    X = per_flow(t, 'quic')
    app = pd.Series(t['ROWKEY'].to_numpy()).map(lab).fillna('__unlabeled__').to_numpy()
    days = t['TIME_FIRST'].to_pandas().dt.tz_convert('UTC').dt.date.astype(str).to_numpy()   # UTC day
    ud, di = np.unique(days, return_inverse=True)
    uapp, api = np.unique(app, return_inverse=True)
    asn = t['DST_ASN'].to_numpy()
    ua, ai = np.unique(asn, return_inverse=True)
    np.savez_compressed(cp, days=ud, apps=uapp, asn=ua,
                        A_app=gsum(di * len(uapp) + api, X, len(ud) * len(uapp)).reshape(len(ud), len(uapp), -1),
                        A_asn=gsum(di * len(ua) + ai, X, len(ud) * len(ua)).reshape(len(ud), len(ua), -1))
    print(wk, t.num_rows, flush=True)


# ------------------------------------------------------------------------------------------------------- analysis
def load(ds):
    """Weekly sums: weeks, app names, A_app (W, G, F), asn ids, A_asn (W, H, F), daily global sums (D, F), day labels."""
    feat = BASE + EXTRA[ds]
    if ds == 'tls':
        apps = sorted(json.load(open(f'{TLS}/label_mapping.json')), key=json.load(open(f'{TLS}/label_mapping.json')).get)
        recs = [(str(d), np.load(f'{CDIR}/tls_{d}.npz')) for d in DAYS if os.path.exists(f'{CDIR}/tls_{d}.npz')]
        weeks = sorted({int(z['week']) for _, z in recs})
        wi = {w: i for i, w in enumerate(weeks)}
        A = np.zeros((len(weeks), len(apps), len(feat)))
        asn_all = np.unique(np.concatenate([z['asn'] for _, z in recs]))
        H = np.zeros((len(weeks), len(asn_all), len(feat)))
        daily, dl, hours = [], [], []
        for d, z in recs:
            A[wi[int(z['week'])]] += z['A_app']
            H[wi[int(z['week'])], np.searchsorted(asn_all, z['asn'])] += z['A_asn']
            daily.append(z['A_app'].sum(0))
            dl.append(d)
            hours.append(z['hours'])
        wlab = [f'2022-W{w:02d}' for w in weeks]
        return dict(feat=feat, weeks=wlab, groups=apps, A=A, asn=asn_all, H=H, daily=np.array(daily), days=dl,
                    hours=np.array(hours))
    wks = sorted(json.load(open(f'{QUIC}/week_calendar.json')))
    recs = [(w, np.load(f'{CDIR}/quic_{w}.npz', allow_pickle=True)) for w in wks if os.path.exists(f'{CDIR}/quic_{w}.npz')]
    apps = sorted(set(np.concatenate([z['apps'] for _, z in recs])) - {'__unlabeled__'})
    api = {a: i for i, a in enumerate(apps)}
    asn_all = np.unique(np.concatenate([z['asn'] for _, z in recs]))
    A = np.zeros((len(recs), len(apps), len(feat)))
    H = np.zeros((len(recs), len(asn_all), len(feat)))
    daily, dl = {}, {}
    for i, (w, z) in enumerate(recs):
        keep = [k for k, a in enumerate(z['apps']) if a in api]
        A[i, [api[z['apps'][k]] for k in keep]] += z['A_app'][:, keep].sum(0)
        H[i, np.searchsorted(asn_all, z['asn'])] += z['A_asn'].sum(0)
        for j, d in enumerate(z['days']):
            daily[str(d)] = daily.get(str(d), 0) + z['A_app'][j].sum(0)
    dl = sorted(daily)
    return dict(feat=feat, weeks=[w for w, _ in recs], groups=apps, A=A, asn=asn_all, H=H,
                daily=np.array([daily[d] for d in dl]), days=dl)


def ratios(A, feat, tot=None):
    """(..., F) sums -> dict of derived ratios (nan where too few flows)."""
    f = {k: A[..., i] for i, k in enumerate(feat)}
    n = f['n']
    ok = n >= MIN_N
    with np.errstate(invalid='ignore', divide='ignore'):
        R = dict(s30=f['n30'] / n, exact=np.where(f['nshort'] >= MIN_SHORT, f['nexact'] / f['nshort'], np.nan),
                 seqfull=f['seqfull'] / n, phist_ratio=f['phist_tot'] / (f['pkts'] + f['pkts_rev']),
                 bpp=(f['bytes'] + f['bytes_rev']) / (f['pkts'] + f['pkts_rev']), bpp_client=f['bytes'] / f['pkts'],
                 bpp_server=f['bytes_rev'] / f['pkts_rev'], v6=f['v6'] / n, port443=f['port443'] / n,
                 logdur=f['logdur'] / n, rtt=f['rtt'] / n, ppilen=f['ppilen'] / n,
                 **{k: f[k] / n for k in ('end_idle', 'end_active', 'end_end', 'end_other') + tuple(feat[len(BASE):])})
        if tot is not None:
            R['logshare'] = np.log(n / tot[:, None])
    return {k: np.where(ok, v, np.nan) for k, v in R.items()}


def breadth(R, prev):
    """R[k]: (W, G). prev[i] = index of the week before week i (or -1). Returns per feature: breadth per boundary, n groups."""
    out = {}
    for k, v in R.items():
        d = np.full_like(v, np.nan)
        for i, p in enumerate(prev):
            if p >= 0:
                d[i] = v[i] - v[p]
        med = np.nanmedian(d, 0)
        s = 1.4826 * np.nanmedian(np.abs(d - med), 0)
        s = np.where(np.isfinite(s), s, np.nan)
        floor = np.nanpercentile(s[s > 0], 25) if np.any(s > 0) else 1e-9
        z = (d - med) / np.maximum(s, floor)
        valid = np.isfinite(z)
        nv = valid.sum(1)
        br = np.where(nv >= 10, (np.abs(np.where(valid, z, 0)) > Z).sum(1) / np.maximum(nv, 1), np.nan)
        up = np.where(nv >= 10, (np.where(valid, z, 0) > Z).sum(1) / np.maximum(nv, 1), np.nan)
        out[k] = dict(breadth=br, up=up, n=nv, z=z)
    return out


def fire(b):
    m = np.nanmedian(b)
    thr = max(m + K_MAD * 1.4826 * np.nanmedian(np.abs(b - m)), MIN_BREADTH)
    return np.where(np.isfinite(b), b > thr, False), float(thr)


def scan(ds):
    L = load(ds)
    weeks = L['weeks']
    prev = [i - 1 for i in range(len(weeks))]
    tot = L['A'][..., 0].sum(1)
    res = dict(weeks=weeks, n_flows=[int(x) for x in tot])
    G = ratios(L['A'].sum(1)[:, None, :], L['feat'])                 # global weekly series
    res['global'] = {k: [None if not np.isfinite(x) else round(float(x), 5) for x in v[:, 0]] for k, v in G.items()}
    per = {}
    for name, A in (('app', L['A']), ('asn', L['H'])):
        R = ratios(A, L['feat'], tot)
        B = breadth(R, prev)
        fires, thr = {}, {}
        for k, v in B.items():
            fires[k], thr[k] = fire(v['breadth'])
        per[name] = dict(B=B, fires=fires, thr=thr, ngroups=int((np.isfinite(R['s30']).sum(0) >= 10).sum()))
    rows = []
    for i, w in enumerate(weeks):
        if prev[i] < 0:
            continue
        fa = [k for k in per['app']['fires'] if per['app']['fires'][k][i]]
        fh = [k for k in per['asn']['fires'] if per['asn']['fires'][k][i]]
        rows.append(dict(week=w, n_flows=int(tot[i]), app_fired=fa, asn_fired=fh,
                         flagged=len(fa) >= 2 and any(k in EXPORT for k in fa),
                         flagged_any2=len(fa) >= 2,
                         asn_flagged=len(fh) >= 2 and any(k in EXPORT for k in fh),
                         breadth_app={k: round(float(per['app']['B'][k]['breadth'][i]), 3) for k in per['app']['B']
                                      if np.isfinite(per['app']['B'][k]['breadth'][i])},
                         breadth_asn={k: round(float(per['asn']['B'][k]['breadth'][i]), 3) for k in per['asn']['B']
                                      if np.isfinite(per['asn']['B'][k]['breadth'][i])}))
    res['thresholds'] = {g: {k: round(v, 3) for k, v in per[g]['thr'].items()} for g in per}
    res['n_groups'] = {g: per[g]['ngroups'] for g in per}
    res['boundaries'] = rows
    res['flagged'] = [r['week'] for r in rows if r['flagged']]
    res['flagged_any2'] = [r['week'] for r in rows if r['flagged_any2']]
    res['asn_flagged'] = [r['week'] for r in rows if r['asn_flagged']]
    # daily dating: for each flagged week and each fired export feature, the day boundary (7 days either side) with the
    # largest change of the global daily ratio within the flagged week +- 3 days
    D = ratios(L['daily'][:, None, :], L['feat'])
    dd = {}
    for w in sorted(set(res['flagged']) | set(res['flagged_any2'])):
        r = next(x for x in rows if x['week'] == w)
        ii = [j for j, d in enumerate(L['days']) if wk_of(d, ds) == w]
        if not ii:
            continue
        rng = range(max(7, ii[0] - 3), min(len(L['days']) - 7, ii[-1] + 4))
        dd[w] = {}
        for k in [k for k in r['app_fired'] if k in D]:
            s = D[k][:, 0]
            ch = [(abs(np.nanmean(s[j:j + 7]) - np.nanmean(s[j - 7:j])), j) for j in rng]
            if ch:
                c, j = max(ch)
                dd[w][k] = dict(day=L['days'][j], before=round(float(np.nanmean(s[j - 7:j])), 4),
                                after=round(float(np.nanmean(s[j:j + 7])), 4))
    res['dating'] = dd
    res['days_missing'] = sorted(set(str(d) for d in DAYS) - set(L['days'])) if ds == 'tls' else \
        sorted(set(d for w in json.load(open(f'{QUIC}/week_calendar.json')).values() for d in w) - set(L['days']))
    res['_per'] = per
    res['_groups'] = L['groups']
    return res


def wk_of(d, ds):
    y, w, _ = date.fromisoformat(d).isocalendar()
    if ds == 'tls':
        return f'2022-W{w:02d}' if y == 2022 else '2022-W00'      # dataset week 00 = 1-2 Jan 2022
    return f'{y}-W{w:02d}'


# ------------------------------------------------------------------------------------------------- step coincidence
def tls_steps():
    from anat_common import fit_all, gate_steps, exposed_apps
    from a3_anatomy_robustness import from_cache
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    fits = gate_steps(fit_all(W, F1, N, ref))
    raw = fit_all(W, F1, N, ref)
    ex = exposed_apps()
    cl = {c for c, r in raw.items() if r['drop'] > 0.15 and r['step_wins'] and r['step_week'] in (25, 26) and c in ex}
    cl = {c for c in cl if fits[c]['step_wins']}
    from anat_common import N_PRESENT
    present = (N >= N_PRESENT) & np.isfinite(F1)
    out = {}
    for c, r in fits.items():
        if r['drop'] > 0.15 and r['step_wins']:
            x = W[present[:, c]].astype(int)
            cand = [(int(x[i - 1]), int(x[i])) for i in range(2, len(x) - 2)]
            out[c] = dict(step=(int(x[list(x).index(r['step_week']) - 1]), int(r['step_week'])), cand=cand,
                          drop=r['drop'], artifact=c in cl)
    return out, lambda w: f'2022-W{int(w):02d}'


def quic_steps():
    import b1_anatomy as B
    from anat_common import fit_all, gate_steps, N_PRESENT
    weeks, C, classes = B.panel(B.Q.SRC_RUN)
    idx = {w: i for i, w in enumerate(weeks)}
    src = '2024-W41'
    ref = np.where(C[idx[src]][3] > 0, B.f1(C[idx[src]]), np.nan)
    fwd = [w for w in weeks if w > src and w not in B.EXCL]
    Wq = np.array([idx[w] for w in fwd], float)
    F1q = np.stack([B.f1(C[idx[w]]) for w in fwd])
    Nq = np.stack([C[idx[w]][3] for w in fwd])
    fits = gate_steps(fit_all(Wq, F1q, Nq, ref))
    present = (Nq >= N_PRESENT) & np.isfinite(F1q)
    out = {}
    for c, r in fits.items():
        if r['drop'] > 0.15 and r['step_wins']:
            x = Wq[present[:, c]].astype(int)
            cand = [(int(x[i - 1]), int(x[i])) for i in range(2, len(x) - 2)]
            out[c] = dict(step=(int(x[list(x).index(r['step_week']) - 1]), int(r['step_week'])), cand=cand, drop=r['drop'],
                          artifact=weeks[int(r['step_week'])] == '2025-W08', app=classes[c])
    return out, lambda w: weeks[int(w)], weeks


def coincidence(steps, flagged_idx, rng, strict, ndraw=20000):
    """Count step apps on a flagged week: strict = the flagged boundary is the step boundary (f == w); tolerant = a flagged
    week lies in [p, w] (also catches a mid-week change in the last pre week p)."""
    def hit(pw):
        p, w = pw
        return any(f == w if strict else p <= f <= w for f in flagged_idx)
    obs = sum(hit(s['step']) for s in steps.values())
    probs = np.array([np.mean([hit(c) for c in s['cand']]) for s in steps.values()])
    draws = (rng.random((ndraw, len(probs))) < probs).sum(1)
    return dict(n_step_apps=len(steps), observed=int(obs), expected=round(float(probs.sum()), 2),
                p_ge=float((1 + (draws >= obs).sum()) / (1 + ndraw)),
                hit_apps=sorted(k for k, s in steps.items() if hit(s['step'])))


def analyze():
    rng = np.random.default_rng(0)
    res = dict(rule=dict(z=Z, k_mad=K_MAD, min_breadth=MIN_BREADTH, min_flows=MIN_N, min_short=MIN_SHORT,
                         export_fields=sorted(EXPORT),
                         flagged='>= 2 features fire across applications, at least one an export field',
                         match='step at first post week w, previous used week p: hit if a flagged week f has p <= f <= w'))
    lm = json.load(open(f'{TLS}/label_mapping.json'))
    names = sorted(lm, key=lm.get)
    for ds in ('tls', 'quic'):
        S = scan(ds)
        per, groups = S.pop('_per'), S.pop('_groups')
        wl = S['weeks']
        if ds == 'tls':
            steps, lab = tls_steps()
            idx_of = {w: int(w[-2:]) for w in wl}                 # TLS fit x = calendar week number
            for c, s in steps.items():
                s['app'] = names[c]
        else:
            steps, lab, pweeks = quic_steps()
            idx_of = {w: pweeks.index(w) for w in wl if w in pweeks}
        sets = dict(all=steps, wo_artifact={c: s for c, s in steps.items() if not s['artifact']})
        flag_sets = dict(flagged=S['flagged'], flagged_any2=S['flagged_any2'], asn_flagged=S['asn_flagged'])
        known = {'tls': {'2022-W10', '2022-W25', '2022-W26'}, 'quic': {'2025-W08'}}[ds]
        flag_sets['flagged_minus_known'] = [w for w in S['flagged'] if w not in known]
        flag_sets['app_or_asn'] = sorted(set(S['flagged']) | set(S['asn_flagged']))
        flag_sets['app_or_asn_minus_known'] = [w for w in flag_sets['app_or_asn'] if w not in known]
        S['flag_sets'] = flag_sets
        co = {}
        for fs, fl in flag_sets.items():
            fi = [idx_of[w] for w in fl if w in idx_of]
            co[fs] = {}
            for rule in ('strict', 'tolerant'):
                co[fs][rule] = {k: coincidence(v, fi, rng, rule == 'strict') for k, v in sets.items()}
                for k in co[fs][rule]:
                    co[fs][rule][k]['hit_apps'] = [f"{steps[c]['app']} {lab(steps[c]['step'][1])}"
                                                    for c in co[fs][rule][k]['hit_apps']]
        # per step app: does the app's own export fields shift at its step boundary (|z| > 3), vs its other boundaries
        own = []
        Bz = per['app']['B']
        gi = {g: i for i, g in enumerate(groups)}
        wpos = {idx_of[w]: i for i, w in enumerate(wl) if w in idx_of}
        for c, s in steps.items():
            g = gi.get(s['app'])
            if g is None or s['step'][1] not in wpos:
                continue
            i = wpos[s['step'][1]]
            zs = {k: Bz[k]['z'][i, g] for k in ('s30', 'exact', 'seqfull', 'phist_ratio', 'v6', 'logshare') if k in Bz}
            base = {k: float(np.nanmean(np.abs(Bz[k]['z'][:, g]) > Z)) for k in zs}
            own.append(dict(app=s['app'], step_week=lab(s['step'][1]), artifact=s['artifact'],
                            fired={k: round(float(v), 1) for k, v in zs.items() if np.isfinite(v) and abs(v) > Z},
                            base_rate={k: round(v, 3) for k, v in base.items()}))
        ex_k = ('s30', 'exact', 'seqfull', 'phist_ratio', 'v6')
        own_sum = dict(n=len(own),
                       n_with_export_shift=sum(any(k in ex_k for k in o['fired']) for o in own),
                       expected_export_shift=round(sum(1 - np.prod([1 - o['base_rate'].get(k, 0) for k in ex_k]) for o in own), 2),
                       n_wo_artifact=sum(not o['artifact'] for o in own),
                       n_with_export_shift_wo_artifact=sum(any(k in ex_k for k in o['fired']) for o in own if not o['artifact']),
                       expected_wo_artifact=round(sum(1 - np.prod([1 - o['base_rate'].get(k, 0) for k in ex_k]) for o in own
                                                      if not o['artifact']), 2))
        S['step_coincidence'] = co
        S['step_weeks'] = {k: sorted({lab(s['step'][1]) for s in v.values()}) for k, v in sets.items()}
        S['own_shift_at_step'] = own
        S['own_shift_summary'] = own_sum
        res[ds] = S
        print(ds, 'flagged', S['flagged'], 'any2', S['flagged_any2'], 'asn', S['asn_flagged'], flush=True)
        print(json.dumps(co, default=str)[:3000], flush=True)
        print(own_sum, flush=True)
    res['tls_anatomy_wo_collection'] = tls_anatomy_without(res['tls']['flag_sets']['app_or_asn_minus_known'])
    jdump(res, OUT)


def tls_anatomy_without(extra_weeks):
    """A1 TLS (p1 paper rule, gated) without the 22 June artifact steps AND without the step apps whose step boundary is a
    collection-flagged week found here (strict match), via p1.variant (same CIs, shuffled null)."""
    import p1_side_by_side as P1
    from anat_common import fit_all, exposed_apps, GATE
    from a3_anatomy_robustness import from_cache
    rng = np.random.default_rng(0)
    W, F1, N, ref = from_cache('figs_repro/isolation_scores_cache.npz', 17)
    fits = fit_all(W, F1, N, ref)
    ex = exposed_apps()
    cl = {c for c, r in fits.items() if r['drop'] > P1.THR and r['step_wins'] and r['step_week'] in (25, 26) and c in ex}
    wk = {int(w[-2:]) for w in extra_weeks}
    cw = {c for c, r in fits.items() if r['drop'] > P1.THR and r['step_wins'] and r['step_week'] in wk}
    excl = dict(bic=cl | cw, gated={c for c in cl | cw if fits[c]['step_pre'] - fits[c]['step_post'] >= GATE})
    lab = lambda w: f'2022-W{int(w):02d}'  # noqa: E731
    v = P1.variant('TLS_wo_collection', W, F1, N, fits, excl, lab, rng,
                   f'minus the 22 June artifact steps and the steps on collection-flagged weeks {sorted(extra_weeks)}')
    v['removed_apps'] = {k: len(x) for k, x in excl.items()}
    return v


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build-tls', nargs=2, type=int)
    ap.add_argument('--build-quic', nargs='*')
    ap.add_argument('--analyze', action='store_true')
    a = ap.parse_args()
    if a.build_tls:
        build_tls(*a.build_tls)
    if a.build_quic is not None:
        for w in (a.build_quic or sorted(json.load(open(f'{QUIC}/week_calendar.json')))):
            build_quic(w)
    if a.analyze:
        analyze()
