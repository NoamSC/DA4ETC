#!/usr/bin/env python
"""IMC27: why did 15 of the 19 QUIC step apps jump in 2025-W08? What changed on Google's side on 17 Feb 2025, and when.

A3 (p3_feb17.py) showed the full-handshake server flight of Google-served apps shrank by 464-1,337 B while resumed handshakes
(no certificate) stayed put. Here, on all 2025-W07 + W08 test flows of CESNET-QUICEXT-25 (aggregates only):
  1. timing: hourly and daily median server flight (server->client bytes in the first 10 packets) for AS15169 full / resumed
     handshakes and AS13335 (Cloudflare) full handshakes; the change hour = first daytime hour (06-20 UTC; night hours have few
     flows and a different mix) on 17 Feb whose median is below the midpoint of the pre and post daytime medians;
  2. structure, AS15169 full handshakes, Mon-Fri 10-14 Feb vs 17-21 Feb: server flight histogram (modes), server bytes and
     packets before the client's second packet (the first server flight), share of flows needing a second server flight
     (QUIC's 3x anti-amplification limit), PPI_ROUNDTRIPS, client bytes in the first 10 packets (client side unchanged?),
     QUIC version mix;
  3. per-SNI change (SNIs with >= 300 full-handshake flows in each period): median server flight before/after; "visible" SNIs
     have a pre median >= 2,000 B (the others mostly carry no server packet in the first 10); for the 8 busiest shrinking SNIs,
     the switch hour = first hour (>= 30 flows) on 16-18 Feb whose median is below the midpoint of the SNI's pre and post medians.
  4. same-week natural experiment (12 Google W08 jumpers): in 17-21 Feb, recall of the app's full-handshake flows whose server
     flight kept its pre-change size (|srv - pre median| <= 150 B) vs flows that shrank (srv <= pre median - 300 B); source model
     predictions from b1_infra.load (frozen 2024-W41 model).
  5. same-app natural experiment by SNI: each SNI has its own certificate; per jumper app, recall before/after of full-handshake
     flows to SNIs whose flight shrank (>= 100 B) vs SNIs whose (visible, below-ceiling) flight did not change;
  6. which model inputs moved: standardized mean difference (post - pre) of the 134 inputs (30 x IPT/DIR/SIZE + 44 flow
     stats) for the jumper apps' full handshakes, with the same features' SMD on their resumed handshakes as a control.
  7. server-only sequence (robust to client interleaving; the first-10-packets byte count also moves when clients send extra
     packets): for the jumper apps, the server's packets in order, ignoring client packets: number of leading server datagrams
     >= 1,000 B, "handshake flight" = server bytes up to and including the first server packet < 1,000 B, and median size of the
     k-th server packet. A shorter certificate removes ~one full-size server datagram; an interleaving change leaves these alone.
Full handshake = ClientHello without the pre_shared_key extension (41), as in b1_infra / p3.

Output: results/anatomy/paper/p8_feb17_why.json, figs/anatomy/paper/tab_feb17_why.md, figs/anatomy/paper/fig_feb17_hourly.png
Run (CPU): python scripts/anatomy/p8_feb17_why.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quic_data as Q  # noqa: E402
from anat_common import ROOT, flatten_png, jdump, md_to_tex  # noqa: E402

WD = '/home/anatbr/dataset/CESNET-QUICEXT-25/weeks'
OUTJ = f'{ROOT}/results/anatomy/paper/p8_feb17_why.json'
OUTT = f'{ROOT}/figs/anatomy/paper/tab_feb17_why.md'
OUTF = f'{ROOT}/figs/anatomy/paper/fig_feb17_hourly.png'
GOOGLE, CLOUDFLARE = 15169, 13335
PRE, POST = ('2025-02-10', '2025-02-14'), ('2025-02-17', '2025-02-21')
NMIN_SNI = 300


FEAT = ([f'ipt{k}' for k in range(1, 31)] + [f'dir{k}' for k in range(1, 31)] + [f'size{k}' for k in range(1, 31)] + Q.FS8 +
        [f'{h}{k}' for h in ('phist_src_size', 'phist_dst_size', 'phist_src_ipt', 'phist_dst_ipt') for k in range(8)] +
        ['end_idle', 'end_active', 'end_eof', 'end_other'])


def load():
    an = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))
    classes = an['classes']
    jump = sorted(a['app'] for a in json.load(open(f'{ROOT}/results/anatomy/paper/p3_feb17.json'))['apps']
                  if a['status'] == 'jumped W08' and a['operator'] == 'Google')
    parts, feats = [], []
    for w in ('2025-W07', '2025-W08'):
        f = f'{WD}/{w}/test.parquet'
        d = Q.load_split(f, meta=True)
        lab = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
        lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
        z = np.load(f'{ROOT}/results/anatomy/quic/infer_{Q.SRC_RUN}/{w}.npz')
        pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
        pr = pr[~pr.index.duplicated()]
        app = pd.Series(d['ROWKEY']).map(lab).to_numpy()
        pred = pd.Series(d['ROWKEY']).map(pr).map(lambda i: classes[int(i)]).to_numpy()
        t = pq.read_table(f, columns=['QUIC_TLS_EXT_TYPE'])
        psk = np.array([41 in (v or []) for v in t['QUIC_TLS_EXT_TYPE'].to_pylist()])
        dirs, sizes = d['ppi'][:, 1, :], d['ppi'][:, 2, :]
        srv10 = (sizes[:, :10] * (dirs[:, :10] < 0)).sum(1)
        cli10 = (sizes[:, :10] * (dirs[:, :10] > 0)).sum(1)
        # first server flight: server packets after the client's first packet and before its second one
        is_c = dirs > 0
        c_idx = np.where(is_c, np.arange(30)[None, :], 99)
        second_c = np.sort(c_idx, 1)[:, 1]                      # position of the client's 2nd packet (99 = none)
        pos = np.arange(30)[None, :]
        first = (dirs < 0) & (pos < second_c[:, None])
        fl_bytes = (sizes * first).sum(1)
        fl_pkts = first.sum(1)
        later = (dirs < 0) & (pos > second_c[:, None]) & (pos < 10)   # more server data after the client spoke again
        ts = pd.to_datetime(d['TIME_FIRST'])
        m = np.isin(app, jump)
        feats.append(dict(X=np.concatenate([d['ppi'][m].reshape(int(m.sum()), -1), d['fs'][m]], 1), psk=psk[m],
                          day=ts.strftime('%Y-%m-%d')[m]))
        parts.append(pd.DataFrame(dict(app=app, ok=(pred == app), asn=d['DST_ASN'], psk=psk, srv10=srv10, cli10=cli10, fl_bytes=fl_bytes,
                                       fl_pkts=fl_pkts, second_flight=later.any(1), rtt=d['fs'][:, 7],
                                       ver=d['QUIC_VERSION'], sni=pd.Series(d['QUIC_SNI']).astype(str).to_numpy(),
                                       day=ts.strftime('%Y-%m-%d'), hour=ts.floor('h'))))
        print(w, len(d['ROWKEY']), flush=True)
    fx = dict(X=np.concatenate([x['X'] for x in feats]), psk=np.concatenate([x['psk'] for x in feats]),
              day=np.concatenate([np.asarray(x['day']) for x in feats]))
    return pd.concat(parts, ignore_index=True), fx, jump


def period(df, p):
    return df[df['day'].between(*p)]


def smd(X, a, b):
    xa, xb = X[a].astype(np.float64), X[b].astype(np.float64)
    sd = np.sqrt((xa.var(0) + xb.var(0)) / 2)
    return np.where(sd > 0, (xb.mean(0) - xa.mean(0)) / np.where(sd > 0, sd, 1), 0.0)


def main():
    df, fx, jump = load()
    groups = {'Google full': (df.asn == GOOGLE) & ~df.psk, 'Google resumed': (df.asn == GOOGLE) & df.psk,
              'Cloudflare full': (df.asn == CLOUDFLARE) & ~df.psk}
    res = dict(source='CESNET-QUICEXT-25 test split, 2025-W07 + W08', n_flows=int(len(df)), pre=PRE, post=POST)
    # 1. timing
    daily, hourly = {}, {}
    for g, m in groups.items():
        daily[g] = df[m].groupby('day')['srv10'].agg(['median', 'size']).reset_index().to_dict('records')
        h = df[m].groupby('hour')['srv10'].agg(['median', 'size'])
        h = h[h['size'] >= 50]
        hourly[g] = h
    hg = hourly['Google full']['median']
    day = hg[(hg.index.hour >= 6) & (hg.index.hour <= 20)]
    d_pre = float(day[(day.index >= PRE[0]) & (day.index < '2025-02-15')].median())
    d_post = float(day[(day.index >= '2025-02-18') & (day.index < '2025-02-22')].median())
    on17 = day[(day.index >= '2025-02-17') & (day.index < '2025-02-18')]
    below = on17[on17 < (d_pre + d_post) / 2]
    res['change_hour_utc'] = str(below.index[0]) if len(below) else None
    res['daytime_median_pre_post'] = [d_pre, d_post]
    res['daily'] = daily
    res['hourly'] = {g: {str(k): dict(median=float(v['median']), n=int(v['size'])) for k, v in h.iterrows()} for g, h in hourly.items()}
    # 2. structure (Google full handshakes)
    st = {}
    for name, p in (('pre', PRE), ('post', POST)):
        x = period(df[groups['Google full']], p)
        hist, edges = np.histogram(x['srv10'], bins=np.arange(0, 9001, 100))
        top = np.argsort(hist)[::-1][:3]
        st[name] = dict(n=int(len(x)), srv10_median=float(x.srv10.median()), srv10_modes=[int(edges[i]) for i in top],
                        first_flight_bytes_median=float(x.fl_bytes.median()), first_flight_pkts_median=float(x.fl_pkts.median()),
                        share_second_server_flight=float(x.second_flight.mean()), roundtrips_mean=float(x.rtt.mean()),
                        cli10_median=float(x.cli10.median()),
                        quic_version_share={str(k): float(v) for k, v in x.ver.value_counts(normalize=True).head(4).items()},
                        srv10_hist=hist.tolist())
        for g in ('Google resumed', 'Cloudflare full'):
            y = period(df[groups[g]], p)
            st[name][g] = dict(n=int(len(y)), srv10_median=float(y.srv10.median()), cli10_median=float(y.cli10.median()),
                               share_second_server_flight=float(y.second_flight.mean()))
    res['structure_google_full'] = st
    # 3. per SNI (Google full handshakes)
    g = df[groups['Google full']]
    a, b = period(g, PRE), period(g, POST)
    ca, cb = a.sni.value_counts(), b.sni.value_counts()
    keep = [s for s in ca.index if ca[s] >= NMIN_SNI and cb.get(s, 0) >= NMIN_SNI and s not in ('', 'None', 'nan')]
    ma, mb = a[a.sni.isin(keep)].groupby('sni').srv10.median(), b[b.sni.isin(keep)].groupby('sni').srv10.median()
    sni = pd.DataFrame(dict(pre=ma, post=mb)).assign(delta=lambda t: t.post - t.pre).sort_values('delta')
    vis = sni[sni.pre >= 2000]
    shr = vis[vis.delta <= -100]
    sw = {}
    for name in ca[shr.index].sort_values(ascending=False).index[:8]:
        mid = (sni.pre[name] + sni.post[name]) / 2
        h = g[(g.sni == name) & (g.hour >= '2025-02-16') & (g.hour < '2025-02-19')].groupby('hour').srv10.agg(['median', 'size'])
        h = h[h['size'] >= 30]
        below = h[h['median'] < mid]
        sw[name] = dict(pre=float(sni.pre[name]), post=float(sni.post[name]), switch_hour_utc=str(below.index[0]) if len(below) else None,
                        hourly={str(k): float(v) for k, v in h['median'].items()})
    res['per_sni'] = dict(n_sni=len(sni), n_visible=len(vis), n_visible_shrank_100=len(shr), n_at_ceiling=int(((sni.pre >= 8300) & (sni.post >= 8300)).sum()),
                          median_delta_visible=float(vis.delta.median()), median_delta_shrank=float(shr.delta.median()),
                          iqr_delta_shrank=[float(shr.delta.quantile(.25)), float(shr.delta.quantile(.75))],
                          switch=sw, rows=sni.reset_index().rename(columns={'index': 'sni'}).to_dict('records'))
    # 4. natural experiment
    import b1_infra
    d3, _ = b1_infra.load()
    p3 = json.load(open(f'{ROOT}/results/anatomy/paper/p3_feb17.json'))['apps']
    ne = {}
    for app in sorted(a['app'] for a in p3 if a['status'] == 'jumped W08' and a['operator'] == 'Google'):
        x = d3[(d3.app == app) & ~d3.psk]
        pre, post = x[x.day.between(*PRE)], x[x.day.between(*POST)]
        m0 = float(pre.srv.median())
        old, sh = post[(post.srv - m0).abs() <= 150], post[post.srv <= m0 - 300]
        ne[app] = dict(pre_median=m0, n_pre=int(len(pre)), recall_pre=float(pre.ok.mean()), n_old=int(len(old)),
                       recall_old=float(old.ok.mean()) if len(old) else None, n_shrunk=int(len(sh)),
                       recall_shrunk=float(sh.ok.mean()) if len(sh) else None)
    tot = {k: sum(v[f'n_{k}'] for v in ne.values()) for k in ('pre', 'old', 'shrunk')}
    # 5. by SNI group, same app
    sg = {x['sni']: ('changed' if x['delta'] <= -100 and x['pre'] >= 2000 else
                     'unchanged' if abs(x['delta']) < 100 and 2000 <= x['pre'] < 8300 else 'other') for x in res['per_sni']['rows']}
    gf = df[df.app.isin(jump) & ~df.psk].assign(grp=lambda t: t.sni.map(sg).fillna('other'))
    by = {}
    for (app, grp), x in gf.groupby(['app', 'grp']):
        a, b = period(x, PRE), period(x, POST)
        by.setdefault(app, {})[grp] = dict(n_pre=int(len(a)), recall_pre=float(a.ok.mean()) if len(a) else None,
                                           n_post=int(len(b)), recall_post=float(b.ok.mean()) if len(b) else None)
    pooled = {}
    for grp in ('changed', 'unchanged', 'other'):
        x = gf[gf.grp == grp]
        a, b = period(x, PRE), period(x, POST)
        pooled[grp] = dict(n_pre=int(len(a)), recall_pre=float(a.ok.mean()) if len(a) else None,
                           n_post=int(len(b)), recall_post=float(b.ok.mean()) if len(b) else None)
    res['sni_experiment'] = dict(pooled=pooled, apps=by)
    # 6. which inputs moved
    pre_m, post_m = np.isin(fx['day'], pd.date_range(*PRE).strftime('%Y-%m-%d')), np.isin(fx['day'], pd.date_range(*POST).strftime('%Y-%m-%d'))
    full, resu = ~fx['psk'], fx['psk']
    s_full = smd(fx['X'], pre_m & full, post_m & full)
    s_res = smd(fx['X'], pre_m & resu, post_m & resu)
    top = np.argsort(-np.abs(s_full))[:15]
    D = fx['X'][:, 30:60]                                       # DIR channel, positions 1..30
    srv_share = {nm: [float((D[m][:, k] < 0).mean()) for k in range(12)] for nm, m in
                 (('pre_full', pre_m & full), ('post_full', post_m & full), ('pre_resumed', pre_m & resu), ('post_resumed', post_m & resu))}
    nsrv10 = {nm: float((D[m][:, :10] < 0).sum(1).mean()) for nm, m in
              (('pre_full', pre_m & full), ('post_full', post_m & full), ('pre_resumed', pre_m & resu), ('post_resumed', post_m & resu))}
    S = fx['X'][:, 60:90]                                       # SIZE channel
    srv = D < 0
    order = np.argsort(~srv, axis=1, kind='stable')             # server packets first, original order kept
    sseq = np.take_along_axis(np.where(srv, S, 0.0), order, 1)  # server-only sizes, zero-padded
    nsrv = srv.sum(1)
    big = sseq >= 1000
    lead = np.argmin(big, axis=1)                               # leading full-size server datagrams
    lead = np.where(big.all(1), 30, lead)
    idx = np.arange(30)[None, :]
    has_end = (lead < nsrv)
    hs = (sseq * (idx <= lead[:, None])).sum(1)
    so = {}
    for nm, m in (('pre_full', pre_m & full), ('post_full', post_m & full), ('pre_resumed', pre_m & resu), ('post_resumed', post_m & resu)):
        mm = m & has_end
        h, e = np.histogram(hs[mm], bins=np.arange(0, 12001, 100))
        so[nm] = dict(n=int(mm.sum()), lead_fullsize_mean=float(lead[mm].mean()), lead_fullsize_median=float(np.median(lead[mm])),
                      lead_fullsize_ge9=float((lead[mm] >= 9).mean()), lead_fullsize_hist={int(k): float((lead[mm] == k).mean()) for k in range(9)},
                      handshake_flight_median=float(np.median(hs[mm])), handshake_flight_modes=[int(e[i]) for i in np.argsort(h)[::-1][:3]],
                      server_size_median_by_k=[float(np.median(sseq[m][:, k][nsrv[m] > k])) if (nsrv[m] > k).any() else None for k in range(8)])
    res['server_only'] = so
    res['input_shift'] = dict(n_full=[int((pre_m & full).sum()), int((post_m & full).sum())], server_share_by_position=srv_share,
                              mean_server_packets_in_10=nsrv10,
                              top=[dict(feature=FEAT[i], smd_full=float(s_full[i]), smd_resumed=float(s_res[i])) for i in top])
    res['natural_experiment'] = dict(apps=ne, pooled={k: dict(n=tot[k], recall=float(sum(v[f'n_{k}'] * (v[f'recall_{k}'] or 0) for v in ne.values()) / max(tot[k], 1)))
                                                      for k in tot})
    jdump(res, OUTJ)
    table(res)
    figure(hourly)


def table(r):
    s = r['structure_google_full']
    L = ['# Why 17 Feb 2025: what changed on Google\'s QUIC front ends (auto-generated by scripts/anatomy/p8_feb17_why.py)', '',
         f"CESNET-QUICEXT-25 test flows 2025-W07 + W08 ({r['n_flows']:,}); pre = Mon-Fri {r['pre'][0]}..{r['pre'][1]}, post = Mon-Fri "
         f"{r['post'][0]}..{r['post'][1]}. Server flight = server->client bytes in the first 10 packets.", '',
         f"Change hour (Google full handshakes; first daytime hour on 17 Feb below the midpoint of the pre/post daytime medians "
         f"{r['daytime_median_pre_post'][0]:.0f} / {r['daytime_median_pre_post'][1]:.0f} B): {r['change_hour_utc']} UTC.", '',
         '| | pre | post |', '|---|---|---|']
    rows = [('Google full: flows', 'n', '{:,}'), ('Google full: median server flight (B)', 'srv10_median', '{:.0f}'),
            ('Google full: top server-flight modes (100-B bins)', 'srv10_modes', '{}'),
            ('Google full: first server flight bytes / packets (median)', None, None),
            ('Google full: share with a second server flight in 10 pkts', 'share_second_server_flight', '{:.2f}'),
            ('Google full: mean round trips (PPI_ROUNDTRIPS)', 'roundtrips_mean', '{:.2f}'),
            ('Google full: median client bytes in 10 pkts', 'cli10_median', '{:.0f}'),
            ('Google full: QUIC versions', 'quic_version_share', '{}')]
    for name, k, fmt in rows:
        if k is None:
            L.append(f"| {name} | {s['pre']['first_flight_bytes_median']:.0f} / {s['pre']['first_flight_pkts_median']:.0f} | "
                     f"{s['post']['first_flight_bytes_median']:.0f} / {s['post']['first_flight_pkts_median']:.0f} |")
        else:
            L.append(f"| {name} | {fmt.format(s['pre'][k])} | {fmt.format(s['post'][k])} |")
    for g in ('Google resumed', 'Cloudflare full'):
        L.append(f"| {g}: median server flight (B) / second flight share | {s['pre'][g]['srv10_median']:.0f} / {s['pre'][g]['share_second_server_flight']:.2f} | "
                 f"{s['post'][g]['srv10_median']:.0f} / {s['post'][g]['share_second_server_flight']:.2f} |")
    p = r['per_sni']
    L += ['', f"Per SNI (Google full handshakes, >= {NMIN_SNI} flows in each period): {p['n_sni']} names; {p['n_visible']} with a visible server "
          f"flight (pre median >= 2,000 B), of which {p['n_visible_shrank_100']} shrank by >= 100 B (median {p['median_delta_shrank']:.0f} B, IQR "
          f"{p['iqr_delta_shrank'][0]:.0f} to {p['iqr_delta_shrank'][1]:.0f}); {p['n_at_ceiling']} at the 10-packet ceiling both times.", '',
          'Switch hour (UTC) of the 8 busiest shrinking SNIs: ' + '; '.join(f"{k} {v['switch_hour_utc']}" for k, v in p['switch'].items())]
    ne = r['natural_experiment']
    f2 = lambda v: '–' if v is None else f'{v:.2f}'  # noqa: E731
    L += ['', "Same-week natural experiment (12 Google W08 jumpers, full handshakes): recall of the app's flows that kept the old server-flight",
          f"size vs flows that shrank. Pooled: before (10-14 Feb) {ne['pooled']['pre']['recall']:.2f} (n {ne['pooled']['pre']['n']:,}); after (17-21 Feb), "
          f"old size {ne['pooled']['old']['recall']:.2f} (n {ne['pooled']['old']['n']:,}); after, shrunk {ne['pooled']['shrunk']['recall']:.2f} "
          f"(n {ne['pooled']['shrunk']['n']:,}).", '',
          '| app | pre median (B) | recall before | after, old size: n / recall | after, shrunk: n / recall |', '|---|---|---|---|---|']
    L += [f"| {a} | {v['pre_median']:.0f} | {v['recall_pre']:.2f} | {v['n_old']:,} / {f2(v['recall_old'])} | {v['n_shrunk']:,} / {f2(v['recall_shrunk'])} |"
          for a, v in ne['apps'].items()]
    se = r['sni_experiment']['pooled']
    L += ['', 'Same-app natural experiment by SNI (jumper apps, full handshakes): recall before -> after', '',
          '| SNI group | n before | recall before | n after | recall after |', '|---|---|---|---|---|']
    L += [f"| {g} | {v['n_pre']:,} | {f2(v['recall_pre'])} | {v['n_post']:,} | {f2(v['recall_post'])} |" for g, v in se.items()]
    pairs = {a: g for a, g in r['sni_experiment']['apps'].items()
             if all(k in g and g[k]['n_pre'] >= 100 and g[k]['n_post'] >= 100 for k in ('changed', 'unchanged'))}
    L += ['', 'Within the same app (apps with >= 100 flows to both SNI groups in both periods): recall before -> after', '',
          '| app | SNIs that changed | SNIs that did not change |', '|---|---|---|']
    L += [f"| {a} | {f2(g['changed']['recall_pre'])} -> {f2(g['changed']['recall_post'])} (n {g['changed']['n_post']:,}) | "
          f"{f2(g['unchanged']['recall_pre'])} -> {f2(g['unchanged']['recall_post'])} (n {g['unchanged']['n_post']:,}) |" for a, g in pairs.items()]
    L += ['', 'Inputs that moved most (jumper apps; standardized mean difference post - pre): full handshakes vs resumed (control)', '',
          '| input | SMD full | SMD resumed |', '|---|---|---|']
    L += [f"| {x['feature']} | {x['smd_full']:+.2f} | {x['smd_resumed']:+.2f} |" for x in r['input_shift']['top']]
    ss, ns = r['input_shift']['server_share_by_position'], r['input_shift']['mean_server_packets_in_10']
    L += ['', 'Share of flows whose packet k is a server packet (jumper apps); mean server packets among the first 10: '
          + ', '.join(f"{k} {v:.2f}" for k, v in ns.items()), '',
          '| | ' + ' | '.join(str(k) for k in range(1, 13)) + ' |', '|---' * 13 + '|']
    L += [f"| {nm} | " + ' | '.join(f'{v:.2f}' for v in vals) + ' |' for nm, vals in ss.items()]
    so = r['server_only']
    L += ['', 'Server-only packet sequence (jumper apps; client packets ignored): leading full-size (>= 1,000 B) server datagrams, the',
          'handshake flight (server bytes up to the first server packet < 1,000 B) and the k-th server packet size (median)', '',
          '| | n | leading full-size datagrams: median / mean / share >= 9 | handshake flight median / top modes (B) | server packet sizes k = 1..8 (median) |',
          '|---|---|---|---|---|']
    L += [f"| {nm} | {v['n']:,} | {v['lead_fullsize_median']:.0f} / {v['lead_fullsize_mean']:.2f} / {v['lead_fullsize_ge9']:.3f} | "
          f"{v['handshake_flight_median']:.0f} / {v['handshake_flight_modes']} | "
          + ', '.join('–' if x is None else f'{x:.0f}' for x in v['server_size_median_by_k']) + ' |' for nm, v in so.items()]
    L += ['', '| SNI | pre | post | change |', '|---|---|---|---|']
    L += [f"| {x['sni']} | {x['pre']:.0f} | {x['post']:.0f} | {x['delta']:+.0f} |" for x in p['rows']]
    os.makedirs(os.path.dirname(OUTT), exist_ok=True)
    open(OUTT, 'w').write('\n'.join(L) + '\n')
    open(OUTT.replace('.md', '.tex'), 'w').write(md_to_tex(L, 'scripts/anatomy/p8_feb17_why.py'))
    print('\n'.join(L[:24]))


NAME = {'Google full': 'Google, full handshake', 'Google resumed': 'Google, resumed', 'Cloudflare full': 'Cloudflare, full handshake'}


def figure(hourly):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'Google full': '#2a78d6', 'Google resumed': '#1baf7a', 'Cloudflare full': '#eb6834'}
    sty = {'Google full': '-', 'Google resumed': '--', 'Cloudflare full': ':'}   # legible without color (IMC '27)
    plt.rcParams.update({'font.size': 9, 'legend.fontsize': 9, 'font.family': 'DejaVu Sans'})   # IMC '27: printed size, >= 9 pt
    fig, ax = plt.subplots(figsize=(3.33, 2.6), dpi=300)
    for g, h in hourly.items():
        h = h[(h.index >= '2025-02-12') & (h.index < '2025-02-22')]
        ax.plot(h.index, h['median'], color=col[g], ls=sty[g], lw=1.6, label=NAME[g])
    ax.axvline(pd.Timestamp('2025-02-17 09:00'), color='#888888', lw=0.8, ls='--')
    ax.text(pd.Timestamp('2025-02-17 12:00'), 300, '17 Feb\n09:00 UTC', fontsize=9, color='#333333', va='bottom')
    ax.set_ylabel('median server bytes,\nfirst 10 packets', fontsize=9)
    ax.tick_params(labelsize=9)
    ax.set_xlabel('February 2025 (UTC)', fontsize=9)
    ax.set_ylim(0, None)
    ax.grid(axis='y', color='#e5e5e5', lw=0.6)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(loc='lower left', bbox_to_anchor=(-0.25, 1.0), ncol=1, frameon=False, fontsize=9, borderaxespad=0.2)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d'))
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUTF), exist_ok=True)
    fig.savefig(OUTF)
    flatten_png(OUTF)


def figure_from_json():
    """--fig_only: redraw the hourly figure from the stored hourly medians (no data pass)."""
    r = json.load(open(OUTJ))
    figure({g: pd.DataFrame.from_dict(v, orient='index').set_axis(pd.to_datetime(list(v)), axis=0) for g, v in r['hourly'].items()})


if __name__ == '__main__':
    figure_from_json() if '--fig_only' in sys.argv else main()
