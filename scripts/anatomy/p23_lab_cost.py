#!/usr/bin/env python
"""Lab cost model for MEDIC (N10 item b9): what the weekly label budgets of fig_repair / NUMBERS R1, R4 mean for a lab.

For each budget (K flows per session, S sessions per application per week, equal split, client x DST_ASN x day sessions with the
day -> week -> any-client widening ladder) the recording protocol is replayed exactly as the repair runs drew it (seed 0;
scripts/analysis/lab_labels.record_app, same RNG keys as lab_labels_grid.select and b1_repair.record) and every session is
described: flows obtained, widening level, distinct clients, days and client-days. The replay is checked against the logged
weekly totals of the repair runs (TLS points_dense_gpu per_recording_week_log; QUIC supply.json).

Device time: flows per minute of application use, measured per application on full CESNET-TLS-Year22 weeks (train + test,
every released flow): for each (SRC_IP, APP, day) the flows and the number of active 5-minute bins (a bin with at least one flow
start); app-use minutes = 5 x active bins (an upper bound on use time, so the rate is a lower bound). Per application the rate
is pooled over its client-days (sum of flows / sum of app-use minutes): most client-days hold one flow in one bin, so the
per-client-day median is degenerate (0.2 flows/min = 1 flow per 5-minute bin for most apps) and is kept only for reference. A session of n flows of app c then needs n / rate_c minutes of one device running c. CESNET-QUICEXT-25 has
no client addresses, so its device time uses the CESNET-TLS-Year22 median rate over applications (an assumption, flagged).

Cumulative bank = training-week rows (150 per application) + every recording up to the week before the last scored week.
Output: results/anatomy/paper/p23_lab_cost.json (one file).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
sys.path.insert(0, f'{ROOT}/scripts/analysis')
import lab_labels as LL  # noqa: E402  (read-only)

LLD = f'{ROOT}/results/critics_repro/lab_labels'
TLS_DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
QPD = f'{ROOT}/results/anatomy/quic/repair_pool'
OUT = f'{ROOT}/results/anatomy/paper/p23_lab_cost.json'
LIMITS = 'client+asn+day'
KMAX = 1_000_000
TLS_REC = list(range(17, 53))                 # recording weeks of the TLS repair runs (lag 1; FQ weeks 41-52)
TLS_CFG = [(5, 1), (25, 1), (100, 1), (1000, 1), (KMAX, 1), (1000, 4), (KMAX, 4)]
QUIC_CFG = [(5, 1), (25, 1), (100, 1), (KMAX, 1)]
RATE_WEEKS = (20, 30, 40)
N_SRC_PER_APP = 150
PID = 'all_equal_K{}_S{}_I1_L1_client-asn-day_none_shipped_gnone_mp_s0'


def q(a, ps=(10, 25, 50, 75, 90)):
    a = np.asarray(a, float)
    return {**{f'p{p}': float(np.percentile(a, p)) for p in ps}, 'mean': float(a.mean()), 'n': int(len(a))}


def session_stats(meta, rows):
    cl, dy = meta.client[rows], meta.day[rows]
    return dict(n=int(len(rows)), clients=int(len(np.unique(cl))), days=int(len(np.unique(dy))),
                client_days=int(len(np.unique(cl.astype(np.int64) * 100000000 + dy))))


def replay(meta_by_week, weeks, n_apps, K, S, rng_key):
    """Per-session records [week, app, level, n, clients, days, client_days] for one budget."""
    out = []
    for ui, u in enumerate(weeks):
        m = meta_by_week[u]
        for c in range(n_apps):
            rng = np.random.default_rng(rng_key(ui, u, c))
            pool = m.by_class.get(int(c))
            if pool is None or len(pool) == 0:
                continue
            # record_app logs sizes only; rerun the session loop through record_app once per app and split rows by session
            rows, lg = LL.record_app(m, c, K * S, S, LIMITS, rng)
            i = 0
            for s in lg['sessions']:
                if s['missing']:
                    continue
                r = rows[i:i + s['obtained']]
                i += s['obtained']
                out.append(dict(week=u, app=int(c), level=int(s['level']), **session_stats(m, r)))
    return out


def summarize(sess, weeks, n_apps, pool_per_week, last_rec, rate_by_app, rate_default, kind):
    df = pd.DataFrame(sess)
    wk = df.groupby('week')['n'].sum()
    used = df[df.week.isin([w for w in weeks if w <= last_rec])]
    rate = df.app.map(rate_by_app).fillna(rate_default) if rate_by_app is not None else pd.Series(rate_default, index=df.index)
    df['device_min'] = df.n / rate
    per_wk_dev_h = df.groupby('week')['device_min'].sum() / 60
    return dict(
        labels_per_week=float(wk.mean()),
        share_of_pool=float((wk / pd.Series(pool_per_week)).mean()),
        sessions_per_week=float(df.groupby('week').size().mean()),
        sessions_per_app_per_week=float(df.groupby('week').size().mean() / n_apps),
        flows_per_session=q(df.n),
        share_sessions_empty=float((df.n == 0).mean()),
        nonempty_sessions_per_app_per_week=float((df.n > 0).groupby(df.week).sum().mean() / n_apps),
        flows_per_nonempty_session=q(df.n[df.n > 0]),
        labels_per_app_per_week=q(df.groupby(['week', 'app'])['n'].sum()),
        share_sessions_level={str(k): float(v) for k, v in df.level.value_counts(normalize=True).sort_index().items()},
        share_sessions_one_client_one_day=float((df.client_days == 1).mean()),
        client_days_per_session=q(df.client_days),
        distinct_clients_per_session=q(df.clients),
        distinct_clients_per_nonempty_session=q(df.clients[df.n > 0]),
        client_days_per_nonempty_session=q(df.client_days[df.n > 0]),
        share_nonempty_sessions_one_client_one_day=float((df.client_days[df.n > 0] == 1).mean()),
        device_hours_per_week_at_1_flow_per_min=float(df.groupby('week')['n'].sum().mean() / 60),
        device_hours_per_week=float(per_wk_dev_h.mean()),
        device_minutes_per_session=q(df.device_min),
        device_rate_source=kind,
        bank_recordings_at_last_scored_week=int(used.n.sum()),
        bank_total_at_last_scored_week=int(used.n.sum() + N_SRC_PER_APP * n_apps),
    )


# ----------------------------------------------------------------------------- device rate (TLS, full weeks)
def tls_rates(label_map):
    per = []
    for w in RATE_WEEKS:
        parts = []
        for split in ('train', 'test'):
            t = pq.read_table(f'{TLS_DS}/WEEK-2022-{w:02d}/{split}.parquet', columns=['SRC_IP', 'APP', 'TIME_FIRST'])
            parts.append(t.to_pandas())
        d = pd.concat(parts, ignore_index=True)
        d = d[d.APP.isin(label_map)]
        tf = pd.to_datetime(d.TIME_FIRST)
        d['day'] = tf.dt.strftime('%Y%m%d').astype(np.int32)
        d['bin5'] = (tf.astype('int64') // (300 * 10**9)).astype(np.int64)
        d['hour'] = (tf.astype('int64') // (3600 * 10**9)).astype(np.int64)
        d['SRC_IP'] = d.SRC_IP.astype('category')
        d['APP'] = d.APP.astype('category')
        g = d.groupby(['APP', 'SRC_IP', 'day'], observed=True)
        cd = pd.DataFrame(dict(n=g.size(), bins=g['bin5'].nunique(), hours=g['hour'].nunique())).reset_index()
        cd['week'] = w
        per.append(cd[['APP', 'week', 'n', 'bins', 'hours']])
        print('rates week', w, 'flows', len(d), 'client-days', len(cd), flush=True)
    cd = pd.concat(per, ignore_index=True)
    cd['rate_min'] = cd.n / (5.0 * cd.bins)
    cd['rate_hour'] = cd.n / cd.hours
    by = cd.groupby('APP', observed=True)
    app = pd.DataFrame(dict(rate_min_median_cd=by.rate_min.median(), rate_min=by.n.sum() / (5.0 * by.bins.sum()),
                            rate_hour=by.n.sum() / by.hours.sum(), flows_per_client_day=by.n.median(),
                            flows_per_client_day_p90=by.n.quantile(0.9), minutes_per_client_day=by.bins.median() * 5,
                            client_days=by.size()))
    return app, cd


def main():
    res = {'doc': __doc__}
    names = sorted(json.load(open(f'{TLS_DS}/label_mapping.json')))      # label index = sorted order (data_utils.cesnet_labels)
    idx = {a: i for i, a in enumerate(names)}
    app, cd = tls_rates(set(names))
    c2rate = {idx[a]: float(app.rate_min[a]) for a in app.index}
    med_rate = float(app.rate_min.median())
    res['device_rate_tls'] = dict(
        weeks=list(RATE_WEEKS), n_apps=int(len(app)), n_client_days=int(len(cd)),
        rate_flows_per_min_of_use_per_app=q(app.rate_min), rate_flows_per_active_hour_per_app=q(app.rate_hour),
        rate_flows_per_min_median_client_day_per_app=q(app.rate_min_median_cd), flows_per_client_day_p90_per_app=q(app.flows_per_client_day_p90),
        flows_per_client_day_per_app=q(app.flows_per_client_day), minutes_of_use_per_client_day_per_app=q(app.minutes_per_client_day),
        all_client_days_rate_min=q(cd.rate_min), median_rate_used_as_default=med_rate)
    print('rate per app (flows/min of use):', res['device_rate_tls']['rate_flows_per_min_of_use_per_app'], flush=True)

    # ---- TLS replay
    meta = {}
    for u in TLS_REC:
        z = np.load(f'{LLD}/meta_full/WEEK-2022-{u:02d}.npz')
        meta[u] = LL.WeekMeta(f'{LLD}/meta_full/WEEK-2022-{u:02d}.npz', z['label'])
    n_tls = 180
    pool = {u: len(meta[u].labels) for u in TLS_REC}
    res['tls'] = dict(pool_rows_per_week=float(np.mean(list(pool.values()))),
                      released_flows_per_week_note='pool = 10% of the 30% test split = 3% of the released week', configs={})
    for K, S in TLS_CFG:
        sess = replay(meta, TLS_REC, n_tls, K, S, lambda ui, u, c: [0, u, int(c)])
        log = json.load(open(f'{LLD}/points_dense_gpu/{PID.format(K, S)}.json'))['per_recording_week_log']
        got = pd.DataFrame(sess).groupby('week')['n'].sum()
        bad = {u: (int(got.get(u, 0)), log[str(u)]['obtained']) for u in TLS_REC if int(got.get(u, 0)) != log[str(u)]['obtained']}
        assert not bad, f'TLS replay K{K} S{S} differs from the logged run: {bad}'
        s = summarize(sess, TLS_REC, n_tls, pool, 51, c2rate, med_rate, 'per-app median, CESNET-TLS-Year22 weeks 20/30/40')
        s['replay_matches_logged_run'] = True
        res['tls']['configs'][f'K{K}_S{S}'] = s
        print('TLS', K, S, {k: s[k] for k in ('labels_per_week', 'sessions_per_week', 'device_hours_per_week')},
              s['flows_per_session']['p50'], s['share_sessions_level'], flush=True)

    # ---- QUIC replay (b1_repair.record: rng [seed, ui, c] over the 30 forward weeks)
    r = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))
    fwd, nq = r['forward_weeks'], len(r['classes'])
    fq = json.load(open(f'{ROOT}/results/anatomy/quic/fq_weeks.json'))
    qmeta = {u: LL.WeekMeta(f'{QPD}/{u}_meta.npz', np.load(f'{QPD}/{u}.npz')['lab']) for u in fwd}
    qpool = {u: len(qmeta[u].labels) for u in fwd}
    sup = json.load(open(f'{ROOT}/results/anatomy/quic/repair/supply.json'))
    last_rec = fwd[fwd.index(fq[-1]) - 1]
    res['quic'] = dict(pool_rows_per_week=float(np.mean(list(qpool.values()))), client_note='client = TLS-extension fingerprint '
                       '(no client addresses): a "client" groups many devices; device time uses the TLS median rate', configs={})
    for K, S in QUIC_CFG:
        sess = replay(qmeta, fwd, nq, K, S, lambda ui, u, c: [0, ui, c])
        s = summarize(sess, fwd, nq, qpool, last_rec, None, med_rate, 'ASSUMED: CESNET-TLS-Year22 median rate over apps')
        if str(K) in sup:
            assert abs(s['labels_per_week'] - sup[str(K)]['labels_per_week']) < 1e-6, (K, s['labels_per_week'], sup[str(K)])
            s['replay_matches_supply_json'] = True
        res['quic']['configs'][f'K{K}_S{S}'] = s
        print('QUIC', K, S, s['labels_per_week'], s['flows_per_session']['p50'], s['share_sessions_level'], flush=True)

    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
