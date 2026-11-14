"""Independent audit of the TLS nvidiagfe-services case (paper Sec. 5: "a temporary dip because other applications' flows
are assigned to it"). Own code; reads only the frozen week-16 inference npz, meta_full (row-aligned metadata) and the raw
test parquet. Does not import c1_case_evidence.py.

Outputs results/anatomy/paper/p19_case_tls_nvidiagfe-services.json (aggregates only; no IP or JA3 strings).
Usage: python scripts/anatomy/p19_case_tls_nvidiagfe-services.py   (~1 min, CPU)
"""
import collections
import json
import os

import numpy as np
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
INF = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
OUT = f'{ROOT}/results/anatomy/paper/p19_case_tls_nvidiagfe-services.json'
APP, OTHER = 'nvidiagfe-services', 'outlook'
LM = json.load(open(f'{DS}/label_mapping.json'))
INV = {v: k for k, v in LM.items()}
A, O = LM[APP], LM[OTHER]
SRC, WEEKS = 16, range(16, 53)
PARQ_WEEKS = range(19, 31)
AKAMAI = {16625, 20940}


def wk(w):
    z = np.load(f'{INF}/WEEK-2022-{w:02d}.npz')
    return z['true_labels'].astype(int), z['pred_labels'].astype(int)


def meta(w):
    m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
    return {k: m[k] for k in ('id', 'src_ip', 'tls_ja3', 'dst_asn', 'day', 'label')}


def prf(tp, fp, fn):
    r = tp / (tp + fn) if tp + fn else np.nan
    p = tp / (tp + fp) if tp + fp else np.nan
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    return f, r, p


# ---------- 1. weekly panel ----------
weekly, cache = {}, {}
for w in WEEKS:
    t, p = wk(w)
    cache[w] = (t, p)
    tp, fp, fn = int(((t == A) & (p == A)).sum()), int(((t != A) & (p == A)).sum()), int(((t == A) & (p != A)).sum())
    f, r, pr = prf(tp, fp, fn)
    fpsrc = collections.Counter(INV[k] for k in t[(p == A) & (t != A)].tolist())
    weekly[w] = dict(n_rows=int(t.size), ntrue=int((t == A).sum()), tp=tp, fp=fp, fn=fn, f1=f, recall=r, precision=pr,
                     fp_from_outlook=fpsrc.get(OTHER, 0), fp_top3=fpsrc.most_common(3),
                     app_share_of_rows=float((t == A).mean()), outlook_n=int((t == O).sum()),
                     outlook_recall=float(((t == O) & (p == O)).sum() / max((t == O).sum(), 1)))


# ---------- 2. step vs ramp (own implementation of the protocol rule) ----------
def bic(sse, n, k):
    return n * np.log(max(sse, 1e-12) / n) + k * np.log(n)


def fit(ws):
    ws = [w for w in ws if weekly[w]['ntrue'] >= 30]
    x = np.array(ws, float)
    y = np.array([weekly[w]['f1'] for w in ws])
    n = len(y)
    best = None
    for i in range(2, n - 2):
        sse = ((y[:i] - y[:i].mean()) ** 2).sum() + ((y[i:] - y[i:].mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, int(x[i]), y[:i].mean(), y[i:].mean())
    coef = np.polyfit(x, y, 1)
    sse_lin = float(((y - np.polyval(coef, x)) ** 2).sum())
    sse, sw, pre, post = best
    ref = weekly[SRC]['f1']
    step_wins = bool(bic(sse, n, 3) < bic(sse_lin, n, 2))
    return dict(weeks=[int(ws[0]), int(ws[-1])], n_weeks=n, drop=float(ref - y.min()), min_week=int(x[y.argmin()]),
                degraded=bool(ref - y.min() > 0.15), step_week=sw, step_pre=float(pre), step_post=float(post),
                bic_step=float(bic(sse, n, 3)), bic_ramp=float(bic(sse_lin, n, 2)), step_wins_bic=step_wins,
                fitted_loss=float(pre - post), paper_step=bool(step_wins and pre - post >= 0.10))


fits = {'protocol_17_52': fit(range(17, 53)),
        'no_W50_episode_17_49': fit(range(17, 50)),
        'no_artifact_weeks_25_26': fit([w for w in range(17, 53) if w not in (25, 26)]),
        'dip_only_17_36': fit(range(17, 37)),
        'pre_dip_and_onset_17_27': fit(range(17, 28))}


# ---------- 3. A2-style class at the dip onset (windows pooled) ----------
def window_stats(pre_w, post_w):
    def pool(ws):
        tp = sum(weekly[w]['tp'] for w in ws); fp = sum(weekly[w]['fp'] for w in ws); fn = sum(weekly[w]['fn'] for w in ws)
        return tp, fp, fn
    (a, b, c), (d, e, g) = pool(pre_w), pool(post_w)
    f0, r0, p0 = prf(a, b, c)
    f1, r1, p1 = prf(d, e, g)
    # Shapley split of dF1 between recall and precision
    def F(r, p):
        return 2 * r * p / (r + p)
    dF = F(r0, p0) - F(r1, p1)
    dR = 0.5 * ((F(r0, p0) - F(r1, p0)) + (F(r0, p1) - F(r1, p1)))
    dP = dF - dR
    ms = {w: meta(w) for w in set(pre_w) | set(post_w)}

    def own(ws, key):
        v = np.concatenate([ms[w][key][ms[w]['label'] == A] for w in ws])
        return collections.Counter(v.tolist())
    out = dict(pre=list(pre_w), post=list(post_w), n_app_pre=a + c, n_app_post=d + g, f1=[f0, f1], recall=[r0, r1],
               precision=[p0, p1], dF1=dF, precision_share=float(dP / dF) if dF else np.nan,
               recall_loss=float(r0 - r1), fp=[b, e])
    for key in ('tls_ja3', 'dst_asn'):
        cp, cq = own(pre_w, key), own(post_w, key)
        npre, npost = sum(cp.values()), sum(cq.values())
        keys = set(cp) | set(cq)
        tvd = 0.5 * sum(abs(cp[k] / npre - cq[k] / npost) for k in keys)
        emerg = sum(cq[k] for k in cq if cq[k] / npost >= 3 * max(cp[k] / npre, 0.002)) / npost
        top = cp.most_common(1)[0][0]
        out[key] = dict(tvd=float(tvd), emergent_share_post=float(emerg), dominant_share=[cp[top] / npre, cq[top] / npost],
                        n_values=[len(cp), len(cq)])
    out['class_A2'] = ('insufficient' if min(a + c, d + g) < 100 else
                       'collateral' if out['precision_share'] >= 0.6 else 'not collateral (see recall cells)')
    return out


windows = {}
for t0 in (22, 23, 24):
    for W in (2, 3, 4):
        windows[f't{t0}_W{W}'] = window_stats(range(t0 - W, t0), range(t0, t0 + W))
windows['dip_W23_27_vs_W18_21'] = window_stats(range(18, 22), range(23, 28))
windows['recovery_W29_32_vs_W23_27'] = window_stats(range(23, 28), range(29, 33))

# ---------- 4. who lands in the class: outlook flows (meta + raw parquet) ----------
fp_by_app_dip = collections.Counter()
for w in range(22, 29):
    t, p = cache[w]
    fp_by_app_dip.update(INV[k] for k in t[(p == A) & (t != A)].tolist())
fp_total_dip = sum(fp_by_app_dip.values())

daily = collections.defaultdict(lambda: [0, 0, 0])  # day -> [outlook->nv, outlook n, app n]
out_fp = {}
for w in range(19, 31):
    t, p = cache[w]
    m = meta(w)
    assert (m['label'] == t).all()
    fpo = (t == O) & (p == A)
    src = m['src_ip'][fpo]
    own_ja3 = collections.Counter(m['tls_ja3'][t == A].tolist()).most_common(1)[0][0]
    asn = collections.Counter(m['dst_asn'][fpo].tolist())
    oak = (t == O) & np.isin(m['dst_asn'], list(AKAMAI))
    out_fp[w] = dict(n=int(fpo.sum()), n_src_codes=len(set(src.tolist())),
                     top_src_share=(collections.Counter(src.tolist()).most_common(1)[0][1] / len(src)) if len(src) else None,
                     asn_top=asn.most_common(3),
                     share_with_app_dominant_ja3=float((m['tls_ja3'][fpo] == own_ja3).mean()) if fpo.any() else None,
                     outlook_akamai_n=int(oak.sum()), outlook_akamai_to_app=float((p[oak] == A).mean()) if oak.any() else None)
    for d in np.unique(m['day']):
        sel = m['day'] == d
        daily[int(d)][0] += int((fpo & sel).sum()); daily[int(d)][1] += int(((t == O) & sel).sum())
        daily[int(d)][2] += int(((t == A) & sel).sum())

# raw parquet: SNI, hour of onset / end, on-link (exact histogram) share
sni_fp, sni_akamai_week, hourly_fp, own_sni, own_exact = collections.Counter(), {}, collections.Counter(), {}, {}
exact_fp_by_period = {'before_22jun': [0, 0], 'after_22jun': [0, 0]}
outlook_short_exact = {'15-21jun': [0, 0], '23-29jun': [0, 0]}
app_short_exact = {'15-21jun': [0, 0], '23-29jun': [0, 0]}


def hsum(s):
    return np.array([sum(json.loads(x)) for x in s])


for w in PARQ_WEEKS:
    t, p = cache[w]
    m = meta(w)
    idpred = dict(zip(m['id'].tolist(), p.tolist()))
    tb = pq.read_table(f'{DS}/WEEK-2022-{w:02d}/test.parquet',
                       columns=['ID', 'APP', 'TLS_SNI', 'DST_ASN', 'PPI_LEN', 'PHIST_SRC_SIZES', 'PHIST_DST_SIZES',
                                'TIME_FIRST'], filters=[('APP', 'in', [OTHER, APP])]).to_pandas()
    tb = tb[tb['ID'].isin(idpred)]
    tb['pred'] = tb['ID'].map(idpred)
    tb['exact'] = (tb['PPI_LEN'] < 30) & ((hsum(tb['PHIST_SRC_SIZES']) + hsum(tb['PHIST_DST_SIZES'])) == tb['PPI_LEN'])
    tb['date'] = tb['TIME_FIRST'].str[:10]
    fp = tb[(tb['APP'] == OTHER) & (tb['pred'] == A)]
    sni_fp.update(fp['TLS_SNI'].tolist())
    for h in fp['TIME_FIRST'].str[:13].tolist():
        hourly_fp[h] += 1
    ak = tb[(tb['APP'] == OTHER) & tb['DST_ASN'].isin(AKAMAI)]
    sni_akamai_week[w] = dict(n=len(ak), top=collections.Counter(ak['TLS_SNI'].tolist()).most_common(3),
                              to_app_by_sni={s: [int(len(g)), float((g['pred'] == A).mean())]
                                             for s, g in ak.groupby('TLS_SNI') if len(g) >= 30})
    own = tb[tb['APP'] == APP]
    own_sni[w] = dict(n=len(own), top=collections.Counter(own['TLS_SNI'].tolist()).most_common(2))
    for per, sel in (('before_22jun', fp['date'] < '2022-06-22'), ('after_22jun', fp['date'] > '2022-06-22')):
        exact_fp_by_period[per][0] += int(fp.loc[sel, 'exact'].sum()); exact_fp_by_period[per][1] += int(sel.sum())
    for name, frame, acc in ((OTHER, tb[tb['APP'] == OTHER], outlook_short_exact), (APP, own, app_short_exact)):
        short = frame[frame['PPI_LEN'] < 30]
        for per, lo, hi in (('15-21jun', '2022-06-15', '2022-06-21'), ('23-29jun', '2022-06-23', '2022-06-29')):
            s = short[(short['date'] >= lo) & (short['date'] <= hi)]
            acc[per][0] += int(s['exact'].sum()); acc[per][1] += len(s)


def share(x):
    return x[0] / x[1] if x[1] else None


exposure = {APP: (share(app_short_exact['15-21jun']) or 0) - (share(app_short_exact['23-29jun']) or 0),
            OTHER: (share(outlook_short_exact['15-21jun']) or 0) - (share(outlook_short_exact['23-29jun']) or 0),
            'counts_app': app_short_exact, 'counts_outlook': outlook_short_exact,
            'rule': 'share of PPI_LEN<30 flows whose histogram total = PPI_LEN, 15-21 June minus 23-29 June'}
onset_end_hours = {d: {h: c for h, c in sorted(hourly_fp.items()) if h.startswith(d)}
                   for d in ('2022-06-02', '2022-06-03', '2022-07-10', '2022-07-11', '2022-07-12')}

res = dict(app=APP, dataset='CESNET-TLS-Year22', model='frozen week-16 (cesnet_mm_repro_w16_vanilla), 10% test sample',
           weekly=weekly, step_fits=fits, windows=windows,
           collateral=dict(fp_by_app_W22_28=fp_by_app_dip.most_common(10), fp_total_W22_28=fp_total_dip,
                           outlook_share_of_fp=fp_by_app_dip[OTHER] / fp_total_dip, outlook_fp_weekly=out_fp,
                           outlook_fp_sni=sni_fp.most_common(8), outlook_fp_hourly_onset_end=onset_end_hours,
                           outlook_akamai_by_week=sni_akamai_week,
                           outlook_fp_exact_hist=dict(exact_fp_by_period,
                                                      note='exact = histogram rebuilt from sequence (on the 3 links before 22 June)')),
           daily={str(d): v for d, v in sorted(daily.items())},
           own_flows_sni=own_sni, exposure=exposure)


def conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    raise TypeError(type(o))


os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, 'w'), indent=1, default=conv)
print('wrote', OUT)
