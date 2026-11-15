"""Independent audit of the CESNET-TLS-Year22 adobe-updater case (paper Sec. 5: "same clients and servers").

Own code (does not import c1_case_evidence / a2_jump_taxonomy). Re-derives from raw data:
  1. step: weekly F1 of the frozen week-16 model (10% inference sample), drop, BIC step (k=3) vs OLS ramp (k=2), step size.
  2. class (A2 pre-registered rules, re-implemented): W-week windows around t*, recall/precision Shapley split, emergent
     JA3 / DST_ASN (rho), cells U/C/E/B, matched (JA3, ASN) recall drop, same-source-IP recall, pre-vs-post packet-feature
     AUC against an adjacent-week null; sensitivity over W, rho.
  3. alternatives: label/volume drift (FP counts, flow volume), the 22 June artifact (step weeks, exposure from a11),
     a measurement change (flow end reason / duration of all other flows on the same days, full test split).
Inputs: results/critics_repro/lab_labels/meta_full, results/inference/cesnet_mm_repro_w16_vanilla, the TLS test parquet,
results/anatomy/a11_link_artifact.json (exposure). Output: results/anatomy/paper/p19_case_tls_adobe-updater.json.
Source IPs are hashed in memory only; JA3 shown as 8-hex prefixes.
"""
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
INF = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
OUT = f'{ROOT}/results/anatomy/paper/p19_case_tls_adobe-updater.json'
APP = 'adobe-updater'
L2I = json.load(open(f'{DS}/label_mapping.json'))
I2L = {v: k for k, v in L2I.items()}
C = L2I[APP]
SRC, WEEKS = 16, list(range(16, 53))
rng = np.random.default_rng(0)


def f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


# ---------- 1. weekly panel from the 10% sample ----------
wk = {}
for w in WEEKS:
    m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
    z = np.load(f'{INF}/WEEK-2022-{w:02d}.npz')
    lab, pred = m['label'], z['pred_labels']
    assert (z['true_labels'] == lab).all()
    a = lab == C
    wk[w] = dict(lab=lab, pred=pred, a=a, ja3=m['tls_ja3'], asn=m['dst_asn'], src=m['src_ip'], day=m['day'])
panel = []
for w in WEEKS:
    d = wk[w]
    tp = int(((d['pred'] == C) & d['a']).sum()); fn = int(d['a'].sum()) - tp; fp = int(((d['pred'] == C) & ~d['a']).sum())
    panel.append(dict(week=w, Ntrue=int(d['a'].sum()), TP=tp, FP=fp, n_rows=int(len(d['lab'])), F1=f1(tp, fp, fn),
                      R=tp / max(tp + fn, 1), P=tp / max(tp + fp, 1)))
pf = pd.DataFrame(panel).set_index('week')
fwd = pf.loc[17:52]
fwd = fwd[fwd.Ntrue >= 30]
ref = pf.loc[SRC, 'F1']
drop = ref - fwd.F1.min()
y, x = fwd.F1.to_numpy(), fwd.index.to_numpy().astype(float)
n = len(y)


def bic(sse, k):
    return n * np.log(sse / n) + k * np.log(n)


best = None
for c in range(1, n):
    sse = ((y[:c] - y[:c].mean()) ** 2).sum() + ((y[c:] - y[c:].mean()) ** 2).sum()
    if best is None or sse < best[0]:
        best = (sse, int(x[c]), y[:c].mean(), y[c:].mean())
coef = np.polyfit(x, y, 1)
sse_lin = ((y - np.polyval(coef, x)) ** 2).sum()
tstar = best[1]
step = dict(ref_F1_w16=ref, drop=drop, degraded=bool(drop > 0.15), n_weeks=n, step_week=tstar, step_pre=best[2],
            step_post=best[3], step_size=best[2] - best[3], bic_step=bic(best[0], 3), bic_ramp=bic(sse_lin, 2),
            step_wins=bool(bic(best[0], 3) < bic(sse_lin, 2)), gated=bool(best[2] - best[3] >= 0.10),
            in_artifact_weeks_25_26=tstar in (25, 26))
# leave-one-week-out stability of the changepoint and of the step decision
loo = []
for i in range(n):
    yy, xx = np.delete(y, i), np.delete(x, i)
    nn = len(yy)
    b = min((((yy[:c] - yy[:c].mean()) ** 2).sum() + ((yy[c:] - yy[c:].mean()) ** 2).sum(), int(xx[c])) for c in range(1, nn))
    sl = ((yy - np.polyval(np.polyfit(xx, yy, 1), xx)) ** 2).sum()
    loo.append((b[1], nn * np.log(b[0] / nn) + 3 * np.log(nn) < nn * np.log(sl / nn) + 2 * np.log(nn)))
step['loo_step_weeks'] = sorted(set(a for a, _ in loo))
step['loo_step_wins_all'] = bool(all(b for _, b in loo))
post_tail = pf.loc[tstar:52, 'F1']
step['post_F1_min_max'] = [float(post_tail.min()), float(post_tail.max())]


# ---------- 2. class under the A2 rules (re-implemented) ----------
def windows(W):
    pre = [w for w in range(tstar - W, tstar) if w >= 16]
    post = [w for w in range(tstar, tstar + W) if w <= 52]
    return pre, post


def pool(ws):
    lab = np.concatenate([wk[w]['lab'] for w in ws]); pred = np.concatenate([wk[w]['pred'] for w in ws])
    a = lab == C
    srcs = np.concatenate([wk[w]['src'] for w in ws])
    return dict(a=a, pred=pred, lab=lab, ja3=np.concatenate([wk[w]['ja3'] for w in ws])[a],
                asn=np.concatenate([wk[w]['asn'] for w in ws])[a], src=np.array([hash(s) for s in srcs[a]]),
                hit=(pred[a] == C), fp_true=lab[(pred == C) & ~a], n_rows=len(lab))


def prf(p):
    tp = int(p['hit'].sum()); fn = len(p['hit']) - tp; fp = len(p['fp_true'])
    return tp / max(tp + fn, 1), tp / max(tp + fp, 1)


def F(r, pp):
    return 2 * r * pp / max(r + pp, 1e-12)


def classify(W, rho=3.0, unseen=False):
    pre, post = windows(W)
    A, B = pool(pre), pool(post)
    Rp, Pp = prf(A); Rq, Pq = prf(B)
    dF1 = F(Rp, Pp) - F(Rq, Pq)
    prec = 0.5 * ((F(Rp, Pp) - F(Rp, Pq)) + (F(Rq, Pp) - F(Rq, Pq)))
    prec_share = prec / dF1 if dF1 > 0 else np.nan
    L_R = Rp - Rq

    def emergent(vpre, vpost):
        sp = pd.Series(vpre).value_counts(normalize=True); sq = pd.Series(vpost).value_counts(normalize=True)
        if unseen:
            return set(v for v in sq.index if v not in sp.index)
        return set(v for v, s in sq.items() if s >= rho * max(sp.get(v, 0.0), 0.002))
    ej, ea = emergent(A['ja3'], B['ja3']), emergent(A['asn'], B['asn'])
    nj = np.isin(B['ja3'], list(ej)); na = np.isin(B['asn'], list(ea))
    cells = {'U': ~nj & ~na, 'C': nj & ~na, 'E': ~nj & na, 'B': nj & na}
    contrib = {k: float(v.mean() * (Rp - B['hit'][v].mean())) if v.any() else 0.0 for k, v in cells.items()}
    share = {k: float(v.mean()) for k, v in cells.items()}
    sh = dict(client=(contrib['C'] + contrib['B'] / 2) / L_R, endpoint=(contrib['E'] + contrib['B'] / 2) / L_R,
              unchanged=contrib['U'] / L_R) if L_R > 0 else {}
    # matched (JA3, ASN) pairs inside U
    kp = pd.Series(list(zip(A['ja3'], A['asn']))); kq = pd.Series(list(zip(B['ja3'], B['asn'])))
    cp, cq = kp.value_counts(), kq.value_counts()
    common = [k for k in cp.index if cp[k] >= 20 and cq.get(k, 0) >= 20 and k[0] not in ej and k[1] not in ea]
    md = sum(cp[k] * (A['hit'][(kp == k).to_numpy()].mean() - B['hit'][(kq == k).to_numpy()].mean()) for k in common)
    md = md / sum(cp[k] for k in common) if common else np.nan
    pairs = [dict(ja3=k[0][:8], asn=int(k[1]), n_pre=int(cp[k]), n_post=int(cq[k]),
                  R_pre=float(A['hit'][(kp == k).to_numpy()].mean()), R_post=float(B['hit'][(kq == k).to_numpy()].mean()))
             for k in common]
    # same source IPs in both windows
    both = np.intersect1d(A['src'], B['src'])
    sa, sb = np.isin(A['src'], both), np.isin(B['src'], both)

    def top(v, k=4):
        s = pd.Series(v).value_counts()
        return [dict(key=(str(i)[:8] if isinstance(i, str) else int(i)), n=int(c), share=float(c / len(v))) for i, c in s.head(k).items()]

    def tvd(u, v):
        a, b = pd.Series(u).value_counts(normalize=True), pd.Series(v).value_counts(normalize=True)
        return float(0.5 * a.sub(b, fill_value=0).abs().sum())
    r = dict(W=W, rho=('unseen' if unseen else rho), pre=pre, post=post, n_app_pre=int(len(A['hit'])), n_app_post=int(len(B['hit'])),
             R_pre=Rp, R_post=Rq, P_pre=Pp, P_post=Pq, F1_pre=F(Rp, Pp), F1_post=F(Rq, Pq), dF1=dF1, prec_share=prec_share,
             L_R=L_R, FP_pre=int(len(A['fp_true'])), FP_post=int(len(B['fp_true'])),
             FP_per_1k_rows_pre=1e3 * len(A['fp_true']) / A['n_rows'], FP_per_1k_rows_post=1e3 * len(B['fp_true']) / B['n_rows'],
             emergent_ja3=[e[:8] for e in ej], emergent_asn=[int(e) for e in ea], post_cell_share=share, contrib=contrib, shares=sh,
             tvd_ja3=tvd(A['ja3'], B['ja3']), tvd_asn=tvd(A['asn'], B['asn']), top_ja3_pre=top(A['ja3']), top_ja3_post=top(B['ja3']),
             top_asn_pre=top(A['asn']), top_asn_post=top(B['asn']), matched_pairs=pairs, matched_drop=md,
             same_src_n=[int(sa.sum()), int(sb.sum())], same_src_R=[float(A['hit'][sa].mean()), float(B['hit'][sb].mean())],
             lost_to_post=[dict(app=I2L[int(k)], n=int(v)) for k, v in pd.Series(B['pred'][B['a']][~B['hit']]).value_counts().head(4).items()],
             fp_from_pre=[dict(app=I2L[int(k)], n=int(v)) for k, v in pd.Series(A['fp_true']).value_counts().head(4).items()],
             fp_from_post=[dict(app=I2L[int(k)], n=int(v)) for k, v in pd.Series(B['fp_true']).value_counts().head(4).items()])
    if prec_share >= 0.6:
        cls = 'collateral'
    elif L_R < 0.05:
        cls = 'unexplained'
    elif contrib['B'] / L_R >= 0.6:
        cls = 'mixed'
    elif max(sh.values()) >= 0.6:
        cls = {'client': 'client update', 'endpoint': 'server move', 'unchanged': 'same clients and servers (if server tests pass)'}[max(sh, key=sh.get)]
    else:
        cls = 'mixed/unexplained'
    r['class_rule'] = cls
    return r


cls_main = classify(3)
sens = [classify(W, rho) for W in (2, 3, 4) for rho in (2.0, 3.0, 5.0)] + [classify(3, unseen=True)]
sens_short = [dict(W=s['W'], rho=s['rho'], cls=s['class_rule'], unchanged=s['shares'].get('unchanged'), prec_share=s['prec_share'],
                   L_R=s['L_R'], matched_drop=s['matched_drop'], n=[s['n_app_pre'], s['n_app_post']]) for s in sens]


# ---------- 3. full test split (10x the sample): identities, packet-feature AUC, measurement-change control ----------
COLS = ['ID', 'APP', 'DST_ASN', 'TLS_JA3', 'TLS_SNI', 'TIME_FIRST', 'DURATION', 'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV',
        'PPI_ROUNDTRIPS', 'FLOW_ENDREASON_END', 'FLOW_ENDREASON_IDLE', 'FLAG_FIN', 'FLAG_FIN_REV', 'FLAG_RST_REV']
app_rows, ctrl_daily, feats = [], [], {}
for w in range(31, 39):
    df = pq.read_table(f'{DS}/WEEK-2022-{w:02d}/test.parquet', columns=COLS).to_pandas()
    df['day'] = df.TIME_FIRST.str[:10]
    isapp = (df.APP == APP).to_numpy()
    sub = df[isapp].copy(); sub['week'] = w
    app_rows.append(sub)
    # packet features for the AUC test (signed sizes, log IPT of the first 30 packets + flow stats)
    t = pq.read_table(f'{DS}/WEEK-2022-{w:02d}/test.parquet', columns=['APP', 'PPI_SIZES', 'PPI_DIRECTIONS', 'PPI_IPT'],
                      filters=[('APP', '==', APP)])
    assert t.num_rows == isapp.sum()
    sz = t['PPI_SIZES'].to_pylist(); dr = t['PPI_DIRECTIONS'].to_pylist(); ip = t['PPI_IPT'].to_pylist()
    X = np.zeros((t.num_rows, 60))
    for i, (s, d, q) in enumerate(zip(sz, dr, ip)):
        k = min(len(s), 30)
        X[i, :k] = np.array(s[:k]) * np.array(d[:k]); X[i, 30:30 + k] = np.log1p(np.array(q[:k]))
    fs = sub[['DURATION', 'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'PPI_ROUNDTRIPS']].to_numpy(float)
    feats[w] = np.c_[X, np.log1p(fs)]
    for i in range(4):
        sub[f'p{i}'] = X[:, i].astype(int)      # signed sizes of packets 1-4 (packet 4 = tail of the server's first flight)
    app_rows[-1] = sub
    # control: other flows, by group, per day
    df['grp'] = np.where(isapp, 'adobe-updater', np.where(df.DST_ASN == 16625, 'other_AS16625',
                                                           np.where(df.DST_ASN == 20940, 'other_AS20940', 'other_ASN')))
    g = df.groupby(['grp', 'day']).agg(n=('APP', 'size'), end_eof=('FLOW_ENDREASON_END', 'mean'), end_idle=('FLOW_ENDREASON_IDLE', 'mean'),
                                       dur_med=('DURATION', 'median'), fin_rev=('FLAG_FIN_REV', 'mean')).reset_index()
    ctrl_daily.append(g)
    # per-app end-reason share per week, for apps on other ASNs (how unusual is adobe's move?)
    pa_ = df.groupby('APP').agg(n=('APP', 'size'), eof=('FLOW_ENDREASON_END', 'mean'))
    pa_['week'] = w
    ctrl_daily.append(pa_.reset_index().assign(grp='per_app'))
    del t, df
ad = pd.concat(app_rows)
cd = pd.concat(ctrl_daily)
pre_w, post_w = windows(3)
P0, P1 = ad[ad.week.isin(pre_w)], ad[ad.week.isin(post_w)]


def shares(s, k=4, f=lambda v: v):
    v = s.value_counts(normalize=True)
    return [dict(key=f(i), share=float(c)) for i, c in v.head(k).items()]


full = dict(n_pre=len(P0), n_post=len(P1),
            ja3_pre=shares(P0.TLS_JA3, f=lambda v: v[:8]), ja3_post=shares(P1.TLS_JA3, f=lambda v: v[:8]),
            asn_pre=shares(P0.DST_ASN, f=int), asn_post=shares(P1.DST_ASN, f=int),
            sni_pre=shares(P0.TLS_SNI, 2), sni_post=shares(P1.TLS_SNI, 2),
            ja3_unseen_post_share=float((~P1.TLS_JA3.isin(set(P0.TLS_JA3))).mean()),
            asn_unseen_post_share=float((~P1.DST_ASN.isin(set(P0.DST_ASN))).mean()),
            tvd_ja3=float(0.5 * P0.TLS_JA3.value_counts(normalize=True).sub(P1.TLS_JA3.value_counts(normalize=True), fill_value=0).abs().sum()),
            tvd_asn=float(0.5 * P0.DST_ASN.value_counts(normalize=True).sub(P1.DST_ASN.value_counts(normalize=True), fill_value=0).abs().sum()),
            end_eof=[float(P0.FLOW_ENDREASON_END.mean()), float(P1.FLOW_ENDREASON_END.mean())],
            fin_rev=[float(P0.FLAG_FIN_REV.mean()), float(P1.FLAG_FIN_REV.mean())],
            rst_rev=[float(P0.FLAG_RST_REV.mean()), float(P1.FLAG_RST_REV.mean())],
            dur_median=[float(P0.DURATION.median()), float(P1.DURATION.median())],
            bytes_rev_median=[float(P0.BYTES_REV.median()), float(P1.BYTES_REV.median())],
            bytes_median=[float(P0.BYTES.median()), float(P1.BYTES.median())],
            weekly_flows={int(w): int((ad.week == w).sum()) for w in range(31, 39)})
# same dominant (JA3, ASN) pair, full split: end reason and duration
top = P0.groupby(['TLS_JA3', 'DST_ASN']).size().idxmax()
q0 = P0[(P0.TLS_JA3 == top[0]) & (P0.DST_ASN == top[1])]; q1 = P1[(P1.TLS_JA3 == top[0]) & (P1.DST_ASN == top[1])]
full['top_pair'] = dict(ja3=top[0][:8], asn=int(top[1]), n=[len(q0), len(q1)], end_eof=[float(q0.FLOW_ENDREASON_END.mean()), float(q1.FLOW_ENDREASON_END.mean())],
                        dur_median=[float(q0.DURATION.median()), float(q1.DURATION.median())])


def auc(a, b):
    a = a[rng.choice(len(a), min(len(a), 2000), replace=False)]; b = b[rng.choice(len(b), min(len(b), 2000), replace=False)]
    k = min(len(a), len(b)); a, b = a[:k], b[:k]
    X = np.r_[a, b]; yy = np.r_[np.zeros(k), np.ones(k)]
    return float(cross_val_score(HistGradientBoostingClassifier(max_iter=200), X, yy, cv=3, scoring='roc_auc').mean())


fe = lambda ws: np.concatenate([feats[w] for w in ws])
full['auc_pre_vs_post'] = auc(fe(pre_w), fe(post_w))
full['auc_null_prereg_W33_vs_W34'] = auc(feats[tstar - 2], feats[tstar - 1])   # contains the 25 Aug onset
full['auc_null_clean_W32_vs_W33'] = auc(feats[tstar - 3], feats[tstar - 2])
full['auc_null_clean_W31_vs_W32'] = auc(feats[31], feats[32])

# daily, 18 Aug - 4 Sep: adobe vs other flows on the same ASNs vs all other flows (measurement-change control)
dd = cd[cd.grp != 'per_app']
days = [d for d in sorted(dd.day.unique()) if '2022-08-18' <= d <= '2022-09-04']
daily = {g: [dict(day=d, **{k: (float(v) if k != 'n' else int(v)) for k, v in dd[(dd.grp == g) & (dd.day == d)][['n', 'end_eof', 'end_idle', 'dur_med', 'fin_rev']].iloc[0].items()})
             for d in days if ((dd.grp == g) & (dd.day == d)).any()] for g in ['adobe-updater', 'other_AS16625', 'other_AS20940', 'other_ASN']}


def change(g, a=('2022-08-18', '2022-08-24'), b=('2022-08-25', '2022-08-31')):
    x = dd[dd.grp == g]
    xa = x[(x.day >= a[0]) & (x.day <= a[1])]; xb = x[(x.day >= b[0]) & (x.day <= b[1])]
    wa = np.average(xa.end_eof, weights=xa.n); wb = np.average(xb.end_eof, weights=xb.n)
    return dict(n=[int(xa.n.sum()), int(xb.n.sum())], end_eof=[float(wa), float(wb)], delta=float(wb - wa))


meas = {g: change(g) for g in ['adobe-updater', 'other_AS16625', 'other_AS20940', 'other_ASN']}
# per-app weekly end-of-flow share change, pre window vs post window, apps with >= 300 flows in each window
pa = cd[cd.grp == 'per_app']
e0 = pa[pa.week.isin(pre_w)].groupby('APP').apply(lambda x: pd.Series(dict(n=x.n.sum(), eof=np.average(x.eof, weights=x.n))))
e1 = pa[pa.week.isin(post_w)].groupby('APP').apply(lambda x: pd.Series(dict(n=x.n.sum(), eof=np.average(x.eof, weights=x.n))))
e = e0.join(e1, lsuffix='_pre', rsuffix='_post').dropna()
e = e[(e.n_pre >= 300) & (e.n_post >= 300)]
e['d'] = e.eof_post - e.eof_pre
meas['per_app_eof_delta'] = dict(n_apps=int(len(e)), median=float(e.d.median()), adobe=float(e.loc[APP, 'd']),
                                 rank_of_adobe_by_abs=int((e.d.abs() >= abs(e.loc[APP, 'd'])).sum()),
                                 apps_abs_ge_0p2=[dict(app=i, d=float(v)) for i, v in e.d[e.d.abs() >= 0.2].sort_values().items()])

# daily recall from the sample around the onset
dr = []
for w in (34, 35):
    d = wk[w]
    dy = d['day'][d['a']]; hit = d['pred'][d['a']] == C
    for v in sorted(set(dy)):
        dr.append(dict(day=int(v), n=int((dy == v).sum()), recall=float(hit[dy == v].mean())))

# server first flight: packet-4 size within each (client hello, server segment) prefix, before vs after 24 Aug 19 UTC
ad['hr'] = ad.TIME_FIRST.str[:13]
ad['prefix'] = list(zip(ad.p0, ad.p1, ad.p2))
b0 = ad[(ad.hr >= '2022-08-15') & (ad.hr < '2022-08-24T18')]; b1 = ad[(ad.hr >= '2022-08-25') & (ad.hr < '2022-09-05')]
flight = []
for pre_ in b0.prefix.value_counts().head(5).index:
    for asn in (16625, 20940):
        u, v = b0[(b0.prefix == pre_) & (b0.DST_ASN == asn)].p3, b1[(b1.prefix == pre_) & (b1.DST_ASN == asn)].p3
        if len(u) >= 50 and len(v) >= 50:
            flight.append(dict(prefix=[int(x) for x in pre_], asn=asn, n=[len(u), len(v)], p4_mode_pre=int(u.mode()[0]),
                               p4_mode_post=int(v.mode()[0]), mode_delta=int(v.mode()[0] - u.mode()[0]),
                               share_at_mode=[float((u == u.mode()[0]).mean()), float((v == v.mode()[0]).mean())]))
old_modes = set(int(b0[b0.prefix == k].p3.mode()[0]) for k in b0.prefix.value_counts().head(5).index)
new_modes = set(m - 82 for m in old_modes)
hourly = []
for h in sorted(ad[(ad.hr >= '2022-08-24T12') & (ad.hr <= '2022-08-25T06')].hr.unique()):
    x = ad[ad.hr == h].p3
    hourly.append(dict(hour_utc=h, n=int(len(x)), share_old_flight=float(x.isin(old_modes).mean()), share_new_flight=float(x.isin(new_modes).mean())))
# recall in the 10% sample, old vs new flight size, W34-W35
smp = []
for w in (34, 35):
    d = wk[w]
    m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
    smp.append(pd.DataFrame(dict(ID=m['id'][d['a']], hit=(d['pred'][d['a']] == C))))
smp = pd.concat(smp).merge(ad[['ID', 'p3', 'hr']], on='ID', how='inner')
grp = np.where(smp.p3.isin(old_modes), 'old', np.where(smp.p3.isin(new_modes), 'new', 'other'))
smp['flight'] = grp
server_flight = dict(rule='packet 4 (server, end of first flight) modal size per (pkt1, pkt2, pkt3) prefix and ASN; pre = 15 Aug - 24 Aug 18 UTC, post = 25 Aug - 4 Sep',
                     per_prefix=flight, old_modes=sorted(old_modes), new_modes=sorted(new_modes), hourly=hourly,
                     sample_recall_by_flight={f'{per}_{k}': dict(n=int(sel.sum()), recall=float(smp.hit[sel].mean()) if sel.any() else None)
                                              for per, pm in (('before', smp.hr < '2022-08-24T18'), ('after', smp.hr >= '2022-08-25'))
                                              for k in ('old', 'new', 'other') for sel in [pm & (smp.flight == k)]})
expo = json.load(open(f'{ROOT}/results/anatomy/a11_link_artifact.json'))['exposure'].get(APP)

res = dict(app=APP, dataset='CESNET-TLS-Year22', script='scripts/anatomy/p19_case_tls_adobe-updater.py',
           note='sample = 10% inference sample (meta_full); full = whole test split (no predictions); JA3 as 8-hex prefix',
           weekly=panel, step=step, class_main=cls_main, sensitivity=sens_short, full_split=full,
           measurement_control=dict(windows='18-24 Aug vs 25-31 Aug 2022 (onset 25 Aug)', groups=meas, daily=daily),
           daily_recall_sample=dr, server_flight=server_flight, artifact=dict(exposure_a11=expo, step_week=tstar, in_weeks_25_26=tstar in (25, 26)))
json.dump(res, open(OUT, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps(dict(step=step, cls=cls_main['class_rule'], shares=cls_main['shares'], prec_share=cls_main['prec_share'],
                      md=cls_main['matched_drop'], same_src=cls_main['same_src_R'], sens=[(s['W'], s['rho'], s['cls']) for s in sens_short],
                      full={k: full[k] for k in ['n_pre', 'n_post', 'ja3_pre', 'ja3_post', 'asn_pre', 'asn_post', 'sni_post', 'ja3_unseen_post_share',
                                                  'asn_unseen_post_share', 'end_eof', 'fin_rev', 'dur_median', 'auc_pre_vs_post',
                                                  'auc_null_prereg_W33_vs_W34', 'auc_null_clean_W32_vs_W33', 'auc_null_clean_W31_vs_W32', 'top_pair']},
                      meas=meas, flight=server_flight), indent=0, default=str))
