#!/usr/bin/env python
"""P19 (adversarial audit, Sec. 5 case sentence): CESNET-TLS-Year22 xiaomi-tracking "moves to a new server network".

Independent re-derivation (own code; reads cached inputs only, not c1_case_evidence logic). Aggregates only: no IPs,
fingerprints as 8-hex prefixes.
  weekly     F1/R/P/Ntrue/FP of the frozen week-16 model, weeks 16-52 (10% inference sample = meta_full row order)
  fit        own step (one changepoint, 2 levels, k=3) vs OLS ramp (k=2) by Gaussian BIC on weekly F1 (Ntrue >= 30),
             forward weeks 17-52 and 16-52; BIC of every candidate changepoint
  a2         pre-registered A2 rules re-implemented (Shapley R/P split, emergent rho*max(p_pre, 0.002), cells U/C/E/B,
             shares, class) on the main windows W23-25 | W26-28 and variants: W 2/4, rho 2/5/unseen, dominance 0.5/0.7,
             artifact-free windows W22-24 | W27-29 (drops both 22-June weeks)
  cross      post recall by (fingerprint, ASN); recall of source-IP codes seen in both windows by ASN
  lost_to    predicted classes of the post flows
  daily      full test split (30% of flows; no predictions): n and ASN / fingerprint shares per day 13 Jun - 10 Jul;
             histogram-exact share (PPI_LEN < 30 flows whose PHIST total = PPI_LEN) and PPI_LEN = 30 share, per day x ASN;
             distinct destination IPs per window; SNIs. Daily recall from the 10% sample.
  artifact   exposure (A9 rule: exact share 15-21 Jun minus 23-29 Jun, from results/anatomy/a11_phist_exact.npz) and the
             pre-move variant (15-21 Jun minus 23-26 Jun); exact share of all other apps' flows on AS20940 before / after,
             to test whether "exact" is a property of the new server network rather than of the 22-June links.
Output: results/anatomy/paper/p19_case_tls_xiaomi-tracking.json
Run (login node, ~1 min): python scripts/anatomy/p19_case_tls_xiaomi-tracking.py
"""
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
INF = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
OUT = f'{ROOT}/results/anatomy/paper/p19_case_tls_xiaomi-tracking.json'
APP = 'xiaomi-tracking'
LM = json.load(open(f'{DS}/label_mapping.json'))
INV = {v: k for k, v in LM.items()}
C = LM[APP]
OLD_ASN, NEW_ASN = 8069, 20940
EPS, NMIN = 0.002, 100


def wk(w):
    return f'2022-W{w:02d}'


# ---------------- 10% sample with predictions ----------------
S = {}
for w in range(16, 53):
    m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
    z = np.load(f'{INF}/WEEK-2022-{w:02d}.npz')
    lab, pred = m['label'], z['pred_labels']
    assert (z['true_labels'] == lab).all()
    sel = lab == C
    fp = (pred == C) & ~sel
    S[w] = dict(pred=pred[sel], ja3=np.array([x[:8] for x in m['tls_ja3'][sel]]), asn=m['dst_asn'][sel],
                src=m['src_ip'][sel], day=m['day'][sel], fp=int(fp.sum()),
                fp_true=Counter(INV[int(x)] for x in lab[fp]))


def prf(tp, n, fp):
    r = tp / n if n else np.nan
    p = tp / (tp + fp) if tp + fp else np.nan
    f = 2 * r * p / (r + p) if (tp + fp) and n and (r + p) else 0.0
    return f, r, p


weekly = []
for w in range(16, 53):
    s = S[w]
    tp, n = int((s['pred'] == C).sum()), len(s['pred'])
    f, r, p = prf(tp, n, s['fp'])
    weekly.append(dict(week=wk(w), Ntrue=n, TP=tp, FP=s['fp'], F1=round(f, 4), R=round(r, 4),
                       P=None if np.isnan(p) else round(p, 4)))


# ---------------- step vs ramp ----------------
def fit(ws, y):
    ws, y = np.asarray(ws, float), np.asarray(y, float)
    n = len(y)
    bic = lambda rss, k: n * np.log(max(rss, 1e-12) / n) + k * np.log(n)
    A = np.c_[ws, np.ones(n)]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    rss_lin = float(((A @ coef - y) ** 2).sum())
    cands = {}
    for i in range(1, n):
        a, b = y[:i], y[i:]
        cands[int(ws[i])] = float(((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum())
    t = min(cands, key=cands.get)
    i = list(ws).index(t)
    return dict(n=n, step_week=wk(t), pre_level=round(float(y[:i].mean()), 4), post_level=round(float(y[i:].mean()), 4),
                step_size=round(float(y[:i].mean() - y[i:].mean()), 4), rss_step=round(cands[t], 5),
                rss_ramp=round(rss_lin, 5), bic_step=round(float(bic(cands[t], 3)), 2),
                bic_ramp=round(float(bic(rss_lin, 2)), 2), step_wins=bool(bic(cands[t], 3) < bic(rss_lin, 2)),
                bic_step_by_changepoint={wk(k): round(float(bic(v, 3)), 2) for k, v in cands.items()
                                         if 23 <= k <= 29})


ok = [r for r in weekly if r['Ntrue'] >= 30]
fits = {'forward_17_52': fit([int(r['week'][-2:]) for r in ok if r['week'] != '2022-W16'],
                             [r['F1'] for r in ok if r['week'] != '2022-W16']),
        'with_source_16_52': fit([int(r['week'][-2:]) for r in ok], [r['F1'] for r in ok])}
fwd = [r['F1'] for r in ok if r['week'] != '2022-W16']
fits['drop'] = round(weekly[0]['F1'] - min(fwd), 4)
fits['degraded'] = fits['drop'] > 0.15


# ---------------- A2 rules ----------------
def pool(ws):
    d = {k: np.concatenate([S[w][k] for w in ws]) for k in ('pred', 'ja3', 'asn', 'src')}
    d['fp'] = sum(S[w]['fp'] for w in ws)
    return d


def shares(x):
    v, c = np.unique(x, return_counts=True)
    return dict(zip(v.tolist(), (c / c.sum()).tolist()))


def a2(pre_w, post_w, rho=3.0, dom=0.6, unseen=False):
    pre, post = pool(pre_w), pool(post_w)
    npre, npost = len(pre['pred']), len(post['pred'])
    out = dict(pre=[wk(w) for w in pre_w], post=[wk(w) for w in post_w], n_pre=npre, n_post=npost)
    if min(npre, npost) < NMIN:
        out['cls'] = 'insufficient'
        return out
    hit_pre, hit_post = pre['pred'] == C, post['pred'] == C
    Fp, Rp, Pp = prf(hit_pre.sum(), npre, pre['fp'])
    Fq, Rq, Pq = prf(hit_post.sum(), npost, post['fp'])
    Pq_ = Pq if not np.isnan(Pq) else 0.0
    f = lambda r, p: 2 * r * p / (r + p) if r + p else 0.0
    dF = f(Rp, Pp) - f(Rq, Pq_)
    rec_part = 0.5 * ((f(Rp, Pp) - f(Rq, Pp)) + (f(Rp, Pq_) - f(Rq, Pq_)))
    prec_share = (dF - rec_part) / dF if dF else np.nan
    out.update(F1_pre=round(Fp, 4), F1_post=round(Fq, 4), R_pre=round(Rp, 4), R_post=round(Rq, 4), P_pre=round(Pp, 4),
               P_post=None if np.isnan(Pq) else round(Pq, 4), FP_pre=pre['fp'], FP_post=post['fp'],
               precision_share=round(prec_share, 4))

    def emergent(key):
        sp, sq = shares(pre[key]), shares(post[key])
        if unseen:
            return {v for v in sq if v not in sp}
        return {v for v, q in sq.items() if q >= rho * max(sp.get(v, 0.0), EPS)}
    ej, ea = emergent('ja3'), emergent('asn')
    cj, ca = np.isin(post['ja3'], list(ej)), np.isin(post['asn'], list(ea))
    LR = Rp - Rq
    cells = {}
    for k, msk in (('U', ~cj & ~ca), ('C', cj & ~ca), ('E', ~cj & ca), ('B', cj & ca)):
        n = int(msk.sum())
        rk = float(hit_post[msk].mean()) if n else 0.0
        cells[k] = dict(n=n, share=round(n / npost, 4), recall=round(rk, 4), contrib=round(n / npost * (Rp - rk), 4))
    out.update(emergent_fp=sorted(ej), emergent_asn=sorted(int(a) for a in ea), L_R=round(LR, 4), cells=cells)
    con = {k: v['contrib'] for k, v in cells.items()}
    sh = dict(client=(con['C'] + con['B'] / 2) / LR, endpoint=(con['E'] + con['B'] / 2) / LR, unchanged=con['U'] / LR,
              both=con['B'] / LR) if LR else {}
    out['shares'] = {k: round(v, 4) for k, v in sh.items()}
    if prec_share >= 0.6:
        cls = 'collateral'
    elif LR < 0.05:
        cls = 'unexplained'
    elif sh['both'] >= 0.6:
        cls = 'mixed'
    elif max(sh['client'], sh['endpoint'], sh['unchanged']) >= dom:
        top = max(('client', 'endpoint', 'unchanged'), key=lambda k: sh[k])
        cls = {'client': 'client update', 'endpoint': 'endpoint/server move',
               'unchanged': 'same clients and servers (needs AUC test)'}[top]
    elif sum(sh[k] >= 0.25 for k in ('client', 'endpoint')) >= 2:
        cls = 'mixed'
    else:
        cls = 'unexplained'
    out['cls'] = cls
    out['tvd_fp'] = round(0.5 * sum(abs(shares(pre['ja3']).get(v, 0) - shares(post['ja3']).get(v, 0))
                                    for v in set(pre['ja3']) | set(post['ja3'])), 4)
    out['tvd_asn'] = round(0.5 * sum(abs(shares(pre['asn']).get(v, 0) - shares(post['asn']).get(v, 0))
                                     for v in set(pre['asn']) | set(post['asn'])), 4)
    return out


R = lambda a, b: list(range(a, b + 1))
a2_out = dict(main=a2(R(23, 25), R(26, 28)))
a2_out['sensitivity'] = {
    'W2': a2(R(24, 25), R(26, 27)), 'W4': a2(R(22, 25), R(26, 29)),
    'rho2': a2(R(23, 25), R(26, 28), rho=2), 'rho5': a2(R(23, 25), R(26, 28), rho=5),
    'unseen_only': a2(R(23, 25), R(26, 28), unseen=True),
    'dom0.5': a2(R(23, 25), R(26, 28), dom=0.5), 'dom0.7': a2(R(23, 25), R(26, 28), dom=0.7),
    'artifact_free_W22-24_vs_W27-29': a2(R(22, 24), R(27, 29)),
    'late_post_W17-25_vs_W40-52': a2(R(17, 25), R(40, 52)),
}

# ---------------- cross tabs (main windows) ----------------
pre, post = pool(R(23, 25)), pool(R(26, 28))
cross = {}
for j in np.unique(post['ja3']):
    for a in np.unique(post['asn'][post['ja3'] == j]):
        msk = (post['ja3'] == j) & (post['asn'] == a)
        if msk.sum() >= 5:
            mp = (pre['ja3'] == j) & (pre['asn'] == a)
            cross[f'{j}|AS{a}'] = dict(n_post=int(msk.sum()), R_post=round(float((post['pred'][msk] == C).mean()), 4),
                                      n_pre=int(mp.sum()),
                                      R_pre=round(float((pre['pred'][mp] == C).mean()), 4) if mp.sum() else None)
both = np.intersect1d(np.unique(pre['src']), np.unique(post['src']))
mp, mq = np.isin(pre['src'], both), np.isin(post['src'], both)
same_src = dict(n_clients=int(len(both)), n_pre=int(mp.sum()), R_pre=round(float((pre['pred'][mp] == C).mean()), 4),
                pre_asn=shares(pre['asn'][mp]), n_post=int(mq.sum()),
                R_post=round(float((post['pred'][mq] == C).mean()), 4),
                post_asn={int(k): round(v, 4) for k, v in shares(post['asn'][mq]).items()},
                R_post_by_asn={int(a): dict(n=int(((post['asn'] == a) & mq).sum()),
                                            R=round(float((post['pred'][(post['asn'] == a) & mq] == C).mean()), 4))
                               for a in np.unique(post['asn'][mq])},
                n_clients_pre_on_old_and_post_on_new=int(len(np.intersect1d(
                    np.unique(pre['src'][pre['asn'] == OLD_ASN]), np.unique(post['src'][post['asn'] == NEW_ASN])))))
lost_to = {wnd: {INV[int(k)]: int(v) for k, v in Counter(d['pred'][d['pred'] != C]).most_common(6)}
           for wnd, d in (('pre', pre), ('post', post))}
collat_true = {wnd: dict(sum((S[w]['fp_true'] for w in ws), Counter()).most_common(5))
               for wnd, ws in (('pre', R(23, 25)), ('post', R(26, 28)))}

# daily recall (10% sample)
dd = pd.DataFrame(dict(day=np.concatenate([S[w]['day'] for w in R(24, 27)]),
                       hit=np.concatenate([S[w]['pred'] == C for w in R(24, 27)]),
                       asn=np.concatenate([S[w]['asn'] for w in R(24, 27)])))
daily_recall = {str(d): dict(n=int(len(g)), R=round(float(g.hit.mean()), 3),
                             share_new_asn=round(float((g.asn == NEW_ASN).mean()), 3))
                for d, g in dd.groupby('day')}

# ---------------- full test split (no predictions) ----------------
cols = ['DST_ASN', 'DST_IP', 'TLS_JA3', 'TLS_SNI', 'TIME_FIRST', 'PPI_LEN', 'PHIST_SRC_SIZES', 'PHIST_DST_SIZES',
        'BYTES_REV']


def hsum(col):
    return col.str.strip('[]').str.split(',', expand=True).astype(np.int64).sum(1).to_numpy()


T = []
for w in R(22, 29):
    t = pq.read_table(f'{DS}/WEEK-2022-{w:02d}/test.parquet', columns=cols, filters=[('APP', '=', APP)]).to_pandas()
    t['week'] = w
    T.append(t)
T = pd.concat(T, ignore_index=True)
T['day'] = pd.to_datetime(T['TIME_FIRST']).dt.strftime('%Y-%m-%d')
T['hour'] = pd.to_datetime(T['TIME_FIRST']).dt.strftime('%Y-%m-%d %H')
T['fp'] = T['TLS_JA3'].str[:8]
short = T['PPI_LEN'] < 30
T['exact'] = np.nan
T.loc[short, 'exact'] = (hsum(T.loc[short, 'PHIST_SRC_SIZES']) + hsum(T.loc[short, 'PHIST_DST_SIZES'])
                         == T.loc[short, 'PPI_LEN'].to_numpy()).astype(float)
T['len30'] = (T['PPI_LEN'] == 30).astype(float)
daily_full = {}
for d, g in T.groupby('day'):
    if not ('2022-06-13' <= d <= '2022-07-10'):
        continue
    daily_full[d] = dict(n=int(len(g)), share_AS8069=round(float((g.DST_ASN == OLD_ASN).mean()), 3),
                         share_AS20940=round(float((g.DST_ASN == NEW_ASN).mean()), 3),
                         share_fp_c67e9dc2=round(float((g.fp == 'c67e9dc2').mean()), 3),
                         len30=round(float(g.len30.mean()), 3),
                         exact_by_asn={int(a): dict(n_short=int(h.exact.notna().sum()),
                                                    exact=round(float(h.exact.mean()), 3) if h.exact.notna().any() else None)
                                       for a, h in g.groupby('DST_ASN') if len(h) >= 20})
hourly_switch = {h: dict(n=int(len(g)), share_AS20940=round(float((g.DST_ASN == NEW_ASN).mean()), 3))
                 for h, g in T[T.day.isin(['2022-06-26', '2022-06-27', '2022-06-28'])].groupby('hour')}
wf = lambda ws: T[T.week.isin(ws)]
full = dict(n_by_week={wk(w): int((T.week == w).sum()) for w in R(22, 29)},
            sni_by_week={wk(w): dict(Counter(T.loc[T.week == w, 'TLS_SNI']).most_common(3)) for w in R(22, 29)},
            asn_by_week={wk(w): {int(k): round(v, 4) for k, v in
                                 T.loc[T.week == w, 'DST_ASN'].value_counts(normalize=True).head(4).items()}
                         for w in R(22, 29)},
            fp_by_window={k: {j: round(v, 4) for j, v in wf(ws).fp.value_counts(normalize=True).head(5).items()}
                          for k, ws in (('pre_W23-25', R(23, 25)), ('post_W26-28', R(26, 28)))},
            n_dst_ip={k: dict(by_asn={int(a): int(g.DST_IP.nunique()) for a, g in wf(ws).groupby('DST_ASN')})
                      for k, ws in (('pre_W23-25', R(23, 25)), ('post_W26-28', R(26, 28)))},
            dst_ip_overlap_pre_post=int(len(set(wf(R(23, 25)).DST_IP) & set(wf(R(26, 28)).DST_IP))),
            fp_new_on_asn={int(a): int(n) for a, n in T[(T.fp == 'c67e9dc2') & T.week.isin(R(26, 28))]
                           .DST_ASN.value_counts().items()},
            old_fp_post_on_new_asn_share=round(float(
                (wf(R(26, 28)).fp.isin(['9b02ebd3', 'd8c87b9b']) & (wf(R(26, 28)).DST_ASN == NEW_ASN)).mean()), 4),
            bytes_rev_median={k: {int(a): float(g.BYTES_REV.median()) for a, g in wf(ws).groupby('DST_ASN') if len(g) >= 50}
                              for k, ws in (('pre_W23-25', R(23, 25)), ('post_W26-28', R(26, 28)))})

# ---------------- 22 June artifact exposure ----------------
e = np.load(f'{ROOT}/results/anatomy/a11_phist_exact.npz')
days = list(e['days'])
i22 = days.index('2022-06-22')
sh = lambda a, b: e['exact'][a:b, C].sum() / e['n'][a:b, C].sum()
artifact = dict(
    rule='exact share (PHIST total == PPI_LEN among PPI_LEN < 30 flows), a11 cache, all flows of the day files',
    exact_15_21=round(float(sh(0, i22)), 4), exact_23_26=round(float(sh(i22 + 1, days.index('2022-06-27'))), 4),
    exact_27_29=round(float(sh(days.index('2022-06-27'), len(days))), 4),
    n_short_15_21=int(e['n'][:i22, C].sum()), n_short_23_26=int(e['n'][i22 + 1:days.index('2022-06-27'), C].sum()),
    n_short_27_29=int(e['n'][days.index('2022-06-27'):, C].sum()))
artifact['exposure_A9_rule_15-21_minus_23-29'] = round(
    float(sh(0, i22) - e['exact'][i22 + 1:, C].sum() / e['n'][i22 + 1:, C].sum()), 4)
artifact['exposure_premove_15-21_minus_23-26'] = round(artifact['exact_15_21'] - artifact['exact_23_26'], 4)
# other apps on the new server network: is "exact" a property of AS20940 flows, independent of 22 June?
oth = []
for w in (24, 26):
    t = pq.read_table(f'{DS}/WEEK-2022-{w:02d}/test.parquet', columns=['APP', 'PPI_LEN', 'PHIST_SRC_SIZES',
                      'PHIST_DST_SIZES', 'TIME_FIRST'], filters=[('DST_ASN', '=', NEW_ASN), ('PPI_LEN', '<', 30)]).to_pandas()
    t = t[t.APP != APP]
    t['exact'] = hsum(t['PHIST_SRC_SIZES']) + hsum(t['PHIST_DST_SIZES']) == t['PPI_LEN'].to_numpy()
    t['week'] = w
    oth.append(t)
oth = pd.concat(oth)
artifact['other_apps_on_AS20940_exact'] = {wk(w): dict(n_short=int((oth.week == w).sum()),
                                                       exact=round(float(oth.exact[oth.week == w].mean()), 4))
                                           for w in (24, 26)}
artifact['xiaomi_exact_by_asn_post_W26-28'] = {int(a): dict(n_short=int(g.exact.notna().sum()),
                                                            exact=round(float(g.exact.mean()), 4))
                                               for a, g in wf(R(26, 28)).groupby('DST_ASN') if g.exact.notna().sum() >= 20}
a11 = json.load(open(f'{ROOT}/results/anatomy/a11_link_artifact.json'))
artifact['stored_a11_exposure'] = a11.get('exposure', {}).get(APP)

res = dict(app=APP, dataset='CESNET-TLS-Year22', cls=C, model='frozen week-16 (cesnet_mm_repro_w16_vanilla)',
           script='scripts/anatomy/p19_case_tls_xiaomi-tracking.py',
           note='weekly/fit/a2/cross/lost_to/daily_recall: 10% inference sample (meta_full); daily_full/full: full test '
                'split of the app (APP label), no predictions; artifact: a11 cache (day files) + test split for AS20940',
           weekly=weekly, fit=fits, a2=a2_out, cross_fp_asn_post=cross, same_source_ip=same_src, lost_to=lost_to,
           collateral_true_classes=collat_true, daily_recall=daily_recall, daily_full=daily_full,
           hourly_switch=hourly_switch, full=full, artifact=artifact)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps(dict(fit=fits, main=a2_out['main'], sens={k: (v.get('cls'), v.get('shares')) for k, v in
                                                            a2_out['sensitivity'].items()},
                      same_src=same_src, artifact=artifact, lost_to=lost_to), indent=1, default=str))
