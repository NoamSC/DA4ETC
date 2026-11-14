"""Independent audit of the chrome-remotedesktop (CESNET-TLS-Year22) case claim: "changes with the same clients and servers".

Own code (does not import c1_case_evidence / a2_jump_taxonomy logic). Inputs, read-only:
- results/inference/cesnet_mm_repro_w16_vanilla/WEEK-2022-NN.npz   frozen week-16 model on the 10% test sample
- results/critics_repro/lab_labels/meta_full/WEEK-2022-NN.npz      row-aligned metadata (id, src_ip, ja3, dst_asn, day)
- /home/anatbr/dataset/CESNET-TLS-Year22_v2/WEEK-2022-NN/test.parquet   raw flows (full test split, joined by ID)
- results/anatomy/a11_link_artifact.json                             22 June artifact exposure (A9)
Output: results/anatomy/paper/p19_case_tls_chrome-remotedesktop.json (aggregates only; JA3 as 8-char prefixes, no IPs).
"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
DATA = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
INF = f'{ROOT}/results/inference/cesnet_mm_repro_w16_vanilla'
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
OUT = f'{ROOT}/results/anatomy/paper/p19_case_tls_chrome-remotedesktop.json'
APP = 'chrome-remotedesktop'
LM = json.load(open(f'{DATA}/label_mapping.json'))
INV = {v: k for k, v in LM.items()}
C = LM[APP]
WEEKS = list(range(16, 53))
RNG = np.random.default_rng(0)


def prf(t, p, c=C):
    tp = int(((t == c) & (p == c)).sum()); nt = int((t == c).sum()); npd = int((p == c).sum())
    r = tp / nt if nt else np.nan; pr = tp / npd if npd else np.nan
    f = 2 * tp / (nt + npd) if nt + npd else np.nan
    return dict(n_true=nt, n_pred=npd, tp=tp, F1=f, R=r, P=pr)


def f1rp(r, p):
    return 2 * r * p / (r + p) if r + p > 0 else 0.0


# ---------------- load sample rows (predictions + metadata) ----------------
S = {}
for w in WEEKS:
    z = np.load(f'{INF}/WEEK-2022-{w:02d}.npz')
    m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
    t, p = z['true_labels'].astype(int), z['pred_labels'].astype(int)
    assert (m['label'] == t).all()
    keep = (t == C) | (p == C)
    S[w] = dict(t=t[keep], p=p[keep], id=m['id'][keep], ja3=m['tls_ja3'][keep], asn=m['dst_asn'][keep],
                src=m['src_ip'][keep], day=m['day'][keep], ntot=len(t))
weekly = [dict(week=w, **prf(S[w]['t'], S[w]['p'])) for w in WEEKS]

# ---------------- step vs ramp (own implementation of the stated rule) ----------------
def fits(ws, ys):
    x, y = np.asarray(ws, float), np.asarray(ys, float); n = len(y)
    best = None
    for i in range(2, n - 2):
        a, b = y[:i].mean(), y[i:].mean()
        sse = ((y[:i] - a) ** 2).sum() + ((y[i:] - b) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, int(x[i]), a, b)
    A = np.vstack([x, np.ones(n)]).T
    sse_lin = float(((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2).sum())
    bic = lambda s, k: n * np.log(max(s, 1e-12) / n) + k * np.log(n)
    # two changepoints (step down then partial recovery): still discrete
    best2 = None
    for i in range(2, n - 4):
        for j in range(i + 2, n - 2):
            segs = [y[:i], y[i:j], y[j:]]
            sse = sum(((s - s.mean()) ** 2).sum() for s in segs)
            if best2 is None or sse < best2[0]:
                best2 = (sse, int(x[i]), int(x[j]), [float(s.mean()) for s in segs])
    return dict(n_weeks=n, step_week=best[1], step_pre=float(best[2]), step_post=float(best[3]),
                step_size=float(best[2] - best[3]), sse_step=float(best[0]), sse_lin=sse_lin,
                bic_step=float(bic(best[0], 3)), bic_lin=float(bic(sse_lin, 2)),
                step_wins=bool(bic(best[0], 3) < bic(sse_lin, 2)),
                two_step=dict(weeks=[best2[1], best2[2]], levels=best2[3], bic=float(bic(best2[0], 5))))

ref = weekly[0]['F1']
fw = [r for r in weekly if r['week'] >= 17 and r['n_true'] >= 30]
fit_main = fits([r['week'] for r in fw], [r['F1'] for r in fw])
fit_main['drop_ref_minus_min'] = float(ref - min(r['F1'] for r in fw))
fit_main['paper_step'] = bool(fit_main['step_wins'] and fit_main['step_size'] >= 0.10 and fit_main['drop_ref_minus_min'] > 0.15)
sens_fit = {}
for name, excl in [('excl_w25_26', {25, 26}), ('excl_w27', {27}), ('weeks_17_40', set(range(41, 53))),
                   ('weeks_17_37', set(range(38, 53)))]:
    ww = [r for r in fw if r['week'] not in excl]
    f = fits([r['week'] for r in ww], [r['F1'] for r in ww])
    sens_fit[name] = {k: f[k] for k in ('step_week', 'step_pre', 'step_post', 'step_size', 'bic_step', 'bic_lin', 'step_wins')}

# ---------------- raw features for the sample rows (join by ID) ----------------
COLS = ['ID', 'DST_IP', 'TLS_SNI', 'TLS_JA3', 'DST_ASN', 'SRC_IP', 'PPI_SIZES', 'PPI_DIRECTIONS', 'PPI_IPT', 'DURATION',
        'BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'PPI_ROUNDTRIPS', 'PPI_LEN']
RAW = {}


def raw_week(w):
    if w not in RAW:
        RAW[w] = pq.read_table(f'{DATA}/WEEK-2022-{w:02d}/test.parquet', columns=COLS,
                               filters=[('APP', '=', APP)]).to_pandas().set_index('ID')
    return RAW[w]


def feats(df):
    X = np.zeros((len(df), 30 * 2 + 5))
    for k, (s, d, ipt) in enumerate(zip(df.PPI_SIZES, df.PPI_DIRECTIONS, df.PPI_IPT)):
        s, d, ipt = np.asarray(s[:30]), np.asarray(d[:30]), np.asarray(ipt[:30])
        X[k, :len(s)] = s * d; X[k, 30:30 + len(ipt)] = np.log1p(ipt)
    X[:, 60:] = np.c_[df.DURATION, df.BYTES, df.BYTES_REV, df.PACKETS + df.PACKETS_REV, df.PPI_ROUNDTRIPS]
    return X


def auc_pre_post(Xa, Xb, cap=2000):
    n = min(len(Xa), len(Xb), cap)
    Xa = Xa[RNG.choice(len(Xa), n, replace=False)]; Xb = Xb[RNG.choice(len(Xb), n, replace=False)]
    X = np.r_[Xa, Xb]; y = np.r_[np.zeros(n), np.ones(n)]
    pr = cross_val_predict(HistGradientBoostingClassifier(random_state=0), X, y,
                           cv=StratifiedKFold(3, shuffle=True, random_state=0), method='predict_proba')[:, 1]
    return dict(n_per_side=int(n), auc=float(roc_auc_score(y, pr)))


def window(t0, W):
    pre = [w for w in range(t0 - W, t0) if w >= 16]; post = [w for w in range(t0, t0 + W) if w <= 52]
    cat = lambda ws, k: np.concatenate([S[w][k] for w in ws])
    out = dict(pre_weeks=pre, post_weeks=post)
    side = {}
    for nm, ws in (('pre', pre), ('post', post)):
        t, p = cat(ws, 't'), cat(ws, 'p'); a = t == C
        side[nm] = dict(t=t, p=p, a=a, ja3=cat(ws, 'ja3')[a], asn=cat(ws, 'asn')[a], src=cat(ws, 'src')[a],
                        hit=(p[a] == C), id=cat(ws, 'id')[a], wk=np.concatenate([np.full((S[w]['t'] == C).sum(), w) for w in ws]))
        out[nm] = prf(t, p)
    R0, P0, R1, P1 = out['pre']['R'], out['pre']['P'], out['post']['R'], out['post']['P']
    dF1 = f1rp(R0, P0) - f1rp(R1, P1)
    rec_part = 0.5 * ((f1rp(R0, P0) - f1rp(R1, P0)) + (f1rp(R0, P1) - f1rp(R1, P1)))
    out['dF1'] = dF1; out['prec_share'] = float(1 - rec_part / dF1) if dF1 else np.nan
    a, b = side['pre'], side['post']
    # emergent values (rho=3) and U/C/E/B cells
    def shares(v):
        u, c = np.unique(v, return_counts=True); return dict(zip(u, c / c.sum()))
    res = {}
    for rho in (2, 3, 5):
        sj0, sj1, sa0, sa1 = shares(a['ja3']), shares(b['ja3']), shares(a['asn']), shares(b['asn'])
        emj = {v for v, s in sj1.items() if s >= rho * max(sj0.get(v, 0), 0.002)}
        ema = {v for v, s in sa1.items() if s >= rho * max(sa0.get(v, 0), 0.002)}
        cj, ca = np.isin(b['ja3'], list(emj)), np.isin(b['asn'], list(ema))
        LR = R0 - R1; cells = {}
        for k, m in (('U', ~cj & ~ca), ('C', cj & ~ca), ('E', ~cj & ca), ('B', cj & ca)):
            sk = m.mean(); Rk = b['hit'][m].mean() if m.any() else 0
            cells[k] = dict(n=int(m.sum()), share_of_post=float(sk), contrib_share=float(sk * (R0 - Rk) / LR) if m.any() else 0.0)
        res[f'rho{rho}'] = dict(n_emergent_ja3=len(emj), n_emergent_asn=len(ema), cells=cells)
    out['cells'] = res
    tvd = lambda x, y: 0.5 * sum(abs(shares(x).get(k, 0) - shares(y).get(k, 0)) for k in set(x) | set(y))
    out['tvd_ja3'] = float(tvd(a['ja3'], b['ja3'])); out['tvd_asn'] = float(tvd(a['asn'], b['asn']))
    # matched (JA3, ASN) pairs with >= 20 flows each side
    pairs = []
    for key in set(zip(a['ja3'], a['asn'])):
        m0 = (a['ja3'] == key[0]) & (a['asn'] == key[1]); m1 = (b['ja3'] == key[0]) & (b['asn'] == key[1])
        if m0.sum() >= 20 and m1.sum() >= 20:
            pairs.append(dict(ja3=key[0][:8], asn=int(key[1]), n_pre=int(m0.sum()), n_post=int(m1.sum()),
                              R_pre=float(a['hit'][m0].mean()), R_post=float(b['hit'][m1].mean())))
    wsum = sum(q['n_pre'] for q in pairs)
    out['matched_pairs'] = sorted(pairs, key=lambda q: -q['n_pre'])
    out['matched_drop'] = float(sum(q['n_pre'] * (q['R_pre'] - q['R_post']) for q in pairs) / wsum) if wsum else np.nan
    out['matched_post_cover'] = float(sum(q['n_post'] for q in pairs) / len(b['ja3']))
    # same clients: source-IP codes in both windows
    common = np.intersect1d(a['src'], b['src'])
    m0, m1 = np.isin(a['src'], common), np.isin(b['src'], common)
    out['same_src'] = dict(n_codes=int(len(common)), n_pre=int(m0.sum()), n_post=int(m1.sum()),
                           post_cover=float(m1.mean()), R_pre=float(a['hit'][m0].mean()), R_post=float(b['hit'][m1].mean()))
    # largest single clients: does recall fall within one client?
    per = []
    for s_ in common:
        k0, k1 = a['src'] == s_, b['src'] == s_
        if k0.sum() >= 20 and k1.sum() >= 20:
            per.append((int(k0.sum()), int(k1.sum()), float(a['hit'][k0].mean()), float(b['hit'][k1].mean())))
    out['same_src_ge20'] = dict(n_clients=len(per), n_with_recall_drop_ge_0_3=sum(r0 - r1 >= 0.3 for _, _, r0, r1 in per),
                                clients=[dict(n_pre=x, n_post=y, R_pre=r0, R_post=r1) for x, y, r0, r1 in sorted(per, reverse=True)])
    # finer server identity: SNI and destination /24 (sample rows joined to raw)
    for nm in ('pre', 'post'):
        dfs = [raw_week(w) for w in (pre if nm == 'pre' else post)]
        import pandas as pd
        df = pd.concat(dfs)
        side[nm]['raw'] = df.loc[side[nm]['id']]
    ra, rb = side['pre']['raw'], side['post']['raw']
    out['sni_top_share'] = dict(pre=float(ra.TLS_SNI.value_counts(normalize=True).iloc[0]),
                                post=float(rb.TLS_SNI.value_counts(normalize=True).iloc[0]),
                                same_top=bool(ra.TLS_SNI.value_counts().index[0] == rb.TLS_SNI.value_counts().index[0]))
    p24 = lambda s: s.str.rsplit('.', n=1).str[0]
    pa, pb = p24(ra.DST_IP).values, p24(rb.DST_IP).values
    old = np.isin(pb, np.unique(pa))
    out['dst24'] = dict(n_pre=int(len(np.unique(pa))), n_post=int(len(np.unique(pb))), tvd=float(tvd(pa, pb)),
                        post_share_in_pre_prefixes=float(old.mean()),
                        R_post_in_pre_prefixes=float(b['hit'][old].mean()) if old.any() else None,
                        R_post_new_prefixes=float(b['hit'][~old].mean()) if (~old).any() else None, n_post_new=int((~old).sum()))
    # packet-feature shift in U vs adjacent-week null (t-2 vs t-1)
    Xa, Xb = feats(ra), feats(rb)
    out['auc_pre_post'] = auc_pre_post(Xa, Xb)
    wn = [w for w in pre[-2:]]
    if len(wn) == 2:
        Xn0 = feats(raw_week(wn[0]).loc[side['pre']['id'][side['pre']['wk'] == wn[0]]])
        Xn1 = feats(raw_week(wn[1]).loc[side['pre']['id'][side['pre']['wk'] == wn[1]]])
        out['auc_null'] = auc_pre_post(Xn0, Xn1)
    # handshake shape per JA3 (median first 3 signed sizes) and recall
    shp = []
    for j in [v for v, _ in sorted(shares(a['ja3']).items(), key=lambda kv: -kv[1])[:3]]:
        row = dict(ja3=j[:8])
        for nm, rr, sd in (('pre', ra, a), ('post', rb, b)):
            m = sd['ja3'] == j
            if m.sum() == 0:
                continue
            ss = np.array([np.asarray(s[:3]) * np.asarray(d[:3]) for s, d in zip(rr.PPI_SIZES[m], rr.PPI_DIRECTIONS[m]) if len(s) >= 3])
            row[nm] = dict(n=int(m.sum()), share=float(m.mean()), R=float(sd['hit'][m].mean()),
                           first3_median=np.median(ss, 0).tolist() if len(ss) else None)
        shp.append(row)
    out['by_ja3_shape'] = shp
    # where the missed flows go; who fills the false positives
    miss = b['hit'] == False  # noqa: E712
    pm = side['post']['p'][side['post']['a']][miss]
    u, c = np.unique(pm, return_counts=True)
    out['lost_to_post'] = [dict(app=INV[int(k)], n=int(v), share=float(v / len(b['hit']))) for k, v in sorted(zip(u, c), key=lambda kv: -kv[1])[:5]]
    for nm in ('pre', 'post'):
        t, p = side[nm]['t'], side[nm]['p']; fp = (p == C) & (t != C)
        u, c = np.unique(t[fp], return_counts=True)
        out[f'fp_{nm}'] = dict(n_fp=int(fp.sum()), top=[dict(app=INV[int(k)], n=int(v)) for k, v in sorted(zip(u, c), key=lambda kv: -kv[1])[:4]])
    return out


t0 = fit_main['step_week']
win = {f'W{W}': window(t0, W) for W in (2, 3, 4)}

# ---------------- full test split (10x the sample): clients, servers, volume ----------------
full = {}
for w in range(16, 53):
    df = pq.read_table(f'{DATA}/WEEK-2022-{w:02d}/test.parquet', columns=['TLS_JA3', 'DST_ASN', 'TLS_SNI'],
                       filters=[('APP', '=', APP)]).to_pandas()
    j = df.TLS_JA3.value_counts(normalize=True)
    full[w] = dict(n=int(len(df)), top_asn_share=float(df.DST_ASN.value_counts(normalize=True).get(15169, 0)),
                   n_asn=int(df.DST_ASN.nunique()), n_ja3=int(df.TLS_JA3.nunique()),
                   ja3_top3={k[:8]: float(v) for k, v in j.iloc[:3].items()},
                   top_sni_share=float(df.TLS_SNI.value_counts(normalize=True).iloc[0]))
# first-3-packet shape over all full-split flows in the W=3 window, per top JA3
shape_full = {}
for nm, ws in (('pre', range(t0 - 3, t0)), ('post', range(t0, t0 + 3))):
    import pandas as pd
    df = pd.concat([raw_week(w) for w in ws])
    for j in df.TLS_JA3.value_counts().index[:3]:
        m = df.TLS_JA3 == j
        ss = np.array([np.asarray(s[:3]) * np.asarray(d[:3]) for s, d in zip(df.PPI_SIZES[m], df.PPI_DIRECTIONS[m]) if len(s) >= 3])
        shape_full.setdefault(j[:8], {})[nm] = dict(n=int(m.sum()), share=float(m.mean()), first3_median=np.median(ss, 0).tolist(),
                                                    share_srv2_ge300=float((np.abs(ss[:, 1]) >= 300).mean()))
# daily recall around the step (sample rows)
daily = {}
for w in range(t0 - 1, t0 + 2):
    a = S[w]['t'] == C
    for d in np.unique(S[w]['day'][a]):
        m = a & (S[w]['day'] == d)
        daily[int(d)] = dict(n=int(m.sum()), R=float((S[w]['p'][m] == C).mean()))

expo = json.load(open(f'{ROOT}/results/anatomy/a11_link_artifact.json'))['exposure'].get(APP)

res = dict(app=APP, dataset='CESNET-TLS-Year22', cls=C, model='week-16 frozen (cesnet_mm_repro_w16_vanilla), 10% test sample',
           script='scripts/anatomy/p19_case_tls_chrome-remotedesktop.py', ref_F1_w16=ref, fit=fit_main, fit_sensitivity=sens_fit,
           weekly=weekly, windows=win, full_split_weekly=full, full_split_shape_W3=shape_full, daily_recall=daily,
           artifact=dict(exposure=expo, step_in_w25_26=t0 in (25, 26)))


def conv(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.bool_,)): return bool(o)
    raise TypeError(type(o))


json.dump(res, open(OUT, 'w'), indent=1, default=conv)
print('wrote', OUT, file=sys.stderr)
