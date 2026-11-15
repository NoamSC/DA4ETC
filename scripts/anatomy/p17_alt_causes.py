#!/usr/bin/env python
"""P17 (adversarial, exploratory; NUMBERS A2x): alternative cause categories for the gated step apps, both datasets.

Question: can the A2 class "same clients and servers" (old TLS fingerprint AND old destination ASN, recall lost) be split
into finer, interpretable causes from data in the datasets (no payloads)?

RULES (fixed 2026-11-14 before any output of this script existed; parameters reused from the pre-registered A2 rules,
docs/results/ANATOMY_A2_PREREG.md: rho 3, eps 0.002, nmin 100, collat 0.6, lr_min 0.05, dom 0.6, mix 0.25, AUC >= max(0.65,
null + 0.10), n <= 2000 per side). Windows = the stored A2 windows (TLS a2_taxonomy.json, QUIC b1_quic_taxonomy.json).
1. Hierarchical partition of the post flows (each cell's recall contribution s_k (R_pre - R_k) sums exactly to L_R):
   client   = emergent fingerprint (TLS JA3; QUIC FP_EXT), endpoint = emergent DST_ASN (both-emergent split 1/2-1/2, as A2);
   [QUIC only] fineclient = old FP_EXT but emergent fine print (FP_EXT x lengths of extensions 10/13/16/27/43/51/57/17513/17613);
   hostname = old print/ASN, emergent SNI; prefix = old print/ASN/SNI, emergent destination /24 (IPv4) or /48 (IPv6) (QUIC: the
   dataset's anonymized DST_IP_SUBNET code);
   U0 = the rest. U0 is split into mix (R_pre - R_comp: the post flows' (SNI, print) mix scored with the PRE recall of each
   key; back-off key -> SNI -> app when < 20 pre flows) and within (R_comp - R_U0: same key, lower recall).
2. Class (in order): insufficient; collateral (precision share of dF1 >= 0.6); small recall loss (L_R < 0.05); mixed
   client+endpoint (both-emergent cell >= 0.6 of L_R); the factor with share >= 0.6; else >= 2 factors with share >= 0.25 ->
   mixed; else unexplained. "within" is subclassed by which input group of the U0 flows moved (AUC of pre-vs-post classifier
   on that group, pre flows resampled to the post flows' (SNI, print) keys, vs the same on the two last pre weeks; fires at
   AUC >= max(0.65, null + 0.10)): server shape (server packet sizes in server order, first 10, + server bytes / packets in
   the first 10), client shape (same, client side), order (directions of the first 30), timing (log inter-arrival times),
   length (duration, bytes, packets, PPI_LEN, roundtrips); the fired group with the largest AUC - null; none -> no input shift.
3. Lost-F1 decomposition: each app's drop split into precision part (prec_share) and recall part split by the factor shares
   (negative shares clipped to 0, renormalized); insufficient apps -> 'insufficient'.
4. Placebos (same code): P1 = the same apps at 2 random boundaries >= 6 weeks from their step; P2 = 3 random non-degraded
   apps (drop <= 0.15) at each step app's boundary. Fire rates: absolute factor contribution >= 0.05; group AUC fires.
5. Within-app control (hostname level): per app, SNIs with >= 30 flows in both windows; 'server-shifted' iff the median
   server bytes in the first 10 packets moves by >= 100 B and >= 5%; recall drop on shifted vs unshifted SNIs (pre-count
   weighted). Same with client bytes (control).
6. Descriptive axes (step vs placebo; |delta| thresholds fixed): IPv6 share >= 0.05, hour-of-day TVD >= 0.10, weekday TVD
   >= 0.10, PPI_LEN = 30 share >= 0.05, volume ratio outside [0.67, 1.5]; QUIC: resumed (PSK) share, 0-RTT share >= 0.05,
   QUIC version TVD >= 0.05. Absorber: class with the largest gain in the app's flows predicted as it; co-jump if that class
   has a gated step (any A2 class) within +-1 week.
7. Data-driven: per window standardized mean differences (U0 post vs key-matched pre) of every input; RMS per group;
   k-means (k = 2..5 by silhouette) on the normalized group signature of the non-collateral step apps with L_R >= 0.05.
Development / confirmation: TLS step apps split in two random halves (seed 0); rules were frozen before the run on the full
set; QUIC is a second confirmation set. Privacy: SNI and prefix are hashed (prefix with the a2 key); only aggregates leave.

Stages: --build tls|quic (caches results/anatomy/p17_cache/{tls,quic}/<week>.npz), --analyze [--half dev] (-> one output
results/anatomy/paper/p17_alt_causes.json).
"""
import argparse
import hashlib
import ipaddress
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a2_jump_taxonomy as A  # noqa: E402
from anat_common import ROOT, exposed_apps, jdump  # noqa: E402

CD = f'{ROOT}/results/anatomy/p17_cache'
OUT = f'{ROOT}/results/anatomy/paper/p17_alt_causes.json'
TLS_DS = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
QDS = '/home/anatbr/dataset/CESNET-QUICEXT-25'
P = dict(A.MAIN)
QCAP = 8000                      # QUIC rows kept per app per week (random); TLS keeps every eval row
FINE_EXT = (10, 13, 16, 27, 43, 51, 57, 17513, 17613)
GROUPS = ('srv', 'cli', 'dir', 'ipt', 'len')
DESC_THR = dict(v6=0.05, hour=0.10, dow=0.10, ppi30=0.05, psk=0.05, zrtt=0.05, qver=0.05)


def h64(vals, key=None):
    u, inv = np.unique(np.asarray(vals).astype(str), return_inverse=True)
    codes = np.array([int.from_bytes(hashlib.blake2b(x.encode(), key=key or b'', digest_size=8).digest(), 'little', signed=True)
                      if x not in ('', 'None', 'nan') else 0 for x in u], np.int64)
    return codes[inv]


def prefix_codes(ips, key):
    u, inv = np.unique(np.asarray(ips).astype(str), return_inverse=True)
    pf = []
    for x in u:
        try:
            ip = ipaddress.ip_address(x)
            pf.append(str(ipaddress.ip_network(f'{x}/{24 if ip.version == 4 else 48}', strict=False)))
        except ValueError:
            pf.append('')
    v6 = np.array([':' in x for x in u])
    return h64(pf, key)[inv], v6[inv]


def srckey():
    return open(f'{ROOT}/results/anatomy/a2_cache/.srckey', 'rb').read()


# ------------------------------------------------------------------ build
def build_tls_week(w):
    import pyarrow as pa
    import pyarrow.parquet as pq
    op = f'{CD}/tls/{w:02d}.npz'
    if os.path.exists(op):
        return f'tls {w}: exists'
    m = np.load(f'{A.META}/WEEK-2022-{w:02d}.npz')
    ids = m['id']
    pred = np.load(f'{ROOT}/{A.STATIC}/WEEK-2022-{w:02d}.npz')['pred_labels']
    assert len(pred) == len(ids)
    cols = ['ID', 'DST_IP', 'TLS_SNI', 'PPI_SIZES', 'PPI_DIRECTIONS', 'PPI_IPT', 'DURATION', 'BYTES', 'BYTES_REV', 'PACKETS',
            'PACKETS_REV', 'PPI_LEN', 'PPI_ROUNDTRIPS']
    tbl = pq.read_table(f'{TLS_DS}/WEEK-2022-{w:02d}/test.parquet', columns=cols)
    sub = tbl.filter(pa.array(np.isin(tbl['ID'].to_numpy(), ids)))
    del tbl
    sid = sub['ID'].to_numpy()
    order = np.argsort(sid)
    pos = np.searchsorted(sid[order], ids)
    assert (sid[order][pos] == ids).all(), 'ID join failed'
    r = order[pos]
    sz, dr, ipt = (A.padded(sub[k], A.NPKT) for k in ('PPI_SIZES', 'PPI_DIRECTIONS', 'PPI_IPT'))
    sc = [sub[k].to_numpy().astype(np.float64) for k in cols[6:]]
    feat = np.concatenate([sz * dr, np.log1p(ipt), np.stack([np.log1p(sc[0]), np.log1p(sc[1]), np.log1p(sc[2]), np.log1p(sc[3]),
                                                              np.log1p(sc[4]), sc[5], sc[6]], 1)], 1)[r]
    pfx, v6 = prefix_codes(sub['DST_IP'].to_numpy(zero_copy_only=False)[r], srckey())
    tf = m['time_first'] // 10 ** 9
    os.makedirs(f'{CD}/tls', exist_ok=True)
    np.savez(op, label=m['label'].astype(np.int16), pred=pred.astype(np.int16), fp=A.ja3_code(m['tls_ja3']), asn=m['dst_asn'],
             sni=h64(sub['TLS_SNI'].to_numpy(zero_copy_only=False)[r]), pfx=pfx, v6=v6,
             hour=((tf // 3600) % 24).astype(np.int8), dow=(((tf // 86400) + 3) % 7).astype(np.int8),
             feat=feat.astype(np.float16))
    return f'tls {w}: {len(ids)} rows'


def build_quic_week(w):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import quic_data as Q
    op = f'{CD}/quic/{w}.npz'
    if os.path.exists(op):
        return f'quic {w}: exists'
    classes = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))['classes']
    c2i = {c: i for i, c in enumerate(classes)}
    f = f'{QDS}/weeks/{w}/test.parquet'
    rk = pq.read_table(f, columns=['ROWKEY'])['ROWKEY'].to_numpy()
    lab = pd.read_parquet(f'{QDS}/labels_v2_bare1/{w}.parquet')
    lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    app = pd.Series(rk).map(lab).to_numpy()
    lid = np.array([c2i.get(a, -1) if isinstance(a, str) else -1 for a in app])
    rng = np.random.default_rng(int(hashlib.md5(w.encode()).hexdigest()[:8], 16))
    keep = np.zeros(len(rk), bool)
    for c in np.unique(lid[lid >= 0]):
        ix = np.where(lid == c)[0]
        keep[ix if len(ix) <= QCAP else rng.choice(ix, QCAP, replace=False)] = True
    cols = ['PPI'] + Q.FS8 + ['DST_IP_SUBNET', 'DST_IP_VERSION', 'DST_ASN', 'QUIC_SNI', 'FP_EXT', 'TIME_FIRST', 'QUIC_VERSION', 'QUIC_ZERO_RTT',
                              'QUIC_TOKEN_LENGTH', 'QUIC_TLS_EXT_TYPE', 'QUIC_TLS_EXT_LEN', 'ROWKEY']
    t = pq.read_table(f, columns=cols).filter(pa.array(keep))
    ppi = Q.ppi_array(t['PPI'])
    fs8 = np.stack([t[c].to_numpy().astype(np.float64) for c in Q.FS8], 1)
    feat = np.concatenate([ppi[:, 2, :] * ppi[:, 1, :], np.log1p(ppi[:, 0, :]),
                           np.log1p(np.clip(fs8[:, [0, 1, 2, 3, 4]], 0, None)), fs8[:, [5]], np.log1p(fs8[:, [6]]), fs8[:, [7]]], 1)
    z = np.load(f'{ROOT}/results/anatomy/quic/infer_{Q.SRC_RUN}/{w}.npz')
    assert list(z['classes']) == classes
    pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
    pr = pr[~pr.index.duplicated()]
    rks = t['ROWKEY'].to_numpy()
    et, el = t['QUIC_TLS_EXT_TYPE'].to_pylist(), t['QUIC_TLS_EXT_LEN'].to_pylist()
    fp = t['FP_EXT'].to_numpy()
    fine, psk = [], []
    for i in range(len(rks)):
        ty, ln = et[i] or [], el[i] or []
        d = dict(zip(ty, ln))
        fine.append(f'{fp[i]}|' + ','.join(f'{x}:{d.get(x, -1)}' for x in FINE_EXT))
        psk.append(41 in ty)
    tf = t['TIME_FIRST'].cast(pa.int64()).to_numpy() // 10 ** 9
    pfx = h64(t['DST_IP_SUBNET'].to_numpy(zero_copy_only=False), srckey())   # QUIC IPs are anonymized: the dataset's subnet code
    v6 = t['DST_IP_VERSION'].to_numpy() == 6
    os.makedirs(f'{CD}/quic', exist_ok=True)
    np.savez(op, label=lid[keep].astype(np.int16), pred=pd.Series(rks).map(pr).to_numpy().astype(np.int16), fp=fp,
             asn=t['DST_ASN'].to_numpy(), sni=h64(t['QUIC_SNI'].to_numpy(zero_copy_only=False)), pfx=pfx, v6=v6,
             hour=((tf // 3600) % 24).astype(np.int8), dow=(((tf // 86400) + 3) % 7).astype(np.int8), feat=feat.astype(np.float16),
             fine=h64(fine), psk=np.array(psk), zrtt=t['QUIC_ZERO_RTT'].to_numpy() > 0, qver=t['QUIC_VERSION'].to_numpy(),
             n_app=np.bincount(lid[lid >= 0], minlength=len(classes)))
    return f'quic {w}: {int(keep.sum())} rows'


# ---------------------------------------------------------------- analysis
D = {}          # dataset globals for the forked workers


def load_ds(ds):
    files = sorted(os.listdir(f'{CD}/{ds}'))
    data = {}
    for fn in files:
        z = dict(np.load(f'{CD}/{ds}/{fn}'))
        w = int(fn[:2]) if ds == 'tls' else fn[:-4]
        z['feat'] = z['feat'].astype(np.float32)
        data[w] = z
    return data


def pool(c, weeks):
    data = D['data']
    parts = [{k: v[data[w]['label'] == c] for k, v in data[w].items() if k != 'n_app'} for w in weeks if w in data]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else None


def side_groups(X):
    """X = feat rows -> dict of group matrices."""
    s = X[:, :30]
    out = {}
    for name, sign in (('srv', -1), ('cli', 1)):
        m = np.sign(s) == sign
        seq = np.zeros((len(s), 10), np.float32)
        cnt = np.cumsum(m, 1)
        for j in range(10):
            hit = m & (cnt == j + 1)
            seq[:, j] = np.abs((s * hit).sum(1))
        f10 = np.abs(np.where(m[:, :10], s[:, :10], 0)).sum(1)
        out[name] = np.column_stack([seq, f10, m[:, :10].sum(1)])
    out['dir'] = np.sign(s)
    out['ipt'] = X[:, 30:60]
    out['len'] = X[:, 60:]
    return out


def bytes10(X, sign):
    s = X[:, :10]
    return np.abs(np.where(np.sign(s) == sign, s, 0)).sum(1)


def key_of(Z):
    return Z['sni'] * 1000003 + Z['fp']


def matched_pre(Apre, Bpost, rng, nmax):
    """post sample (<= nmax) and pre flows resampled to the post (SNI, print) keys (back-off SNI); returns index arrays."""
    ib = np.arange(len(Bpost['label']))
    if len(ib) > nmax:
        ib = rng.choice(ib, nmax, replace=False)
    ka, kb = key_of(Apre), key_of(Bpost)[ib]
    sa, sb = Apre['sni'], Bpost['sni'][ib]
    by_k, by_s = {}, {}
    for i, (k, s) in enumerate(zip(ka, sa)):
        by_k.setdefault(k, []).append(i)
        by_s.setdefault(s, []).append(i)
    ia, keepb = [], []
    for j, (k, s) in enumerate(zip(kb, sb)):
        L = by_k.get(k)
        if L is None or len(L) < 3:
            L = by_s.get(s)
        if L is None or len(L) < 3:
            continue
        ia.append(L[rng.integers(len(L))])
        keepb.append(ib[j])
    return np.array(ia, int), np.array(keepb, int)


def auc_xy(Xa, Xb):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    n = min(len(Xa), len(Xb))
    if n < 30:
        return None
    X = np.concatenate([Xa[:n], Xb[:n]])
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=0)
    pr = cross_val_predict(clf, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0), method='predict_proba')[:, 1]
    return float(roc_auc_score(y, pr))


def group_shift(Apre, Bpost, rng):
    """AUC per input group and SMD per input, post vs key-matched pre."""
    ia, ib = matched_pre(Apre, Bpost, rng, P['auc_nmax'])
    if len(ia) < 30:
        return None, None
    Xa, Xb = Apre['feat'][ia], Bpost['feat'][ib]
    ga, gb = side_groups(Xa), side_groups(Xb)
    auc = {g: auc_xy(ga[g], gb[g]) for g in GROUPS}
    sd = np.sqrt(0.5 * (Xa.var(0) + Xb.var(0))) + 1e-6
    smd = (Xb.mean(0) - Xa.mean(0)) / sd
    return auc, smd


def emergent_mask(a, b):
    e = A.emergent(a, b, P['rho'], P['eps'])
    return np.isin(b, list(e)), np.isin(a, list(e))


def tvd(a, b):
    return A.tvd(a, b) if len(a) and len(b) else None


def window(job):
    """job = (kind, c, pre_w, post_w, null_w, seed). Returns the per-window record."""
    kind, c, pre_w, post_w, null_w, seed = job
    rng = np.random.default_rng(seed)
    ds = D['ds']
    Aw, Bw = pool(c, pre_w), pool(c, post_w)
    rec = dict(kind=kind, c=int(c), pre_w=pre_w, post_w=post_w, n_pre=0 if Aw is None else len(Aw['label']),
               n_post=0 if Bw is None else len(Bw['label']))
    if rec['n_pre'] < P['nmin'] or rec['n_post'] < P['nmin']:
        rec['cls'] = 'insufficient'
        return rec
    cnt = D['counts']
    F1a, Ra, Pa = A.f1rp(*sum(cnt[w][:3, c] for w in pre_w))
    F1b, Rb, Pb = A.f1rp(*sum(cnt[w][:3, c] for w in post_w))
    dF1 = F1a - F1b
    rec_part = 0.5 * ((F1a - A.hm(Rb, Pa)) + (A.hm(Ra, Pb) - F1b))
    rec.update(dF1=dF1, prec_share=(dF1 - rec_part) / dF1 if dF1 > 1e-9 else None, F1_pre=F1a, F1_post=F1b)
    ok_a, ok_b = Aw['pred'] == c, Bw['pred'] == c
    Rpre = ok_a.mean()
    LR = Rpre - ok_b.mean()
    rec['L_R'] = float(LR)
    nj, nja = emergent_mask(Aw['fp'], Bw['fp'])
    na, naa = emergent_mask(Aw['asn'], Bw['asn'])
    if ds == 'quic':
        nf, nfa = emergent_mask(Aw['fine'], Bw['fine'])
    else:
        nf, nfa = np.zeros(len(ok_b), bool), np.zeros(len(ok_a), bool)
    ns, nsa = emergent_mask(Aw['sni'], Bw['sni'])
    npf, npfa = emergent_mask(Aw['pfx'], Bw['pfx'])
    old = ~nj & ~na
    cells = dict(C=nj & ~na, E=~nj & na, B=nj & na, F=old & nf, S=old & ~nf & ns, X=old & ~nf & ~ns & npf)
    U0 = old & ~nf & ~ns & ~npf
    con = {k: float(m.mean() * (Rpre - ok_b[m].mean())) if m.any() else 0.0 for k, m in cells.items()}
    sU0 = U0.mean()
    # mix vs within inside U0: pre recall per (SNI, print) key, back-off SNI -> app
    ka, kb = key_of(Aw), key_of(Bw)
    rk = {}
    for k, v in zip(*np.unique(ka, return_counts=True)):
        if v >= 20:
            rk[k] = None
    rk_mean = {}
    if rk:
        sel = np.isin(ka, list(rk))
        u, inv = np.unique(ka[sel], return_inverse=True)
        rk_mean = dict(zip(u, np.bincount(inv, ok_a[sel]) / np.bincount(inv)))
    us, invs, cs = np.unique(Aw['sni'], return_inverse=True, return_counts=True)
    rs = dict((s, r) for s, r, n in zip(us, np.bincount(invs, ok_a) / cs, cs) if n >= 20)
    if U0.any():
        rcomp = np.array([rk_mean.get(k, rs.get(s, Rpre)) for k, s in zip(kb[U0], Bw['sni'][U0])])
        Rcomp, RU0 = rcomp.mean(), ok_b[U0].mean()
        con['mix'] = float(sU0 * (Rpre - Rcomp))
        con['within'] = float(sU0 * (Rcomp - RU0))
    else:
        con['mix'] = con['within'] = 0.0
    rec['post_share'] = dict({k: float(m.mean()) for k, m in cells.items()}, U0=float(sU0))
    rec['contrib'] = con
    assert abs(sum(con.values()) - LR) < 1e-6, (sum(con.values()), LR)
    fac = dict(client=con['C'] + con['B'] / 2, endpoint=con['E'] + con['B'] / 2, fineclient=con['F'], hostname=con['S'],
               prefix=con['X'], mix=con['mix'], within=con['within'])
    rec['factor_abs'] = fac
    # input-group shift inside U0 (+ adjacent-week null on all app flows)
    preU0 = ~nja & ~naa & ~nfa & ~nsa & ~npfa
    Ap = {k: v[preU0] for k, v in Aw.items()}
    Bp = {k: v[U0] for k, v in Bw.items()}
    auc, smd = group_shift(Ap, Bp, rng) if U0.sum() >= 30 and preU0.sum() >= 30 else (None, None)
    nul = None
    if null_w is not None:
        N1, N2 = pool(c, [null_w[0]]), pool(c, [null_w[1]])
        if N1 is not None and N2 is not None and len(N1['label']) >= 30 and len(N2['label']) >= 30:
            nul, _ = group_shift(N1, N2, rng)
    rec['group_auc'] = auc
    rec['group_auc_null'] = nul
    fired = {}
    if auc:
        for g in GROUPS:
            a, n0 = auc[g], (nul or {}).get(g)
            n0 = 0.5 if n0 is None else n0
            fired[g] = bool(a is not None and a >= max(P['auc_abs'], n0 + P['auc_margin']))
            fired[g + '_excess'] = None if a is None else float(a - n0)
    rec['group_fired'] = fired
    if smd is not None:
        nf_ = D['nfeat']
        grp_idx = dict(srv=None, cli=None, dir=None, ipt=list(range(30, 60)), len=list(range(60, nf_)), size=list(range(30)))
        rec['smd_rms'] = {g: float(np.sqrt(np.mean(smd[ix] ** 2))) for g, ix in grp_idx.items() if ix}
        rec['smd_top'] = [[D['fnames'][i], float(smd[i])] for i in np.argsort(-np.abs(smd))[:5]]
        rec['smd'] = smd.tolist()
    # within-app hostname control
    rec['sni_control'] = sni_control(Aw, Bw, ok_a, ok_b)
    # descriptive axes
    dsc = dict(v6=float(Bw['v6'].mean() - Aw['v6'].mean()), hour=tvd(Aw['hour'], Bw['hour']), dow=tvd(Aw['dow'], Bw['dow']),
               ppi30=float((Bw['feat'][:, D['ppilen_col']] >= 30).mean() - (Aw['feat'][:, D['ppilen_col']] >= 30).mean()),
               vol=float((rec['n_post'] / len(post_w)) / max(rec['n_pre'] / len(pre_w), 1e-9)),
               srv_bytes10=float(np.median(bytes10(Bw['feat'], -1)) - np.median(bytes10(Aw['feat'], -1))),
               cli_bytes10=float(np.median(bytes10(Bw['feat'], 1)) - np.median(bytes10(Aw['feat'], 1))))
    if ds == 'quic':
        dsc.update(psk=float(Bw['psk'].mean() - Aw['psk'].mean()), zrtt=float(Bw['zrtt'].mean() - Aw['zrtt'].mean()),
                   qver=tvd(Aw['qver'], Bw['qver']))
    rec['desc'] = dsc
    # absorber: largest gain in the share of the app's flows predicted as another class
    nc = D['ncls']
    pa_ = np.bincount(Aw['pred'][~ok_a].astype(int), minlength=nc) / len(ok_a)
    pb_ = np.bincount(Bw['pred'][~ok_b].astype(int), minlength=nc) / len(ok_b)
    g = pb_ - pa_
    ab = int(np.argmax(g))
    rec['absorber'] = dict(cls=ab, gain=float(g[ab]), share_of_loss=float(g[ab] / LR) if LR > 0.02 else None)
    rec['cls'] = classify(rec)
    return rec


def sni_control(Aw, Bw, ok_a, ok_b):
    out = {}
    ua, ca = np.unique(Aw['sni'], return_counts=True)
    ub, cb = np.unique(Bw['sni'], return_counts=True)
    common = set(ua[ca >= 30]) & set(ub[cb >= 30])
    if len(common) < 2:
        return None
    sa, sb = bytes10(Aw['feat'], -1), bytes10(Bw['feat'], -1)
    xa, xb = bytes10(Aw['feat'], 1), bytes10(Bw['feat'], 1)
    for name, (va, vb) in dict(srv=(sa, sb), cli=(xa, xb)).items():
        num = {True: [0.0, 0.0], False: [0.0, 0.0]}
        nsh = 0
        for s in common:
            ma, mb = Aw['sni'] == s, Bw['sni'] == s
            m0, m1 = np.median(va[ma]), np.median(vb[mb])
            sh = abs(m1 - m0) >= 100 and abs(m1 - m0) >= 0.05 * max(m0, 1)
            nsh += sh
            num[sh][0] += ma.sum() * (ok_a[ma].mean() - ok_b[mb].mean())
            num[sh][1] += ma.sum()
        out[name] = dict(n_sni=len(common), n_shifted=int(nsh),
                         drop_shifted=num[True][0] / num[True][1] if num[True][1] else None,
                         drop_unshifted=num[False][0] / num[False][1] if num[False][1] else None)
    return out


def classify(m):
    if m.get('cls') == 'insufficient':
        return 'insufficient'
    if m['prec_share'] is not None and m['prec_share'] >= P['collat']:
        return 'collateral'
    LR = m['L_R']
    if LR < P['lr_min']:
        return 'small recall loss'
    fac = m['factor_abs']
    sh = {k: v / LR for k, v in fac.items()}
    m['shares'] = sh
    if m['contrib']['B'] / LR >= P['dom']:
        return 'mixed'
    top = max(sh, key=sh.get)
    if sh[top] >= P['dom']:
        if top != 'within':
            return top
        f = m['group_fired']
        if not f:
            return 'within: untested (< 30 flows)'
        hit = [g for g in GROUPS if f.get(g)]
        if not hit:
            return 'within: no input shift'
        return 'within: ' + max(hit, key=lambda g: f[g + '_excess'])
    big = [k for k in sh if sh[k] >= P['mix']]
    return 'mixed' if len(big) >= 2 else 'unexplained'


# ------------------------------------------------------------- set-up per dataset
def setup(ds):
    D['ds'] = ds
    D['data'] = load_ds(ds)
    if ds == 'tls':
        cnt, fits = A.static_fits()
        D['counts'] = cnt
        D['ncls'] = 180
        lm = json.load(open(f'{TLS_DS}/label_mapping.json'))
        D['names'] = {v: k for k, v in lm.items()}
        tax = json.load(open(f'{ROOT}/results/anatomy/a2_taxonomy.json'))['main']['step']['apps']
        steps = {int(c): dict(t=m['t'], pre=m['pre_weeks'], post=m['post_weeks'], old=m['class'], drop=m['drop']) for c, m in tax.items()}
        weeks = list(range(16, 53))
        nondeg = [c for c, r in fits.items() if r['drop'] <= 0.15]
        D['fnames'] = [f's{i}' for i in range(30)] + [f'ipt{i}' for i in range(30)] + ['dur', 'bytes', 'bytes_rev', 'pkts', 'pkts_rev', 'ppi_len', 'rtts']
        expo = exposed_apps()
        D['excluded'] = {c for c, s in steps.items() if s['t'] in (25, 26) and c in expo}
    else:
        r = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))
        classes, fwd = r['classes'], r['forward_weeks']
        pan = np.load(f'{ROOT}/results/anatomy/quic/panel_source_final.npz', allow_pickle=True)
        pw = list(pan['weeks'])
        D['counts'] = {w: pan['C'][pw.index(w)] for w in fwd}
        D['ncls'] = len(classes)
        D['names'] = dict(enumerate(classes))
        tax = json.load(open(f'{ROOT}/results/anatomy/b1_quic_taxonomy.json'))['step']['apps']
        steps = {}
        for a, m in tax.items():
            if 'pre_weeks' not in m:
                continue
            steps[classes.index(a)] = dict(t=m['t'], pre=m['pre_weeks'], post=m['post_weeks'], old=m['cls'], drop=m['drop'])
        D['skipped_steps'] = [a for a, m in tax.items() if 'pre_weeks' not in m]
        weeks = fwd
        nondeg = [classes.index(a) for a, f in r['fits'].items() if f['drop'] <= 0.15]
        D['fnames'] = [f's{i}' for i in range(30)] + [f'ipt{i}' for i in range(30)] + ['bytes', 'bytes_rev', 'pkts', 'pkts_rev', 'dur', 'ppi_len', 'ppi_dur', 'rtts']
        D['excluded'] = set()
    D['nfeat'] = len(D['fnames'])
    D['ppilen_col'] = D['fnames'].index('ppi_len')
    D['steps'], D['weeks'], D['nondeg'] = steps, weeks, nondeg


def win_at(k):
    """windows at boundary index k in D['weeks'] (pre 3, post 3, null = the two last pre weeks)."""
    W = D['weeks']
    pre, post = W[max(k - 3, 0):k], W[k:k + 3]
    return pre, post, (pre[-2], pre[-1]) if len(pre) >= 2 else None


def jobs_for(ds, seed=0):
    rng = np.random.default_rng(seed)
    W = D['weeks']
    jobs = []
    for c, s in sorted(D['steps'].items()):
        null = (s['pre'][-2], s['pre'][-1]) if len(s['pre']) >= 2 else None
        jobs.append(('step', c, s['pre'], s['post'], null, int(rng.integers(1 << 30))))
        k = W.index(s['t'])
        cand = [kk for kk in range(3, len(W) - 2) if abs(kk - k) >= 6]
        for kk in rng.choice(cand, min(2, len(cand)), replace=False):
            pre, post, nul = win_at(int(kk))
            jobs.append(('P1', c, pre, post, nul, int(rng.integers(1 << 30))))
        for c2 in rng.choice(D['nondeg'], 3, replace=False):
            jobs.append(('P2', int(c2), s['pre'], s['post'], null, int(rng.integers(1 << 30))))
    return jobs


# ------------------------------------------------------------- summaries
def mass_decomp(recs):
    """Each step app's drop split into precision part + recall part by clipped factor shares."""
    tot = sum(D['steps'][r['c']]['drop'] for r in recs)
    out = {}
    for r in recs:
        d = D['steps'][r['c']]['drop']
        if r['cls'] == 'insufficient':
            out['insufficient'] = out.get('insufficient', 0) + d
            continue
        ps = min(max(r['prec_share'] or 0.0, 0.0), 1.0)
        out['precision (collateral)'] = out.get('precision (collateral)', 0) + d * ps
        fa = {k: max(v, 0.0) for k, v in r['factor_abs'].items()}
        s = sum(fa.values())
        if r['L_R'] < P['lr_min'] or s <= 0:
            out['recall, small/none'] = out.get('recall, small/none', 0) + d * (1 - ps)
            continue
        for k, v in fa.items():
            out[k] = out.get(k, 0) + d * (1 - ps) * v / s
    return {k: v / tot for k, v in out.items()} if tot else {}


def class_mass(recs):
    tot = sum(D['steps'][r['c']]['drop'] for r in recs)
    out = {}
    for r in recs:
        k = r['cls']
        e = out.setdefault(k, dict(n=0, mass=0.0))
        e['n'] += 1
        e['mass'] += D['steps'][r['c']]['drop'] / tot
    return dict(sorted(out.items(), key=lambda kv: -kv[1]['mass']))


def fire_rates(recs):
    ok = [r for r in recs if r['cls'] != 'insufficient']
    nonc = [r for r in ok if r['cls'] != 'collateral']
    fr = dict(n=len(ok), n_noncollateral=len(nonc))
    for k in ('client', 'endpoint', 'fineclient', 'hostname', 'prefix', 'mix', 'within'):
        fr[f'abs_{k}>=0.05'] = float(np.mean([r['factor_abs'][k] >= 0.05 for r in nonc])) if nonc else None
    ga = [r for r in ok if r.get('group_fired')]
    for g in GROUPS:
        fr[f'auc_fired_{g}'] = float(np.mean([r['group_fired'][g] for r in ga])) if ga else None
    fr['auc_fired_any'] = float(np.mean([any(r['group_fired'][g] for g in GROUPS) for r in ga])) if ga else None
    fr['n_auc'] = len(ga)
    for k, thr in DESC_THR.items():
        v = [r['desc'][k] for r in ok if r['desc'].get(k) is not None]
        fr[f'desc_{k}>={thr}'] = float(np.mean(np.abs(v) >= thr)) if v else None
    v = [r['desc']['vol'] for r in ok]
    fr['desc_vol_outside_0.67_1.5'] = float(np.mean([(x < 0.67 or x > 1.5) for x in v])) if v else None
    for nm in ('srv', 'cli'):
        sc = [r['sni_control'][nm] for r in ok if r.get('sni_control') and r['sni_control'][nm]['drop_shifted'] is not None
              and r['sni_control'][nm]['drop_unshifted'] is not None]
        fr[f'snictl_{nm}_n'] = len(sc)
        fr[f'snictl_{nm}_gap>=0.10'] = float(np.mean([x['drop_shifted'] - x['drop_unshifted'] >= 0.10 for x in sc])) if sc else None
    rm = [r['smd_rms'] for r in ok if r.get('smd_rms')]
    for g in ('size', 'ipt', 'len'):
        fr[f'smd_rms_{g}_median'] = float(np.median([x[g] for x in rm])) if rm else None
    return fr


def clusters(recs, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    rs = [r for r in recs if r['cls'] not in ('insufficient', 'collateral', 'small recall loss') and r.get('group_fired')
          and all(r['group_fired'].get(g + '_excess') is not None for g in GROUPS)]
    if len(rs) < 6:
        return dict(n=len(rs), note='too few')
    X = np.array([[max(r['group_fired'][g + '_excess'], 0) for g in GROUPS] for r in rs])
    X = X / np.maximum(X.sum(1, keepdims=True), 1e-9)
    best = None
    for k in range(2, min(5, len(rs) - 1) + 1):
        lab = KMeans(k, n_init=20, random_state=seed).fit_predict(X)
        s = silhouette_score(X, lab)
        if best is None or s > best[0]:
            best = (s, k, lab)
    s, k, lab = best
    out = dict(n=len(rs), k=k, silhouette=float(s), clusters=[])
    for j in range(k):
        mem = [r for r, l in zip(rs, lab) if l == j]
        cen = X[lab == j].mean(0)
        cl = {}
        for r in mem:
            cl[r['cls']] = cl.get(r['cls'], 0) + 1
        old = {}
        for r in mem:
            o = D['steps'][r['c']]['old']
            old[o] = old.get(o, 0) + 1
        out['clusters'].append(dict(n=len(mem), centroid=dict(zip(GROUPS, map(float, cen))), new_classes=cl, old_classes=old,
                                    apps=[D['names'][r['c']] for r in mem]))
    return out


def crosstab(recs):
    t = {}
    for r in recs:
        o = D['steps'][r['c']]['old']
        e = t.setdefault(o, {})
        e[r['cls']] = e.get(r['cls'], 0) + 1
    return t


def same_class_split(recs):
    """How the old 'same clients and servers' (A2 'server') apps split: classes and mass decomposition within them."""
    sel = [r for r in recs if D['steps'][r['c']]['old'] == 'server']
    tot_all = sum(D['steps'][r['c']]['drop'] for r in recs)
    tot = sum(D['steps'][r['c']]['drop'] for r in sel)
    cm = {}
    for r in sel:
        e = cm.setdefault(r['cls'], dict(n=0, mass_of_class=0.0, apps=[]))
        e['n'] += 1
        e['mass_of_class'] += D['steps'][r['c']]['drop'] / tot
        e['apps'].append(D['names'][r['c']])
    return dict(n=len(sel), share_of_step_loss=tot / tot_all if tot_all else None, classes=cm, mass_decomp=mass_decomp(sel))


def summarize(recs_all, half=None):
    steps = [r for r in recs_all if r['kind'] == 'step' and r['c'] not in D['excluded']]
    S = dict(n_steps=len(steps), class_mass=class_mass(steps), mass_decomp=mass_decomp(steps), crosstab_old_to_new=crosstab(steps),
             same_class_split=same_class_split(steps), fire_step=fire_rates(steps),
             fire_P1=fire_rates([r for r in recs_all if r['kind'] == 'P1']),
             fire_P2=fire_rates([r for r in recs_all if r['kind'] == 'P2']),
             placebo_classes={k: class_mass_plain([r for r in recs_all if r['kind'] == k]) for k in ('P1', 'P2')},
             clusters=clusters(steps))
    ab = []
    for r in steps:
        if r['cls'] in ('insufficient', 'collateral', 'small recall loss'):
            continue
        a = r['absorber']
        co = a['cls'] in D['steps'] and abs(D['weeks'].index(D['steps'][a['cls']]['t']) - D['weeks'].index(D['steps'][r['c']]['t'])) <= 1
        ab.append(dict(app=D['names'][r['c']], absorber=D['names'][a['cls']], share_of_loss=a['share_of_loss'], cojump=bool(co)))
    S['absorbers'] = dict(n=len(ab), frac_cojump=float(np.mean([x['cojump'] for x in ab])) if ab else None,
                          frac_one_absorber_ge_half=float(np.mean([(x['share_of_loss'] or 0) >= 0.5 for x in ab])) if ab else None,
                          rows=ab)
    return S


def class_mass_plain(recs):
    out = {}
    for r in recs:
        out[r['cls']] = out.get(r['cls'], 0) + 1
    return out


def slim(r):
    r = dict(r)
    r.pop('smd', None)
    r['app'] = D['names'][r['c']]
    if r['kind'] == 'step':
        r['old_class'] = D['steps'][r['c']]['old']
        r['drop'] = D['steps'][r['c']]['drop']
    return r


def analyze(ds, half, nproc):
    setup(ds)
    jobs = jobs_for(ds)
    if half:
        ids = sorted(D['steps'])
        perm = np.random.default_rng(0).permutation(len(ids))
        dev = {ids[i] for i in perm[:len(ids) // 2]}
        D['halves'] = dict(dev=sorted(dev), confirm=sorted(set(ids) - dev))
    t0 = time.time()
    with Pool(nproc) as pl:
        recs = pl.map(window, jobs, chunksize=1)
    print(f'{ds}: {len(recs)} windows in {time.time() - t0:.0f}s', flush=True)
    owner = []          # step app that generated each placebo job (for halves)
    cur = None
    for j in jobs:
        if j[0] == 'step':
            cur = j[1]
        owner.append(cur)
    res = dict(all=summarize(recs))
    if ds == 'tls':
        res['all_incl_22Jun'] = None
        ex = D['excluded']
        D['excluded'] = set()
        res['all_incl_22Jun'] = summarize(recs)
        D['excluded'] = ex
        if half:
            for h in ('dev', 'confirm'):
                keep = set(D['halves'][h])
                res[h] = summarize([r for r, o in zip(recs, owner) if o in keep])
            res['halves'] = {h: [D['names'][c] for c in v] for h, v in D['halves'].items()}
    res['windows'] = [slim(r) for r in recs]
    res['n_excluded_22Jun'] = len(D['excluded'])
    res['skipped_steps'] = D.get('skipped_steps', [])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', choices=['tls', 'quic'])
    ap.add_argument('--analyze', action='store_true')
    ap.add_argument('--only', choices=['tls', 'quic'])
    ap.add_argument('--half', action='store_true', help='also summarize the dev / confirm halves (TLS)')
    ap.add_argument('--dev_only', action='store_true', help='development run: TLS dev half only, written to the output under "dev_run"')
    ap.add_argument('--nproc', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    a = ap.parse_args()
    if a.build:
        os.environ['OMP_NUM_THREADS'] = '1'
        if a.build == 'tls':
            ws = list(range(16, 53))
            fn = build_tls_week
        else:
            ws = json.load(open(f'{ROOT}/results/anatomy/b1_quic_anatomy.json'))['forward_weeks']
            fn = build_quic_week
        with Pool(a.nproc) as pl:
            for msg in pl.imap_unordered(fn, ws):
                print(msg, flush=True)
    if a.analyze:
        os.environ['OMP_NUM_THREADS'] = '1'   # one thread per Pool worker (the 6 h QUIC run oversubscribed nproc x nproc)
        res = json.load(open(OUT)) if os.path.exists(OUT) else {}
        res['rules_fixed'] = '2026-11-14 (docstring of scripts/anatomy/p17_alt_causes.py; A2 parameters)'
        res['params'] = P
        for ds in ([a.only] if a.only else ['tls', 'quic']):
            if a.dev_only:
                setup(ds)
                ids = sorted(D['steps'])
                perm = np.random.default_rng(0).permutation(len(ids))
                dev = {ids[i] for i in perm[:len(ids) // 2]}
                D['steps'] = {c: s for c, s in D['steps'].items() if c in dev}
                jobs = jobs_for(ds)
                with Pool(a.nproc) as pl:
                    recs = pl.map(window, jobs, chunksize=1)
                res['dev_run'] = dict(summary=summarize(recs), windows=[slim(r) for r in recs])
            else:
                res[ds] = analyze(ds, a.half, a.nproc)
            jdump(res, OUT)
            print('wrote', OUT, ds, flush=True)


if __name__ == '__main__':
    main()
