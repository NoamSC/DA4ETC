#!/usr/bin/env python
"""A2: jump-cause taxonomy (TLS Year22, new MM backbone, week-16 source).

Rules are pre-registered in docs/results/ANATOMY_A2_PREREG.md (fixed before any
output existed). Two stages:
  --build    per-week row cache of degraded apps' flows around their changepoint:
             label, frozen-model prediction, JA3 code, DST_ASN, keyed-hash source
             code (no IPs stored), raw packet features joined from test.parquet by ID.
             -> results/anatomy/a2_cache/WEEK-2022-NN.npz   (skips existing weeks)
  --analyze  per-app metrics for every sensitivity variant, classification,
             counts / lost-F1 mass per class, known-case check.
             -> results/anatomy/a2_taxonomy.json, .md
Privacy: only per-app aggregates leave this script.
"""
import argparse
import json
import hashlib
import os
import secrets
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anat_common import (ROOT, load_counts, f1_from_counts, fit_all, jdump)  # noqa: E402

STATIC = 'results/inference/cesnet_mm_repro_w16_vanilla'
META = f'{ROOT}/results/critics_repro/lab_labels/meta_full'
DATASET = '/home/anatbr/dataset/CESNET-TLS-Year22_v2'
CACHE = f'{ROOT}/results/anatomy/a2_cache'
OUT = f'{ROOT}/results/anatomy/a2_taxonomy'
FWD = list(range(17, 53))
WMAX = 4
NPKT = 30

# ---- pre-registered parameters (main values) ----
MAIN = dict(thr=0.15, gate=0.10, W=3, rho=3.0, eps=0.002, nmin=100,
            collat=0.6, lr_min=0.05, dom=0.6, mix=0.25, pair_min=20,
            pair_drop=0.05, auc_abs=0.65, auc_margin=0.10, auc_nmax=2000)
VARIANTS = ([('rho', v) for v in (2.0, 5.0, 'unseen')] +
            [('dom', v) for v in (0.5, 0.7)] + [('W', v) for v in (2, 4)] +
            [('collat', v) for v in (0.5, 0.7)] +
            [('auc_margin', v) for v in (0.05, 0.15)] +
            [('gate', v) for v in (0.05, 0.15)])
KNOWN = {'firefox-settings': {'endpoint'}, 'zoom': {'endpoint'},
         'docker-registry': {'server', 'mixed'}, 'xiaomi-tracking': {'endpoint', 'mixed'},
         'chrome-remotedesktop': {'server'}, 'adobe-updater': {'server'},
         'eset-edtd': {'collateral', 'unexplained'}, 'teamviewer-client': {'unexplained'},
         'gitlab': {'mixed', 'unexplained'}}


def static_fits():
    cnt = load_counts(STATIC, [16] + FWD)
    f1_ref, _, _ = f1_from_counts(cnt[16])
    f1_ref = np.where(cnt[16][3] > 0, f1_ref, np.nan)
    W = np.array(FWD)
    F1 = np.stack([f1_from_counts(cnt[w])[0] for w in FWD])
    N = np.stack([cnt[w][3] for w in FWD])
    return cnt, fit_all(W, F1, N, f1_ref)


def target_apps(fits):
    """Every eligible app with drop > 0.10 (covers all sensitivity variants)."""
    return {c: r['step_week'] for c, r in fits.items() if r['drop'] > 0.10}


# ------------------------------------------------------------------ build
def ja3_code(s):
    return np.array([int(x[:15], 16) if x else -1 for x in s], dtype=np.int64)


def src_codes(ips, key):
    return np.array([int.from_bytes(hashlib.blake2b(x.encode(), key=key, digest_size=8).digest(),
                                    'little', signed=True) for x in ips], dtype=np.int64)


def padded(listarr, n):
    arr = listarr.combine_chunks()
    off = arr.offsets.to_numpy()
    val = arr.values.to_numpy()
    out = np.zeros((len(off) - 1, n), np.float32)
    ln = np.minimum(np.diff(off), n)
    for j in range(n):
        m = ln > j
        out[m, j] = val[off[:-1][m] + j]
    return out


def build(weeks, apps_for_week=None, cache_dir=None):
    """apps_for_week(w) -> list of classes to cache (default: changepoint windows)."""
    global CACHE
    CACHE = cache_dir or CACHE
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(CACHE, exist_ok=True)
    os.chmod(CACHE, 0o700)
    kp = f'{ROOT}/results/anatomy/a2_cache/.srckey'   # one key for all caches
    if not os.path.exists(kp):
        with open(kp, 'wb') as fh:
            fh.write(secrets.token_bytes(32))
        os.chmod(kp, 0o600)
    key = open(kp, 'rb').read()
    if apps_for_week is None:
        _, fits = static_fits()
        tgt = target_apps(fits)
        apps_for_week = lambda w: [c for c, t in tgt.items() if t - WMAX <= w <= t + WMAX - 1]  # noqa: E731
    for w in weeks:
        op = f'{CACHE}/WEEK-2022-{w:02d}.npz'
        if os.path.exists(op):
            print(f'week {w}: exists, skip', flush=True)
            continue
        apps = apps_for_week(w)
        if not apps:
            continue
        m = np.load(f'{META}/WEEK-2022-{w:02d}.npz')
        lab = m['label']
        sel = np.where(np.isin(lab, apps))[0]
        pred = np.load(f'{ROOT}/{STATIC}/WEEK-2022-{w:02d}.npz')['pred_labels']
        ids = m['id'][sel]
        cols = ['ID', 'PPI_SIZES', 'PPI_DIRECTIONS', 'PPI_IPT', 'DURATION', 'BYTES',
                'BYTES_REV', 'PACKETS', 'PACKETS_REV', 'PPI_LEN', 'PPI_ROUNDTRIPS']
        tbl = pq.read_table(f'{DATASET}/WEEK-2022-{w:02d}/test.parquet', columns=cols)
        pid = tbl['ID'].to_numpy()
        keep = np.isin(pid, ids)
        sub = tbl.filter(pa.array(keep))
        del tbl
        sid = sub['ID'].to_numpy()
        order = np.argsort(sid)
        pos = np.searchsorted(sid[order], ids)
        assert (sid[order][pos] == ids).all(), 'ID join failed'
        rowsel = order[pos]
        sz = padded(sub['PPI_SIZES'], NPKT)
        dr = padded(sub['PPI_DIRECTIONS'], NPKT)
        ipt = padded(sub['PPI_IPT'], NPKT)
        sc = [sub[k].to_numpy().astype(np.float64) for k in cols[4:]]
        feat = np.concatenate([
            sz * dr, np.log1p(ipt),
            np.stack([sc[0], np.log1p(sc[1]), np.log1p(sc[2]), sc[3], sc[4], sc[5], sc[6]], 1)],
            1).astype(np.float32)[rowsel]
        np.savez(op, row=sel, label=lab[sel], pred=pred[sel],
                 ja3=ja3_code(m['tls_ja3'][sel]), asn=m['dst_asn'][sel],
                 src=src_codes(m['src_ip'][sel], key), feat=feat)
        print(f'week {w}: {len(apps)} apps, {len(sel)} rows', flush=True)


# ---------------------------------------------------------------- analyze
def load_cache(cache_dir=None):
    cache_dir = cache_dir or CACHE
    out = {}
    for f in sorted(os.listdir(cache_dir)):
        if f.startswith('WEEK-2022-') and f.endswith('.npz'):
            out[int(f[10:12])] = dict(np.load(f'{cache_dir}/{f}'))
    return out


def pooled_window(cache, c, weeks):
    parts = [dict((k, v[cache[w]['label'] == c]) for k, v in cache[w].items())
             for w in weeks if w in cache]
    if not parts:
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def f1rp(tp, fp, fn):
    r = tp / max(tp + fn, 1)
    p = tp / max(tp + fp, 1)
    f = 2 * tp / max(2 * tp + fp + fn, 1)
    return f, r, p


def hm(r, p):
    return 2 * r * p / (r + p) if r + p > 0 else 0.0


def emergent(pre, post, rho, eps):
    vp, cp = np.unique(pre, return_counts=True)
    vq, cq = np.unique(post, return_counts=True)
    ppre = dict(zip(vp, cp / cp.sum()))
    em = set()
    for v, q in zip(vq, cq / cq.sum()):
        p0 = ppre.get(v, 0.0)
        if rho == 'unseen':
            if p0 == 0.0:
                em.add(v)
        elif q >= rho * max(p0, eps):
            em.add(v)
    return em


def tvd(a, b):
    va, ca = np.unique(a, return_counts=True)
    vb, cb = np.unique(b, return_counts=True)
    pa_ = dict(zip(va, ca / ca.sum()))
    pb_ = dict(zip(vb, cb / cb.sum()))
    keys = set(pa_) | set(pb_)
    return 0.5 * sum(abs(pa_.get(k, 0) - pb_.get(k, 0)) for k in keys)


def dom_auc(Xa, Xb, nmax, rng):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    n = min(len(Xa), len(Xb), nmax)
    if n < 30:
        return None
    a = Xa[rng.choice(len(Xa), n, replace=False)]
    b = Xb[rng.choice(len(Xb), n, replace=False)]
    X = np.concatenate([a, b])
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=0)
    pr = cross_val_predict(clf, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=0),
                           method='predict_proba')[:, 1]
    return float(roc_auc_score(y, pr))


def app_metrics(cache, cnt, c, t, W, rho, P, rng, auc_memo, pre_w=None, post_w=None):
    if pre_w is None:
        pre_w = [w for w in range(t - W, t) if 16 <= w <= 52]
    if post_w is None:
        post_w = [w for w in range(t, t + W) if 16 <= w <= 52]
    A = pooled_window(cache, c, pre_w)
    B = pooled_window(cache, c, post_w)
    m = dict(t=t, pre_weeks=pre_w, post_weeks=post_w,
             n_pre=0 if A is None else len(A['label']), n_post=0 if B is None else len(B['label']))
    if m['n_pre'] < P['nmin'] or m['n_post'] < P['nmin']:
        m['insufficient'] = True
        return m
    # pooled F1/R/P from full-week counts (includes FPs from other apps)
    def pool(ws):
        s = sum(cnt[w][:3, c] for w in ws)
        return f1rp(*s)
    F1a, Ra, Pa = pool(pre_w)
    F1b, Rb, Pb = pool(post_w)
    dF1 = F1a - F1b
    # Shapley split of dF1 into recall and precision parts
    rec_part = 0.5 * ((F1a - hm(Rb, Pa)) + (hm(Ra, Pb) - F1b))
    m.update(F1_pre=F1a, F1_post=F1b, R_pre=Ra, R_post=Rb, P_pre=Pa, P_post=Pb, dF1=dF1,
             prec_share=(dF1 - rec_part) / dF1 if dF1 > 1e-9 else None,
             tvd_ja3=tvd(A['ja3'], B['ja3']), tvd_asn=tvd(A['asn'], B['asn']))
    ok_a = A['pred'] == c
    ok_b = B['pred'] == c
    Ra_rows, Rb_rows = ok_a.mean(), ok_b.mean()   # row-level recall (same as counts)
    LR = Ra_rows - Rb_rows
    eJ = emergent(A['ja3'], B['ja3'], rho, P['eps'])
    eA = emergent(A['asn'], B['asn'], rho, P['eps'])
    nj = np.isin(B['ja3'], list(eJ))
    na = np.isin(B['asn'], list(eA))
    cells = dict(U=~nj & ~na, C=nj & ~na, E=~nj & na, B=nj & na)
    con = {}
    for k, msk in cells.items():
        s = msk.mean()
        con[k] = s * (Ra_rows - ok_b[msk].mean()) if msk.any() else 0.0
        m[f'post_share_{k}'] = float(s)
    m.update(L_R=float(LR), contrib=con)
    # server-side evidence inside U: matched (JA3, ASN) pairs + feature shift
    preU = ~np.isin(A['ja3'], list(eJ)) & ~np.isin(A['asn'], list(eA))
    keyA = A['ja3'][preU] * 1000003 + A['asn'][preU]
    keyB = B['ja3'][cells['U']] * 1000003 + B['asn'][cells['U']]
    okA, okB = ok_a[preU], ok_b[cells['U']]
    vA, cA_ = np.unique(keyA, return_counts=True)
    vB, cB_ = np.unique(keyB, return_counts=True)
    common = set(vA[cA_ >= P['pair_min']]) & set(vB[cB_ >= P['pair_min']])
    num = den = 0.0
    for k in common:
        wpre = (keyA == k).sum()
        num += wpre * (okA[keyA == k].mean() - okB[keyB == k].mean())
        den += wpre
    m['U_matched_drop'] = num / den if den > 0 else None
    m['U_matched_cover_post'] = float(np.isin(keyB, list(common)).mean()) if len(keyB) else 0.0
    sA, sB = A['src'][preU], B['src'][cells['U']]
    both = set(np.unique(sA)) & set(np.unique(sB))
    pa_ = np.isin(sA, list(both))
    pb_ = np.isin(sB, list(both))
    m['U_srcpaired_drop'] = (float(okA[pa_].mean() - okB[pb_].mean())
                             if pa_.sum() >= 30 and pb_.sum() >= 30 else None)
    m['U_srcpaired_post_cover'] = float(pb_.mean()) if len(pb_) else 0.0
    mk = (c, t, W, str(rho))
    if mk not in auc_memo:
        auc = dom_auc(A['feat'][preU], B['feat'][cells['U']], P['auc_nmax'], rng)
        # adjacent-week null on the two last pre weeks
        an = None
        if len(pre_w) >= 2:
            X1 = pooled_window(cache, c, [pre_w[-2]])
            X2 = pooled_window(cache, c, [pre_w[-1]])
            if X1 is not None and X2 is not None:
                an = dom_auc(X1['feat'], X2['feat'], P['auc_nmax'], rng)
        auc_memo[mk] = (auc, an)
    m['U_auc'], m['U_auc_null'] = auc_memo[mk]
    return m


def classify(m, P):
    if m.get('insufficient'):
        return 'insufficient'
    if m['prec_share'] is not None and m['prec_share'] >= P['collat']:
        return 'collateral'
    LR = m['L_R']
    if LR < P['lr_min']:
        return 'unexplained'
    con = m['contrib']
    sh = dict(client=(con['C'] + con['B'] / 2) / LR, endpoint=(con['E'] + con['B'] / 2) / LR,
              unch=con['U'] / LR)
    auc, an = m['U_auc'], m['U_auc_null']
    feat_ok = auc is not None and auc >= max(P['auc_abs'], (an if an is not None else 0.5) + P['auc_margin'])
    drop_ok = m['U_matched_drop'] is not None and m['U_matched_drop'] >= P['pair_drop']
    server_ev = feat_ok and drop_ok
    m['shares'] = sh
    m['server_evidence'] = dict(feat=bool(feat_ok), matched_drop=bool(drop_ok))
    if con['B'] / LR >= P['dom']:
        return 'mixed'
    top = max(sh, key=sh.get)
    if sh[top] >= P['dom']:
        if top == 'client':
            return 'client'
        if top == 'endpoint':
            return 'endpoint'
        return 'server' if server_ev else 'unexplained'
    big = [k for k in ('client', 'endpoint') if sh[k] >= P['mix']]
    if sh['unch'] >= P['mix'] and server_ev:
        big.append('unch')
    return 'mixed' if len(big) >= 2 else 'unexplained'


CLASSES = ['client', 'endpoint', 'server', 'mixed', 'collateral', 'unexplained', 'insufficient']
# display names (internal codes unchanged). 'server' = recall lost within an unchanged
# TLS fingerprint AND unchanged destination ASN, with a packet-feature shift: the data
# cannot tell an app (client-software) change from a server change.
DISPLAY = {'server': 'same client and endpoint (app or server behavior change)',
           'client': 'client update (new TLS fingerprint)', 'endpoint': 'endpoint/CDN move (new ASN)'}


def dn(k):
    return DISPLAY.get(k, k)


def run_variant(cache, cnt, fits, P, rng, auc_memo, names):
    main_apps = {c: r for c, r in fits.items() if r['drop'] > P['thr'] and r['step_wins']
                 and r['step_pre'] - r['step_post'] >= P['gate']}
    ramp_apps = {c: r for c, r in fits.items() if r['drop'] > P['thr'] and not r['step_wins']}
    out = {}
    for setname, apps in (('step', main_apps), ('ramp', ramp_apps)):
        rows = {}
        for c, r in apps.items():
            m = app_metrics(cache, cnt, c, r['step_week'], P['W'], P['rho'], P, rng, auc_memo)
            m['class'] = classify(m, P)
            m['drop'] = r['drop']
            m['app'] = names[c]
            rows[c] = m
        tot = sum(m['drop'] for m in rows.values())
        summ = {k: dict(n=sum(m['class'] == k for m in rows.values()),
                        mass_share=(sum(m['drop'] for m in rows.values() if m['class'] == k) / tot)
                        if tot > 0 else None) for k in CLASSES}
        out[setname] = dict(n_apps=len(rows), summary=summ, apps=rows)
    return out


def analyze():
    from data_utils.cesnet_labels import load_label_mapping
    n2i, _ = load_label_mapping(Path(DATASET))
    names = {v: k for k, v in n2i.items()}
    cnt, fits = static_fits()
    cache = load_cache()
    rng = np.random.default_rng(0)
    auc_memo = {}
    res = {'params_main': MAIN, 'variants': {}}
    main = run_variant(cache, cnt, fits, MAIN, rng, auc_memo, names)
    res['main'] = main
    print('main step:', {k: v['n'] for k, v in main['step']['summary'].items()}, flush=True)
    for k, v in VARIANTS:
        P = dict(MAIN)
        P[k] = v
        r = run_variant(cache, cnt, fits, P, rng, auc_memo, names)
        res['variants'][f'{k}={v}'] = {s: dict(n_apps=r[s]['n_apps'], summary=r[s]['summary'],
                                               classes={names[c]: m['class'] for c, m in r[s]['apps'].items()})
                                       for s in ('step', 'ramp')}
        print(f'{k}={v}', {kk: vv['n'] for kk, vv in r['step']['summary'].items()}, flush=True)
    # stability of each main-step app's class across variants
    stab = {}
    for c, m in main['step']['apps'].items():
        a = names[c]
        labs = [vv['step']['classes'].get(a) for vv in res['variants'].values()
                if a in vv['step']['classes']]
        stab[a] = float(np.mean([x == m['class'] for x in labs])) if labs else None
    res['stability'] = dict(per_app=stab, frac_never_change=float(np.mean([v == 1.0 for v in stab.values()
                                                                         if v is not None])))
    # known cases
    kc = {}
    for a, exp in KNOWN.items():
        c = n2i.get(a)
        for s in ('step', 'ramp'):
            if c in main[s]['apps']:
                m = main[s]['apps'][c]
                kc[a] = dict(set=s, got=m['class'], expected=sorted(exp), match=m['class'] in exp)
        if a not in kc:
            kc[a] = dict(set=None, got='not in degraded sets', expected=sorted(exp), match=None)
    res['known_cases'] = kc
    jdump(res, OUT + '.json')
    write_md(res)
    print('wrote', OUT + '.json')


def f(x, p=2):
    return '–' if x is None else f'{x:.{p}f}'


def write_md(res):
    L = ['# A2 jump-cause taxonomy (auto-generated; rules: docs/results/ANATOMY_A2_PREREG.md)', '']
    for s in ('step', 'ramp'):
        sm = res['main'][s]
        L += [f'## {s} apps (n={sm["n_apps"]})', '', '| class | n | lost-F1 mass share |', '|---|---|---|']
        for k in CLASSES:
            L.append(f"| {dn(k)} | {sm['summary'][k]['n']} | {f(sm['summary'][k]['mass_share'])} |")
        L.append('')
    L += ['## sensitivity (step apps, counts)', '', '| variant | ' + ' | '.join(dn(k) for k in CLASSES) + ' |',
          '|---|' + '---|' * len(CLASSES)]
    L.append('| main | ' + ' | '.join(str(res['main']['step']['summary'][k]['n']) for k in CLASSES) + ' |')
    for v, r in res['variants'].items():
        L.append(f'| {v} | ' + ' | '.join(str(r['step']['summary'][k]['n']) for k in CLASSES) + ' |')
    L += ['', f"apps whose class never changes across variants: {f(res['stability']['frac_never_change'])}", '',
          '## known cases', '', '| app | set | got | expected | match |', '|---|---|---|---|---|']
    for a, k in res['known_cases'].items():
        L.append(f"| {a} | {k['set']} | {dn(k['got'])} | {', '.join(dn(x) for x in k['expected'])} | {k['match']} |")
    L += ['', '## per-app (step set, main)', '',
          '| app | t* | drop | dF1 | prec share | L_R | client | endpoint | unch | U matched drop | U src-paired drop | AUC / null | TVD ja3 / asn | class |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for s in ('step', 'ramp'):
        if s == 'ramp':
            L += ['', '## per-app (ramp set, main)', '',
                  '| app | t* | drop | dF1 | prec share | L_R | client | endpoint | unch | U matched drop | U src-paired drop | AUC / null | TVD ja3 / asn | class |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for c, m in sorted(res['main'][s]['apps'].items(), key=lambda kv: -kv[1]['drop']):
            if m.get('insufficient'):
                L.append(f"| {m['app']} | {m['t']} | {f(m['drop'])} | | | | | | | | | | | insufficient |")
                continue
            sh = m.get('shares', {})
            L.append(f"| {m['app']} | {m['t']} | {f(m['drop'])} | {f(m['dF1'])} | {f(m['prec_share'])} | "
                     f"{f(m['L_R'])} | {f(sh.get('client'))} | {f(sh.get('endpoint'))} | {f(sh.get('unch'))} | "
                     f"{f(m['U_matched_drop'])} | {f(m['U_srcpaired_drop'])} | {f(m['U_auc'])} / {f(m['U_auc_null'])} | "
                     f"{f(m['tvd_ja3'])} / {f(m['tvd_asn'])} | {dn(m['class'])} |")
    with open(OUT + '.md', 'w') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--analyze', action='store_true')
    ap.add_argument('--render', action='store_true', help='re-render .md from the saved JSON')
    ap.add_argument('--weeks', default='16-52')
    a = ap.parse_args()
    lo, hi = map(int, a.weeks.split('-'))
    if a.build:
        build(range(lo, hi + 1))
    if a.analyze:
        analyze()
    if a.render:
        write_md(json.load(open(OUT + '.json')))
