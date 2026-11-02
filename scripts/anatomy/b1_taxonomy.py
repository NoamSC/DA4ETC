#!/usr/bin/env python
"""B1: jump-cause taxonomy on CESNET-QUICEXT-25 (frozen source 2024-W41), same pre-registered
rules as TLS A2 (docs/results/ANATOMY_A2_PREREG.md; a2_jump_taxonomy.classify), adapted:
  client   = FP_EXT (sorted QUIC_TLS_EXT_TYPE; user agent is empty for 99.8% of flows)
  endpoint = DST_ASN
  no same-client (SRC_IP) test: QUICEXT-25 has no client addresses
  NEW: handshake split - the recall loss L_R = R_pre - R_post decomposed over full handshakes
       (no PSK ext 41) and resumed sessions: contribution s_k (R_pre - R_k), shares of L_R.
Windows: 3 used forward weeks before the changepoint and the changepoint week + 2 after
(excluded weeks skipped). Step apps (drop > 0.15, step wins, fitted step >= 0.10) and ramp apps
(secondary). Test split, all rows of the 50 apps.
Output: results/anatomy/b1_quic_taxonomy.{json,md}; cache results/anatomy/quic/tax_cache/
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quic_data as Q  # noqa: E402
import a2_jump_taxonomy as A  # noqa: E402
from anat_common import jdump  # noqa: E402

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
B = f'{ROOT}/results/anatomy'
CD = f'{B}/quic/tax_cache'
P = dict(A.MAIN)


def week_cache(w, apps, classes):
    cp = f'{CD}/{w}.npz'
    if os.path.exists(cp):
        return dict(np.load(cp, allow_pickle=True))
    d = Q.load_split(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', meta=True)
    t = pq.read_table(f'/home/anatbr/dataset/CESNET-QUICEXT-25/weeks/{w}/test.parquet', columns=['QUIC_TLS_EXT_TYPE'])
    psk = np.array([41 in (v or []) for v in t['QUIC_TLS_EXT_TYPE'].to_pylist()])
    lab = pd.read_parquet(f'/home/anatbr/dataset/CESNET-QUICEXT-25/labels_v2_bare1/{w}.parquet')
    lab = lab[lab.SPLIT == 'test'].drop_duplicates('ROWKEY').set_index('ROWKEY')['APP']
    z = np.load(f'{B}/quic/infer_source_2024-W41/{w}.npz')
    pr = pd.Series(z['pred'].astype(int), index=z['rowkey'])
    pr = pr[~pr.index.duplicated()]
    app = pd.Series(d['ROWKEY']).map(lab).to_numpy()
    keep = np.isin(app, apps)
    c2i = {c: i for i, c in enumerate(classes)}
    feat = np.concatenate([d['ppi'][:, 2, :] * d['ppi'][:, 1, :], np.log1p(d['ppi'][:, 0, :]),
                           np.log1p(np.clip(d['fs'][:, :8], 0, None))], 1).astype(np.float32)
    out = dict(label=np.array([c2i[a] for a in app[keep]]), pred=pd.Series(d['ROWKEY'][keep]).map(pr).to_numpy().astype(int),
               ja3=d['FP_EXT'][keep], asn=d['DST_ASN'][keep], psk=psk[keep], feat=feat[keep],
               src=np.zeros(int(keep.sum()), np.int64))
    os.makedirs(CD, exist_ok=True)
    np.savez(cp, **out)
    return out


def handshake_split(Apre, Bpost, c):
    ok_a, ok_b = Apre['pred'] == c, Bpost['pred'] == c
    Ra, Rb = ok_a.mean(), ok_b.mean()
    L = Ra - Rb
    res = dict(full_share_pre=float((~Apre['psk']).mean()), full_share_post=float((~Bpost['psk']).mean()))
    for name, m_a, m_b in (('full', ~Apre['psk'], ~Bpost['psk']), ('resumed', Apre['psk'], Bpost['psk'])):
        res[f'R_{name}'] = [float(ok_a[m_a].mean()) if m_a.any() else None, float(ok_b[m_b].mean()) if m_b.any() else None]
        if L > 0.02 and m_b.any():
            res[f'loss_share_{name}'] = float(m_b.mean() * (Ra - ok_b[m_b].mean()) / L)
    return res


def main():
    r = json.load(open(f'{B}/b1_quic_anatomy.json'))
    F, classes, fwd = r['fits'], r['classes'], r['forward_weeks']
    pan = np.load(f'{B}/quic/panel_source_2024-W41.npz', allow_pickle=True)
    pweeks = list(pan['weeks'])
    C = pan['C']                                         # (W, 4, C) tp, fp, fn, ntrue
    step = {a: f for a, f in F.items() if f['drop'] > P['thr'] and f['step_wins'] and f['step_pre'] - f['step_post'] >= P['gate']}
    ramp = {a: f for a, f in F.items() if f['drop'] > P['thr'] and not f['step_wins']}
    target = sorted(set(step) | set(ramp))
    rng = np.random.default_rng(0)
    res = {}
    cache = {}
    for setname, apps in (('step', step), ('ramp', ramp)):
        rows = {}
        for a, f in apps.items():
            c = classes.index(a)
            t = f['step_week_label']
            k = fwd.index(t) if t in fwd else None
            if k is None or k < 3:
                rows[a] = dict(app=a, t=t, insufficient=True, cls='insufficient')
                continue
            pre_w, post_w = fwd[k - 3:k], fwd[k:k + 3]
            for w in pre_w + post_w:
                if w not in cache:
                    cache[w] = week_cache(w, target, classes)
            A_ = {key: np.concatenate([cache[w][key][cache[w]['label'] == c] for w in pre_w]) for key in cache[pre_w[0]]}
            B_ = {key: np.concatenate([cache[w][key][cache[w]['label'] == c] for w in post_w]) for key in cache[post_w[0]]}
            m = dict(app=a, t=t, drop=f['drop'], pre_weeks=pre_w, post_weeks=post_w, n_pre=len(A_['label']), n_post=len(B_['label']))
            if m['n_pre'] < P['nmin'] or m['n_post'] < P['nmin']:
                m.update(insufficient=True, cls='insufficient')
                rows[a] = m
                continue
            pool = lambda ws: A.f1rp(*sum(C[pweeks.index(w)][:3, c] for w in ws))  # noqa: E731
            F1a, Ra, Pa = pool(pre_w)
            F1b, Rb, Pb = pool(post_w)
            dF1 = F1a - F1b
            rec_part = 0.5 * ((F1a - A.hm(Rb, Pa)) + (A.hm(Ra, Pb) - F1b))
            m.update(F1_pre=F1a, F1_post=F1b, R_pre=Ra, R_post=Rb, P_pre=Pa, P_post=Pb, dF1=dF1,
                     prec_share=(dF1 - rec_part) / dF1 if dF1 > 1e-9 else None,
                     tvd_fp=A.tvd(A_['ja3'], B_['ja3']), tvd_asn=A.tvd(A_['asn'], B_['asn']))
            ok_a, ok_b = A_['pred'] == c, B_['pred'] == c
            LR = ok_a.mean() - ok_b.mean()
            eJ = A.emergent(A_['ja3'], B_['ja3'], P['rho'], P['eps'])
            eA = A.emergent(A_['asn'], B_['asn'], P['rho'], P['eps'])
            nj, na = np.isin(B_['ja3'], list(eJ)), np.isin(B_['asn'], list(eA))
            cells = dict(U=~nj & ~na, C=nj & ~na, E=~nj & na, B=nj & na)
            con = {kk: float(msk.mean() * (ok_a.mean() - ok_b[msk].mean())) if msk.any() else 0.0 for kk, msk in cells.items()}
            for kk, msk in cells.items():
                m[f'post_share_{kk}'] = float(msk.mean())
            m.update(L_R=float(LR), contrib=con)
            preU = ~np.isin(A_['ja3'], list(eJ)) & ~np.isin(A_['asn'], list(eA))
            keyA = A_['ja3'][preU] * 1000003 + A_['asn'][preU]
            keyB = B_['ja3'][cells['U']] * 1000003 + B_['asn'][cells['U']]
            okA, okB = ok_a[preU], ok_b[cells['U']]
            vA, cA = np.unique(keyA, return_counts=True)
            vB, cB = np.unique(keyB, return_counts=True)
            common = set(vA[cA >= P['pair_min']]) & set(vB[cB >= P['pair_min']])
            num = den = 0.0
            for kk in common:
                wpre = (keyA == kk).sum()
                num += wpre * (okA[keyA == kk].mean() - okB[keyB == kk].mean())
                den += wpre
            m['U_matched_drop'] = num / den if den > 0 else None
            m['U_srcpaired_drop'] = None
            m['U_auc'] = A.dom_auc(A_['feat'][preU], B_['feat'][cells['U']], P['auc_nmax'], rng)
            n1 = cache[pre_w[-2]]
            n2 = cache[pre_w[-1]]
            m['U_auc_null'] = A.dom_auc(n1['feat'][n1['label'] == c], n2['feat'][n2['label'] == c], P['auc_nmax'], rng)
            m['handshake'] = handshake_split(A_, B_, c)
            m['cls'] = A.classify(m, P)
            rows[a] = m
            print(setname, a, t, m['cls'], {kk: round(v, 2) if isinstance(v, float) else v for kk, v in m['handshake'].items()}, flush=True)
        tot = sum(x['drop'] for x in rows.values() if 'drop' in x)
        summ = {k: dict(n=sum(x['cls'] == k for x in rows.values()),
                        mass_share=(sum(x.get('drop', 0) for x in rows.values() if x['cls'] == k) / tot) if tot else None)
                for k in A.CLASSES}
        res[setname] = dict(n_apps=len(rows), summary=summ, apps=rows)
    jdump(res, f'{B}/b1_quic_taxonomy.json')
    f = lambda v, p=2: '–' if v is None else f'{v:.{p}f}'  # noqa: E731
    L = ['# QUICEXT-25 jump-cause taxonomy (A2 rules; client = sorted TLS-extension fingerprint; auto-generated)', '']
    for s in ('step', 'ramp'):
        L += [f'## {s} apps (n={res[s]["n_apps"]})', '', '| class | n | lost-F1 mass share |', '|---|---|---|']
        for k in A.CLASSES:
            L.append(f"| {A.dn(k)} | {res[s]['summary'][k]['n']} | {f(res[s]['summary'][k]['mass_share'])} |")
        L += ['', '| app | t* | drop | class | prec share | L_R | client / endpoint / unchanged share | U AUC / null | full-handshake share of flows (post) | loss share on full handshakes | recall full (pre -> post) | recall resumed |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for a, m in sorted(res[s]['apps'].items(), key=lambda kv: -kv[1].get('drop', 0)):
            if m.get('insufficient'):
                L.append(f"| {a} | {m['t']} | | insufficient | | | | | | | | |")
                continue
            sh = m.get('shares', {})
            h = m['handshake']
            L.append(f"| {a} | {m['t']} | {f(m['drop'])} | {A.dn(m['cls'])} | {f(m['prec_share'])} | {f(m['L_R'])} | "
                     f"{f(sh.get('client'))} / {f(sh.get('endpoint'))} / {f(sh.get('unch'))} | {f(m['U_auc'])} / {f(m['U_auc_null'])} | "
                     f"{f(h['full_share_post'])} | {f(h.get('loss_share_full'))} | {f(h['R_full'][0])} -> {f(h['R_full'][1])} | "
                     f"{f(h['R_resumed'][0])} -> {f(h['R_resumed'][1])} |")
        L.append('')
    open(f'{B}/b1_quic_taxonomy.md', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
